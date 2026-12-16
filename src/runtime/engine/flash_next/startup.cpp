#include "runtime/engine/flash_next/startup.h"

#include "artifact/binder.h"
#include "artifact/formats.h"
#include "core/startup.h"
#include "models/registry.h"
#include "runtime/engine/context_cache/context_cost.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

// Weak phase marker from the launch counter (tests/support/launch_counter.cpp). Null in production.
extern "C" void ninfer_launch_phase_marker(const char*) __attribute__((weak));

namespace ninfer::flashnext_runtime {
namespace {
using Clock = std::chrono::steady_clock;

std::size_t current_free_device_bytes() {
    std::size_t free_bytes  = 0;
    std::size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    return free_bytes;
}

// The kernel's reclaimable view of host memory (/proc/meminfo MemAvailable) in bytes.
std::size_t host_available_bytes() {
    std::ifstream info("/proc/meminfo");
    std::string key;
    std::string unit;
    std::size_t kib = 0;
    while (info >> key >> kib >> unit) {
        if (key == "MemAvailable:") { return kib * 1024; }
    }
    throw std::runtime_error("/proc/meminfo reports no MemAvailable");
}

// Host memory an integrated device keeps out of Device sizing beyond the pinned Host KV arena:
// Host StateImages, the resident part of the file-mapped PLE table, and the process itself.
constexpr std::size_t kIntegratedHostReserveBytes = 6ULL << 30;

// Device bytes a new allocation can still obtain, before the Program's pinned Host KV arena is
// allocated when `host_kv_pending` is set.
//
// A discrete device reports its own memory through cudaMemGetInfo. An integrated device shares
// host memory, and cudaMalloc reclaims clean page cache that cudaMemGetInfo counts as used, so
// its budget is MemAvailable less the host memory that must stay out of Device use.
std::size_t obtainable_device_bytes(const DeviceContext& device, const EngineOptions& options,
                                    bool host_kv_pending) {
    if (!device.properties().integrated) { return current_free_device_bytes(); }
    const std::size_t reserve =
        kIntegratedHostReserveBytes +
        (host_kv_pending ? options.context_cache.host_kv_capacity_bytes : 0);
    const std::size_t available = host_available_bytes();
    return available > reserve ? available - reserve : 0;
}

// An integrated device shares host memory with every process. A process that just exited (a
// restarted server) returns its tens of GiB over several seconds, so sizing from MemAvailable at
// that moment fails the weights check or silently plans a smaller KV cache. Wait until
// MemAvailable stops rising before any sizing: stable means under 256 MiB of growth across one
// 500 ms window. Bounded so a busy host never blocks startup indefinitely.
void wait_for_integrated_memory_release(const DeviceContext& device) {
    if (!device.properties().integrated) { return; }
    constexpr auto kWindow           = std::chrono::milliseconds(500);
    constexpr auto kLimit            = std::chrono::seconds(60);
    constexpr std::size_t kStableGap = 256ULL << 20;
    const auto started               = Clock::now();
    const std::size_t initial        = host_available_bytes();
    std::size_t previous             = initial;
    for (;;) {
        std::this_thread::sleep_for(kWindow);
        const std::size_t current = host_available_bytes();
        const bool stable         = current < previous + kStableGap;
        const bool expired        = Clock::now() - started >= kLimit;
        if (stable || expired) {
            if (current > initial + kStableGap) {
                std::fprintf(stderr,
                             "ninfer: waited %.1f s for host memory release (%.1f -> %.1f GiB "
                             "available)%s\n",
                             std::chrono::duration<double>(Clock::now() - started).count(),
                             static_cast<double>(initial) / (1ULL << 30),
                             static_cast<double>(current) / (1ULL << 30),
                             stable ? "" : "; still rising at the limit");
            }
            return;
        }
        previous = current;
    }
}

} // namespace

// Flash-Next cache sizing follows the master-generation contract: Device StateImage slots default
// to the concurrency, private continuations to twice the concurrency, shared prefixes to the
// larger of concurrency and the marker cap, and two long anchors per continuation. A disabled
// cache accepts only root-only capacities.
void normalize_flash_next_cache_options(EngineOptions& options, bool integrated_device) {
    ContextCacheOptions& cache      = options.context_cache;
    const std::uint32_t concurrency = options.max_concurrency;
    if (!cache.enabled) {
        if ((cache.device_state_slots && *cache.device_state_slots != 0) ||
            (cache.max_private_continuations && *cache.max_private_continuations != concurrency) ||
            (cache.max_shared_prefixes && *cache.max_shared_prefixes != 0) ||
            (cache.max_long_anchors_per_continuation &&
             *cache.max_long_anchors_per_continuation != 0)) {
            throw std::invalid_argument("disabled context cache accepts only root-only capacities");
        }
        cache.device_state_slots                = 0;
        cache.host_state_slots                  = 0;
        cache.host_kv_capacity_bytes            = 0;
        cache.max_private_continuations         = concurrency;
        cache.max_shared_prefixes               = 0;
        cache.max_long_anchors_per_continuation = 0;
        return;
    }
    cache.device_state_slots            = cache.device_state_slots.value_or(concurrency);
    const std::uint64_t default_private = 2ULL * concurrency;
    cache.max_private_continuations =
        cache.max_private_continuations.value_or(static_cast<std::uint32_t>(default_private));
    cache.max_shared_prefixes = cache.max_shared_prefixes.value_or(
        std::max(concurrency, static_cast<std::uint32_t>(kMaximumExplicitPromptCacheMarkers)));
    cache.max_long_anchors_per_continuation = cache.max_long_anchors_per_continuation.value_or(2U);
    // Host quota: `--host-cache-capacity` names the Host KV arena on this lane (it is the shared
    // `host_capacity_bytes` option; the Flash-Next Program consumes `host_kv_capacity_bytes`), and
    // an explicit `--host-state-slots` overrides the lane default. Without either, the documented
    // serve-profile defaults apply: 8 GiB + 8 StateImages on a discrete Host (the official lane
    // pins 8.48 GiB = 8 GiB + 8 image strides) and 1 GiB + 4 StateImages on integrated graphics,
    // where the demote-then-restore compound needs a Host destination and a zero quota makes
    // multi-turn pressure reuse impossible (drop wins by construction).
    if (cache.host_capacity_bytes.value_or(0) != 0) {
        if (cache.host_kv_capacity_bytes == 0)
            cache.host_kv_capacity_bytes = *cache.host_capacity_bytes;
        if (cache.host_state_slots == 0) cache.host_state_slots = integrated_device ? 4U : 8U;
    } else if (cache.host_state_slots == 0 && cache.host_kv_capacity_bytes == 0) {
        cache.host_state_slots       = integrated_device ? 4U : 8U;
        cache.host_kv_capacity_bytes = integrated_device ? 1ULL << 30 : 8ULL << 30;
    }
    if (*cache.max_private_continuations < concurrency) {
        throw std::invalid_argument(
            "context cache max_private_continuations must cover every active request");
    }
    const std::uint64_t total_device_state_slots =
        static_cast<std::uint64_t>(concurrency) + *cache.device_state_slots;
    if (total_device_state_slots > std::numeric_limits<std::uint32_t>::max()) {
        throw std::overflow_error("context cache Device state capacity exceeds uint32");
    }
}

// The per-geometry construction body: `Model` is the resolved contract package (see
// construct_flash_next below for the dispatch). Every contract of the family runs the same
// load/plan/materialize/program sequence; the Model supplies its own Variant, load plan and
// shard policy.
template <class Model>
struct RankWeightsFor {
    typename Model::LoadPlan plan;
    artifact::MaterializedArtifact backing;
};

template <class Model>
ConstructedFlashNextModel construct_flash_next_model(EngineOptions& options,
                                                     artifact::Reader& reader,
                                                     Clock::time_point start) {
    // The contract's own prefill signature and identity; the 125B values are unchanged.
    const char* prefill_signature;
    const char* default_model_name;
    if constexpr (std::is_same_v<Model, models::qwen4_35b_a3b::Package>) {
        prefill_signature  = "qwen4_35b_a3b-nvfp4-v1-1";
        default_model_name = "qwen4-35b-a3b";
    } else {
        prefill_signature  = "qwen3_8_flash_next_125b_a6b-nvfp4-v3-1";
        default_model_name = "qwen3.8-flash-next-125b-a6b";
    }
    StartupPhaseScope device_phase(options.startup_observer, StartupPhase::CudaInitialize);
    const std::vector<int> group =
        options.devices.empty() ? std::vector<int>{options.device} : options.devices;
    auto execution = std::make_unique<ExecutionContext>(group);
    // Rank 0 is the execution device; every existing use below goes through it unchanged.
    DeviceContext& device = execution->primary();
    device_phase.complete();
    wait_for_integrated_memory_release(device);

    // A zero chunk is the auto-fit request: the largest chunk the post-weights budget can hold,
    // capped by the expert-residency window rule below. An explicit value is the operator's
    // number and is never resized here.
    const bool auto_prefill_chunk = options.prefill_chunk == 0;
    normalize_flash_next_cache_options(options, device.properties().integrated);

    // The geometry dispatch happened in construct_flash_next; this body only refuses what the
    // lane cannot do per contract.
    if constexpr (std::is_same_v<Model, models::qwen4_35b_a3b::Package>) {
        // TODO(binding): the two-GPU lane's peer weights, mirrors and sharded forward are the
        // 125B RankWeights type; the 35B lane is single-device until its peers are wired.
        if (execution->width() > 1) {
            throw artifact::ArtifactError(
                "Qwen4-35B loads are single-device; the Flash-Next two-GPU lane is not wired "
                "for the 35B contract yet");
        }
    }
    if (!options.chat_template_path.empty()) {
        throw std::invalid_argument("Flash-Next uses its registered artifact chat template; "
                                    "--chat-template is unsupported");
    }
    // One plan per rank. Binding is computed once and then materialized, so a rank cannot share
    // its peer's plan: each rank binds through its own transform, and the binder is consumed by
    // finish(), so every rank needs its own binder over the same reader. At width 1 the model
    // returns an empty transform, which is the single-device lane's contract, so this loop runs
    // once and binds exactly what the lane bound before the group existed.
    const int width = execution->width();
    std::vector<typename Model::LoadPlan> plans;
    plans.reserve(static_cast<std::size_t>(width));
    for (int rank = 0; rank < width; ++rank) {
        artifact::Binder binder(reader);
        binder.set_shard_transform(Model::shard_transform(width, rank));
        plans.push_back(Model::plan_load(binder, options, Model::WeightsProfile::Nvfp4));
    }
    // The weights load does not depend on the chunk. A minimum-chunk planner prices the KV
    // capacity request before the load; the resolved chunk is chosen after materialization,
    // where the budget is the real post-weights figure.
    auto probe_options          = options;
    probe_options.prefill_chunk = 128U;
    auto probe_planner =
        Model::make_sequence_planner(device, probe_options, Model::WeightsProfile::Nvfp4);
    const auto probe_curve = probe_planner.capacity_curve();

    // SP-4 tiered banks: the device budget = the obtainable bytes less the startup reserve
    // (state slots, workspaces, graph pools, KV headroom); the plain device objects and the
    // hot mini-banks consume first, and the remainder buys whole-expert cache tail slots.
    // NINFER_EXPERT_TAIL_SLOTS caps the tail for the tail-limited measurements. Every rank sizes
    // against its own device: a group's ranks need not have the same free memory.
    constexpr std::uint64_t kTierStartupReserveBytes = 6ULL << 30;
    std::uint32_t tail_slot_cap                      = 0;
    if (const char* cap = std::getenv("NINFER_EXPERT_TAIL_SLOTS")) {
        tail_slot_cap = static_cast<std::uint32_t>(std::stoul(cap));
    }
    std::set<std::string> formats{"fp8_e4m3fn"};

    // Every rank materializes its own bindings onto its own device. At width 1 the loop body runs
    // once with the same requests, the same budget and the same checks the single-device lane ran
    // before the group existed, so that lane's numbers are unchanged.
    std::vector<RankWeightsFor<Model>> rank_weights;
    rank_weights.reserve(plans.size());
    // Whether every routed expert of every rank stays resident on its device after the tier
    // budget is applied. This is the window rule the auto-fit uses: a fully resident card reads
    // longer prompts in chunks no larger than 16,384 tokens, while a streaming card amortizes
    // the host read over the largest chunk the budget allows.
    bool all_experts_resident = true;
    for (int rank = 0; rank < width; ++rank) {
        DeviceContext& rank_device          = execution->device(rank);
        typename Model::LoadPlan& rank_plan = plans[static_cast<std::size_t>(rank)];
        std::vector<artifact::PlacementRequest> requests;
        requests.reserve(rank_plan.device_objects().size());
        for (const auto object : rank_plan.device_objects()) {
            requests.push_back({object, rank_device.device(), artifact::HostAccess::CpuOnly});
        }
        const auto obtainable = obtainable_device_bytes(rank_device, options, true);
        artifact::TierBudget tier_budget{.device_bytes = obtainable > kTierStartupReserveBytes
                                                             ? obtainable - kTierStartupReserveBytes
                                                             : 0,
                                         .slot_cap     = tail_slot_cap};
        auto storage =
            artifact::plan_materialization(reader, requests, rank_plan.tier_inputs(), tier_budget,
                                           std::move(rank_plan.materialization()));

        // SP-4: on an integrated device the device arena, the pinned tiered warm mini-banks, and
        // the Host-resident weights all draw from one MemAvailable; the budget counts them all.
        // NINFER_BUDGET_DRY_RUN prints the resident-set budget and exits before any allocation.
        const auto tier_pinned  = storage.tier_pinned_bytes;
        const auto host_backing = storage.host_capacity_bytes;
        if (std::getenv("NINFER_BUDGET_DRY_RUN") != nullptr) {
            // The verdict mirrors the admission checks below: on an integrated device the
            // device arena, the pinned tiered warm mini-banks, and the Host-resident weights
            // all draw from one MemAvailable pool, so the full resident set must fit. On a
            // discrete GPU the pinned tier and Host backing live in host memory, so only the
            // device footprint is budgeted.
            const auto fits =
                rank_device.properties().integrated
                    ? storage.device_capacity_bytes + tier_pinned + host_backing <= obtainable
                    : storage.device_capacity_bytes <= obtainable;
            std::fprintf(stderr,
                         "budget-dry-run: rank=%d device=%zu MiB tier_pinned=%zu MiB "
                         "host=%zu MiB obtainable=%zu MiB verdict=%s\n",
                         rank, storage.device_capacity_bytes >> 20, tier_pinned >> 20,
                         host_backing >> 20, obtainable >> 20, fits ? "FITS" : "DOES_NOT_FIT");
            throw std::invalid_argument("budget dry run complete");
        }
        if (rank_device.properties().integrated &&
            storage.device_capacity_bytes + tier_pinned + host_backing > obtainable) {
            throw std::invalid_argument(
                "Flash-Next resident set exceeds integrated-pool budget: need " +
                std::to_string(storage.device_capacity_bytes >> 20) + " MiB device + " +
                std::to_string(tier_pinned >> 20) + " MiB pinned tiered warm banks + " +
                std::to_string(host_backing >> 20) + " MiB Host weights, obtainable " +
                std::to_string(obtainable >> 20) + " MiB");
        }
        if (storage.device_capacity_bytes > obtainable) {
            throw std::invalid_argument("Flash-Next weights exceed free GPU memory: need " +
                                        std::to_string(storage.device_capacity_bytes >> 20) +
                                        " MiB, obtainable " + std::to_string(obtainable >> 20) +
                                        " MiB");
        }
        if (tier_pinned != 0 && rank_device.properties().integrated &&
            options.kv_capacity.mode == KvCapacityMode::Automatic) {
            throw std::invalid_argument(
                "tiered loads on an integrated device require an explicit --kv-capacity; the "
                "auto resolver cannot see the pinned warm mini-banks");
        }
        (void)resolve_kv_capacity(options.kv_capacity, probe_curve,
                                  obtainable - storage.device_capacity_bytes - tier_pinned);
        for (const auto& tier : storage.tier_objects) {
            if (tier.hot_experts + tier.cache_slots < tier.new_order.size()) {
                all_experts_resident = false;
            }
        }

        // The load summary describes the execution device, so only rank 0 contributes its formats.
        if (rank == 0) {
            for (const auto& request : requests) {
                formats.insert(reader.directory().tensor(request.object).format);
            }
        }

        StartupPhaseScope materialize_phase(options.startup_observer,
                                            StartupPhase::WeightsMaterialize);
        auto backing = artifact::materialize(
            reader, std::move(storage), rank_device.transfer_view(), &options.startup_observer);
        materialize_phase.complete();
        rank_weights.push_back({std::move(rank_plan), std::move(backing)});
    }
    // PHASE MARKER: every rank is materialised at this point. The launch counter resets here so its
    // first per-round bucket cannot silently include startup traffic -- the eighth blind spot, and
    // the one that attributed a 15.6 GB reading taken during materialisation to 'call 288 of round
    // 0'. Weak symbol, null in production.
    if (&ninfer_launch_phase_marker != nullptr) { ninfer_launch_phase_marker("startup_done"); }

    const auto stats = rank_weights.front().backing.stats();
    auto model       = Model::construct_loaded_model(std::move(rank_weights.front().plan),
                                                     std::move(rank_weights.front().backing));
    auto instance    = std::make_unique<FlashNextInstanceT<Model>>(std::move(model), options);

    StartupPhaseScope planning_phase(options.startup_observer, StartupPhase::TargetFinalize);
    const auto budget = obtainable_device_bytes(device, options, true);
    if (auto_prefill_chunk) {
        // Basalt's prompt window: a chunk larger than 16,384 tokens costs more than it saves on
        // a card that holds every expert (the prompt's own buffers are the loan and are refilled
        // after the read); when experts stream, fewer and longer chunks read faster, so the
        // ceiling stays at the model's 65,536-token auto maximum.
        constexpr std::uint32_t kAutoChunkMax     = 65536U;
        constexpr std::uint32_t kResidentChunkMax = 16384U;
        std::uint32_t ceiling                     = std::min(options.max_context, kAutoChunkMax);
        if (all_experts_resident) { ceiling = std::min(ceiling, kResidentChunkMax); }
        ceiling         = ceiling / 128U * 128U;
        const auto fits = [&](std::uint32_t chunk) {
            auto trial          = options;
            trial.prefill_chunk = chunk;
            try {
                auto candidate =
                    Model::make_sequence_planner(device, trial, Model::WeightsProfile::Nvfp4);
                (void)resolve_kv_capacity(options.kv_capacity, candidate.capacity_curve(), budget);
                return true;
            } catch (const std::exception&) { return false; }
        };
        std::uint32_t best = 0;
        if (ceiling >= 128U) {
            std::uint32_t lo = 1, hi = ceiling / 128U;
            while (lo <= hi) {
                const std::uint32_t middle = lo + (hi - lo) / 2;
                if (fits(middle * 128U)) {
                    best = middle * 128U;
                    lo   = middle + 1;
                } else {
                    hi = middle - 1;
                }
            }
        }
        if (best == 0) {
            // Surface the real minimum-chunk failure instead of a bare "no chunk fits".
            auto trial          = options;
            trial.prefill_chunk = 128U;
            (void)Model::make_sequence_planner(device, trial, Model::WeightsProfile::Nvfp4);
            throw std::invalid_argument(
                "Flash-Next cannot fit a 128-token prefill chunk in the post-weights budget");
        }
        std::fprintf(stderr, "ninfer: prefill chunk auto-fit: %u tokens (ceiling %u, %s experts)\n",
                     best, ceiling, all_experts_resident ? "resident" : "streamed");
        options.prefill_chunk = best;
    }
    auto planner     = Model::make_sequence_planner(device, options, Model::WeightsProfile::Nvfp4);
    const auto curve = planner.capacity_curve();
    auto resolution  = resolve_kv_capacity(options.kv_capacity, curve, budget);
    auto sequence    = std::move(planner).finalize(resolution.main_page_groups);
    if (sequence.device_reservation_bytes() != resolution.runtime_reservation_bytes ||
        sequence.kv_capacity() != resolution.resolved_tokens) {
        throw std::logic_error("Flash-Next resolved KV capacity differs from finalized plan");
    }
    instance->kv_capacity_resolution = resolution;
    planning_phase.complete();

    StartupPhaseScope program_phase(options.startup_observer, StartupPhase::ProgramInitialize);
    // The two-GPU lane hands the Program rank 1's device: the Program then builds rank 1's
    // persistent storage from the sharded layouts and attaches the KV and StateImage mirrors.
    // Null is the single-device lane, which builds neither.
    DeviceContext* peer_device = execution->parallel() ? &execution->device(1) : nullptr;
    instance->program = Model::create_program(*instance->model, std::move(sequence), device,
                                              options.startup_observer, peer_device);
    device.synchronize();
    program_phase.complete();

    instance->kv_capacity_resolution.available_after_startup_bytes =
        obtainable_device_bytes(device, options, false);

    auto cost = resolve_context_machine_cost(
        {.hardware_class = context_cost_hardware_class(
             device.properties().name, device.properties().major, device.properties().minor),
         .prefill_signature = prefill_signature},
        options.context_cost.preset_path);
    LoadSummary summary;
    summary.architecture      = "Qwen3_8FlashNextForCausalLM";
    summary.model_name        = reader.directory().metadata.value("name", default_model_name);
    summary.prefill_signature = prefill_signature;
    summary.weight_formats.assign(formats.begin(), formats.end());
    summary.load_seconds           = std::chrono::duration<double>(Clock::now() - start).count();
    summary.upload_seconds         = stats.upload_seconds;
    summary.artifact_bytes_read    = stats.read_bytes;
    summary.host_to_device_bytes   = stats.h2d_bytes;
    summary.max_rank_staging_bytes = stats.peak_staging_bytes;
    summary.device_object_count    = stats.device_object_count;
    summary.host_object_count      = stats.host_object_count;
    summary.context_cost           = std::move(cost.summary);

    ConstructedFlashNextModel constructed;
    constructed.instance     = std::move(instance);
    constructed.load         = std::move(summary);
    constructed.context_cost = std::move(cost.model);
    constructed.execution    = std::move(execution);
    // Ranks 1..width-1: bound, planned and materialized on their own device, unread until the
    // mirrors and the sharded forward take them. At width 1 this is empty. The carried type is
    // the 125B RankWeights; the 35B contract refuses width > 1 above, so nothing else lands here.
    if constexpr (std::is_same_v<Model, models::qwen3_8_flash_next_125b_a6b::Package>) {
        constructed.peer_weights.reserve(rank_weights.size() > 1 ? rank_weights.size() - 1 : 0);
        for (std::size_t index = 1; index < rank_weights.size(); ++index) {
            constructed.peer_weights.push_back(
                {std::move(rank_weights[index].plan), std::move(rank_weights[index].backing)});
        }
    }
    return constructed;
}

// The geometry dispatch: the family's registered contracts, matched on the text component's
// declared geometry. Any other tuple keeps the named refusal — a contract is only added here
// with its own package, never by widening an existing tuple.
//
// 125B:   hidden 2560, 48 layers, vocab 248320, 512 experts.
// 35B:    hidden 2048, 40 layers, vocab 248320, 256 experts.
[[nodiscard]] ConstructedFlashNextModel
construct_flash_next(EngineOptions& options, artifact::Reader& reader, Clock::time_point start) {
    const auto& config     = reader.directory().component("text").config;
    const auto tuple_error = [&config]() {
        return artifact::ArtifactError(
            "unsupported Flash-Next configuration: model_type " +
            config.at("model_type").get<std::string>() + ", hidden " +
            std::to_string(config.at("hidden_size").get<int>()) + ", layers " +
            std::to_string(config.at("num_hidden_layers").get<int>()) + ", experts " +
            std::to_string(config.at("num_experts").get<int>()) +
            "; supported: Flash-Next 125B (2560/48/512) and Qwen4-35B (2048/40/256)");
    };
    if (config.at("model_type") != "qwen3_8_flash_next_text") { throw tuple_error(); }
    const auto hidden  = config.at("hidden_size").get<int>();
    const auto layers  = config.at("num_hidden_layers").get<int>();
    const auto experts = config.at("num_experts").get<int>();
    if (config.at("vocab_size") != 248320) { throw tuple_error(); }
    if (hidden == 2560 && layers == 48 && experts == 512) {
        return construct_flash_next_model<models::qwen3_8_flash_next_125b_a6b::Package>(
            options, reader, start);
    }
    if (hidden == 2048 && layers == 40 && experts == 256) {
        return construct_flash_next_model<models::qwen4_35b_a3b::Package>(options, reader, start);
    }
    throw tuple_error();
}

} // namespace ninfer::flashnext_runtime

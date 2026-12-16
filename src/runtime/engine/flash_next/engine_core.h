#pragma once

// Small fixed-capacity request execution for every backend.

#include "runtime/engine/flash_next/memory_report.h"
#include "core/device.h"
#include "core/nvtx.h"
#include "ninfer/ops/flash_next_moe.h"
#include "ninfer/types.h"
#include "runtime/contract/execution.h"
#include "runtime/contract/resources.h"
#include "runtime/engine/flash_next/request_record.h"
#include "runtime/engine/flash_next/context_cache/resource_manager.h"
#include "runtime/engine/flash_next/scheduler.h"
#include "runtime/engine/flash_next/tier_policy.h"
#include "runtime/engine/generation_budget.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <deque>
#include <exception>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::flashnext_runtime {

using namespace ninfer::runtime;

template <class Instance>
class EngineCore {

public:
    using ModelContract      = typename Instance::ModelContract;
    using Program            = typename ModelContract::Program;
    using BasePlan           = typename ModelContract::RequestBasePlan;
    using Plan               = typename ModelContract::AdmissionCandidate;
    using SequenceHandle     = typename ModelContract::SequenceHandle;
    using CaptureOffer       = typename ModelContract::CaptureOffer;
    using PendingBatch       = typename ModelContract::PendingBatch;
    using PreparedPrompt     = typename ModelContract::PreparedPrompt;
    using OutputSession      = typename ModelContract::OutputSession;
    using PublishedOutput    = typename ModelContract::PublishedOutput;
    using Request            = RequestRecord<ModelContract>;
    using Scheduling         = Scheduler<Request>;
    using FifoSnapshot       = typename Scheduling::FifoSnapshot;
    using RoundMembership    = typename Scheduling::RoundMembership;
    using ControlMembership  = typename Scheduling::ControlMembership;
    using ActiveAdmissionSet = typename Scheduling::ActiveAdmissionSet;
    using ExecutionAction    = typename Scheduling::ExecutionAction;
    using AdmissionGrant     = typename Scheduling::AdmissionGrant;
    using ResourceManagement = ResourceManager<ModelContract>;
    using ResourceInspection = typename ResourceManagement::Inspection;
    using Clock              = std::chrono::steady_clock;

    static constexpr EnginePurpose purpose = EnginePurpose::Generation;

    EngineCore(Instance& instance, DeviceContext& device, const EngineOptions& options,
               ContextMachineCostModel context_cost)
        : instance_(instance), device_(device), max_context_(options.max_context),
          tier_policy_(instance.model != nullptr ? instance.model->tier_bank_count() : 0,
                       kTierPolicyExperts, kTierPolicyCacheCapacity),
          tier_banks_(instance.model != nullptr ? instance.model->tier_bank_count() : 0),
          max_concurrency_(options.max_concurrency),
          reports_token_logprobs_(options.token_logprobs),
          max_outstanding_(static_cast<std::size_t>(options.max_concurrency) +
                           options.max_pending_requests),
          pending_timeout_(std::chrono::milliseconds(options.pending_timeout_ms)),
          prefill_chunk_(options.prefill_chunk),
          long_prefill_wait_(std::chrono::milliseconds(options.long_prefill_wait_ms)),
          resources_(max_concurrency_, options.context_cache.max_private_continuations.value(),
                     options.context_cache.max_shared_prefixes.value(),
                     options.context_cache.enabled,
                     options.context_cache.max_long_anchors_per_continuation.value_or(0),
                     std::move(context_cost)),
          scheduler_(options.prefill_decode_share_percent) {
        if (max_concurrency_ == 0 || max_concurrency_ > kMaximumConcurrency ||
            options.max_pending_requests == 0 || pending_timeout_.count() <= 0 ||
            prefill_chunk_ == 0) {
            throw std::invalid_argument("Engine core bounds are invalid");
        }
        if (long_prefill_wait_ >= pending_timeout_) {
            throw std::invalid_argument(
                "long_prefill_wait_ms must be shorter than pending_timeout_ms, or a deferred "
                "request would expire in the queue");
        }
        if (!options.context_cache.max_private_continuations ||
            !options.context_cache.max_shared_prefixes) {
            throw std::logic_error("target admission capacity does not match the Engine");
        }
        reuse_trace_line(
            0,
            "engine: max_context=%u max_concurrency=%u cache_enabled=%d device_state_slots=%u "
            "(total state images=%u) max_private_continuations=%u max_shared_prefixes=%u "
            "max_long_anchors_per_continuation=%u",
            options.max_context, options.max_concurrency, options.context_cache.enabled ? 1 : 0,
            options.context_cache.device_state_slots.value_or(0),
            options.max_concurrency + options.context_cache.device_state_slots.value_or(0),
            options.context_cache.max_private_continuations.value_or(0),
            options.context_cache.max_shared_prefixes.value_or(0),
            options.context_cache.max_long_anchors_per_continuation.value_or(0));
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_                   = std::thread([this, startup = std::move(startup)]() mutable {
            try {
                device_.bind_to_current_thread();
                startup.set_value();
            } catch (...) {
                startup.set_exception(std::current_exception());
                return;
            }
            worker_loop();
        });
        try {
            started.get();
        } catch (...) {
            if (worker_.joinable()) { worker_.join(); }
            throw;
        }
    }

    ~EngineCore() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) { worker_.join(); }
    }

    EngineCore(const EngineCore&)            = delete;
    EngineCore& operator=(const EngineCore&) = delete;

    class Submission {
    public:
        Submission() noexcept = default;

        ~Submission() { reset(); }

        Submission(Submission&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), request_(std::move(other.request_)) {}

        Submission& operator=(Submission&& other) noexcept {
            if (this != &other) {
                reset();
                owner_   = std::exchange(other.owner_, nullptr);
                request_ = std::move(other.request_);
            }
            return *this;
        }

        Submission(const Submission&)            = delete;
        Submission& operator=(const Submission&) = delete;

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
            if (owner_ == nullptr || request_ == nullptr) {
                throw std::logic_error("concurrent submission is empty");
            }
            const bool streaming = request_->consumer_mode == OutputConsumerMode::Streaming;
            if (streaming != (sink != nullptr)) {
                throw std::invalid_argument(
                    "GenerationHandle wait sink does not match its submitted consumer mode");
            }
            EngineCore* owner = std::exchange(owner_, nullptr);
            return owner->wait_for_request(std::exchange(request_, nullptr), sink, cancellation);
        }

    private:
        Submission(EngineCore& owner, std::shared_ptr<Request> request) noexcept
            : owner_(&owner), request_(std::move(request)) {}

        void reset() noexcept {
            if (owner_ != nullptr && request_ != nullptr) {
                owner_->abandon_request(std::move(request_));
            }
            owner_ = nullptr;
        }

        EngineCore* owner_ = nullptr;
        std::shared_ptr<Request> request_;

        friend class EngineCore;
    };

    Submission submit(PreparedPrompt prompt, PromptSummary prompt_summary, double prepare_seconds,
                      ResolvedRequestOptions options, OutputConsumerMode consumer_mode,
                      GenerationObservationOptions observation,
                      Clock::time_point pending_deadline = {}) {
        const Clock::time_point submitted = Clock::now();
        if (pending_deadline == Clock::time_point{}) {
            pending_deadline = submitted + pending_timeout_;
        }
        if (submitted >= pending_deadline) {
            throw RequestError(RequestErrorKind::QueueTimeout,
                               "inference request expired before submission");
        }

        std::uint64_t request_id        = 0;
        std::uint64_t publication_order = 0;
        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            if (outstanding_ >= max_outstanding_) {
                throw RequestError(RequestErrorKind::Overloaded, "inference request queue is full");
            }
            if (next_request_id_ == 0 || next_publication_order_ == 0) {
                throw std::overflow_error("request identity space exhausted");
            }
            ++outstanding_;
            request_id        = next_request_id_++;
            publication_order = next_publication_order_++;
        }

        std::shared_ptr<Request> request;
        try {
            tier_prefetch(prompt.tier_session_key());
            const std::string tier_session_capture(prompt.tier_session_key());
            auto output = instance_.frontend.make_output_session(
                prompt, options.stop, options.output, options.execution.thinking,
                options.constraint, options.tool_choice);
            // Constrained decoding is announced to the Program's admission plan so the sampler
            // reads the graph-stable mask row; unconstrained lanes keep a null mask.
            options.execution.grammar_constrained = output.constrained();
            const std::uint32_t capacity_output =
                max_context_ - prompt_summary.prompt_tokens + static_cast<std::uint32_t>(1);
            try {
                output.validate_generation_capacity(
                    std::min(options.execution.requested_output_tokens, capacity_output));
            } catch (const std::invalid_argument& error) {
                throw RequestError(RequestErrorKind::ThinkingBudgetCapacityInsufficient,
                                   error.what());
            }
            request = std::make_shared<Request>(request_id, publication_order, std::move(prompt),
                                                std::move(output), prompt_summary, prepare_seconds,
                                                std::move(options), consumer_mode, observation,
                                                pending_deadline, submitted);
            request->tier_session.assign(tier_session_capture);
        } catch (...) {
            release_reserved_capacity();
            throw;
        }

        {
            std::lock_guard lock(queue_mutex_);
            if (stopping_ || failed_) {
                --outstanding_;
                throw RequestError(RequestErrorKind::Unavailable,
                                   "inference engine is unavailable");
            }
            pending_.push_back(request);
        }
        request_admission_check();
        queue_cv_.notify_one();
        return Submission(*this, std::move(request));
    }

    [[nodiscard]] MemorySummary memory_summary() const {
        std::scoped_lock lock(execution_mutex_);
        MemorySummary out                      = instance_.program->memory_summary();
        const KvCapacityResolution& resolution = instance_.kv_capacity_resolution;
        out.kv_capacity_mode                   = resolution.mode;
        out.kv_capacity_page_groups            = resolution.main_page_groups;
        out.kv_capacity_max_page_groups        = resolution.maximum_main_page_groups;
        out.minimum_runtime_reservation_bytes  = resolution.minimum_runtime_reservation_bytes;
        out.kv_capacity_increment_bytes        = resolution.bytes_per_additional_main_page_group;
        out.runtime_reservation_bytes          = resolution.runtime_reservation_bytes;
        out.available_after_weights_bytes      = resolution.available_after_weights_bytes;
        out.available_after_startup_bytes      = resolution.available_after_startup_bytes;
        out.kv_capacity_headroom_bytes         = resolution.automatic_headroom_bytes;
        out.planned_slack_bytes                = resolution.planned_slack_bytes;
        return out;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        std::lock_guard lock(stats_mutex_);
        return published_stats_;
    }

    [[nodiscard]] EngineSnapshot snapshot() const {
        EngineSnapshot out;
        out.media = instance_.frontend.media_cache_summary();
        out.stamp =
            SnapshotStamp{0, static_cast<std::uint64_t>(
                                 std::chrono::steady_clock::now().time_since_epoch().count())};
        out.runtime = runtime_stats();
        // This route has no rank workers; report the resident device as rank 0 so the snapshot
        // describes the allocation instead of leaving it empty.
        ninfer::RankSnapshot rank;
        rank.rank   = 0;
        rank.node   = 0;
        rank.stamp  = out.stamp;
        rank.memory = rank_memory_usage(instance_.program->memory_summary());
        out.ranks.push_back(std::move(rank));
        return out;
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

    void reset_measurement_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

private:
    static constexpr int kTierPolicyExperts               = 512;
    static constexpr std::size_t kTierPolicyCacheCapacity = 64;

    // The tier policy is on by default; NINFER_TIER_POLICY=0 disables it entirely
    // (isolation for tier-path crashes). The knob env vars: NINFER_TIER_SWAPS_PER_LAYER
    // caps the promote/demote pairs per layer per pass (default 2), NINFER_TIER_PIN_TOPK
    // is the per-layer global most-used expert count to keep hot (0 = off), and
    // NINFER_TIER_PIN_EVERY is the request interval for the global pin pass.
    [[nodiscard]] static bool tier_policy_enabled() noexcept {
        static const bool enabled = [] {
            const char* value = std::getenv("NINFER_TIER_POLICY");
            return value == nullptr || std::string_view{value} != "0";
        }();
        return enabled;
    }

    [[nodiscard]] static int tier_env_int(const char* name, int fallback) noexcept {
        const char* value = std::getenv(name);
        if (value == nullptr) { return fallback; }
        const int parsed = std::atoi(value);
        return parsed > 0 ? parsed : fallback;
    }

    [[nodiscard]] static int tier_swaps_per_layer() noexcept {
        static const int value = tier_env_int("NINFER_TIER_SWAPS_PER_LAYER", 2);
        return value;
    }

    [[nodiscard]] static int tier_pin_topk() noexcept {
        static const int value = tier_env_int("NINFER_TIER_PIN_TOPK", 0);
        return value;
    }

    [[nodiscard]] static int tier_pin_every() noexcept {
        static const int value = tier_env_int("NINFER_TIER_PIN_EVERY", 8);
        return value;
    }

    // The usage-ledger aging interval in requests (the halving period).
    [[nodiscard]] static int tier_age_every() noexcept {
        static const int value = tier_env_int("NINFER_TIER_AGE_EVERY", 64);
        return value;
    }

    // The class-split cosine-distance threshold: a layer's request vector diverging more
    // than this from the class centroid re-keys the request under a fingerprint-derived
    // class, so an atypical request does not pollute the coarse class's expert set.
    // 0 = off.
    [[nodiscard]] static double tier_split_threshold() noexcept {
        const char* value = std::getenv("NINFER_TIER_SPLIT");
        if (value == nullptr) { return 0.6; }
        const double parsed = std::atof(value);
        return parsed > 0.0 ? parsed : 0.0;
    }

    // The burst ratchet: a class's first NINFER_TIER_BURST_REQUESTS requests use
    // NINFER_TIER_BURST_BUDGET swaps per layer instead of the steady budget, front-loading
    // the working-set promotion so the steady state arrives sooner. The total swap I/O is
    // unchanged; only its distribution across requests shifts. The defaults suit the
    // product contract's long-lived serve (one resident model, 1-8 active requests): the
    // first requests absorb the ratchet, then every later request is swap-free. A bursty
    // short-session workload should set NINFER_TIER_BURST_REQUESTS=0 to spread the cost.
    [[nodiscard]] static int tier_burst_requests() noexcept {
        static const int value = tier_env_int("NINFER_TIER_BURST_REQUESTS", 10);
        return value;
    }

    [[nodiscard]] static int tier_burst_budget() noexcept {
        static const int value = tier_env_int("NINFER_TIER_BURST_BUDGET", 8);
        return value;
    }

    // SP-4 tier policy: attribute one terminal request's expert usage to its session and
    // log the per-layer counts. Reads and resets the gate-up bank's activation counters.
    void tier_observe_request(const Request& request) {
        if (instance_.model == nullptr || tier_banks_ == 0) { return; }
        if (!tier_policy_enabled()) { return; }
        const std::string_view session{request.tier_session};
        if (session.empty()) { return; }
        // With more than one request active, the global counters mix every active
        // request's experts (plus speculative traffic); attributing them to this
        // session would credit the wrong class. Read-and-reset into a discard buffer
        // so nothing misattributes and the next single-active completion starts clean.
        std::size_t active = 0;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            active += slots_[lane] != nullptr ? 1 : 0;
        }
        if (active > 1) {
            std::vector<std::uint32_t> discarded(static_cast<std::size_t>(kTierPolicyExperts), 0);
            for (int layer = 0; layer < tier_banks_; ++layer) {
                const auto* bank = instance_.model->tier_gate_up_bank(layer);
                if (bank == nullptr || bank->expert_activations == nullptr) { continue; }
                ops::read_and_reset_expert_activations_into(*bank, discarded,
                                                            device_.execution_view());
            }
            CUDA_CHECK(cudaStreamSynchronize(device_.execution_view().stream()));
            return;
        }
        const auto observe_start = std::chrono::steady_clock::now();
        // The batched readback: every bank's copy enqueues on the stream, then one
        // synchronization covers all of them - the 48 per-bank syncs here cost ~0.65ms.
        std::vector<std::uint32_t> all_counts(static_cast<std::size_t>(tier_banks_) *
                                                  static_cast<std::size_t>(kTierPolicyExperts),
                                              0);
        std::vector<int> enqueued_layers;
        enqueued_layers.reserve(static_cast<std::size_t>(tier_banks_));
        for (int layer = 0; layer < tier_banks_; ++layer) {
            const auto* bank = instance_.model->tier_gate_up_bank(layer);
            if (bank == nullptr || bank->expert_activations == nullptr) { continue; }
            const auto offset = static_cast<std::size_t>(enqueued_layers.size()) *
                                static_cast<std::size_t>(kTierPolicyExperts);
            ops::read_and_reset_expert_activations_into(
                *bank, std::span{all_counts}.subspan(offset), device_.execution_view());
            enqueued_layers.push_back(layer);
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.execution_view().stream()));
        const auto split     = tier_split_threshold();
        int divergent_layers = 0;
        for (std::size_t i = 0; i < enqueued_layers.size(); ++i) {
            const auto offset       = i * static_cast<std::size_t>(kTierPolicyExperts);
            const auto layer_counts = std::span{all_counts}.subspan(offset);
            // Exactly one session record per layer. The divergence split marks atypical
            // requests but stores nothing: the fingerprint entries were never prefetched
            // (tier_prefetch only looks up the session key), so they only evicted real
            // classes from the LRU.
            if (split > 0.0 &&
                tier_policy_.observe(session, enqueued_layers[i], layer_counts, split)) {
                divergent_layers += 1;
            }
        }
        if (divergent_layers > 0) {
            std::fprintf(stderr, "[tierprof] split layers=%d\n", divergent_layers);
        }
        const auto stats      = tier_policy_.stats();
        const auto observe_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                    std::chrono::steady_clock::now() - observe_start)
                                    .count();
        std::fprintf(stderr, "[tierprof] observed requests=%zu cache_hits=%zu observe_us=%lld\n",
                     stats.requests, stats.cache_hits, static_cast<long long>(observe_us));
        tier_policy_.age_if_due(stats.requests, tier_age_every());
        if (tier_pin_topk() > 0 && tier_pin_every() > 0 && stats.requests % tier_pin_every() == 0) {
            tier_pin_top_experts();
        }
    }

    // SP-4 tier policy: the tiered residency table is device memory; enqueue its
    // device-to-host copy on the execution stream without synchronizing. The caller
    // synchronizes once after enqueueing all layers - a per-layer sync here costs ~2.4ms
    // each (116ms for 48 layers measured).
    void tier_enqueue_residency_read(const ops::FlashNextExpertBank& bank,
                                     std::span<std::uint32_t> out) const {
        CUDA_CHECK(cudaMemcpyAsync(out.data(), bank.expert_residency,
                                   out.size() * sizeof(std::uint32_t), cudaMemcpyDeviceToHost,
                                   device_.execution_view().stream()));
    }

    // Applies at most `count` promote/demote pairs to both banks of one layer: the promote
    // candidates are taken in order, the demote victims are the least-used currently-hot
    // experts outside `protect`. `residency` is the layer's pass-1 residency table; its
    // entries feed the no-sync swap variant.
    void tier_apply_layer_swaps(int layer, const ops::FlashNextExpertBank& bank,
                                const ops::FlashNextExpertBank& down,
                                const std::vector<int>& promote,
                                const std::vector<std::uint8_t>& hot,
                                const std::vector<std::uint8_t>& protect, std::size_t count,
                                const std::vector<std::uint32_t>& residency) {
        // One lock for the whole layer: the residency snapshot in `residency` is only
        // valid while no other swap pass is rewriting it.
        const std::lock_guard lock{tier_swap_mutex_};
        auto demote = tier_policy_.bottom_experts(
            layer, static_cast<int>(std::min(promote.size(), count)), hot, protect);
        for (std::size_t i = 0; i < demote.size() && i < promote.size(); ++i) {
            const auto promote_entry = residency[static_cast<std::size_t>(promote[i])];
            const auto demote_entry  = residency[static_cast<std::size_t>(demote[i])];
            ops::swap_expert_tier_with_residency(bank, promote[i], demote[i], promote_entry,
                                                 demote_entry, device_.execution_view());
            ops::swap_expert_tier_with_residency(down, promote[i], demote[i], promote_entry,
                                                 demote_entry, device_.execution_view());
            ++tier_swaps_last_;
            std::fprintf(stderr, "[tierprof] layer=%d promote=%d demote=%d\n", layer, promote[i],
                         demote[i]);
        }
    }

    // SP-4 tier policy: on a repeat session, promote the experts this session previously
    // used into the hot tier and demote the least-used hot experts to make room.
    void tier_prefetch(const std::string_view session) {
        if (instance_.model == nullptr || tier_banks_ == 0) { return; }
        if (session.empty() || !tier_policy_.cached(session)) { return; }
        if (!tier_policy_enabled()) { return; }
        const auto burst =
            tier_burst_requests() > 0 &&
            tier_policy_.class_requests(session) < static_cast<std::size_t>(tier_burst_requests());
        const auto budget =
            static_cast<std::size_t>(burst ? tier_burst_budget() : tier_swaps_per_layer());
        const auto prefetch_start = std::chrono::steady_clock::now();
        // Pass 1: enqueue every layer's residency copy, then one synchronization.
        std::vector<std::vector<std::uint32_t>> residencies(static_cast<std::size_t>(tier_banks_));
        std::vector<int> read_layers;
        read_layers.reserve(static_cast<std::size_t>(tier_banks_));
        for (int layer = 0; layer < tier_banks_; ++layer) {
            const auto* bank = instance_.model->tier_gate_up_bank(layer);
            if (bank == nullptr || bank->expert_residency == nullptr) { continue; }
            auto& residency = residencies[static_cast<std::size_t>(layer)];
            residency.resize(static_cast<std::size_t>(bank->experts), 0);
            tier_enqueue_residency_read(*bank, residency);
            read_layers.push_back(layer);
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.execution_view().stream()));
        const auto pass1_us = std::chrono::duration_cast<std::chrono::microseconds>(
                                  std::chrono::steady_clock::now() - prefetch_start)
                                  .count();
        // Pass 2: the host-side selection and the swaps.
        for (const int layer : read_layers) {
            const auto mask  = tier_policy_.cached_mask(session, layer);
            const auto* bank = instance_.model->tier_gate_up_bank(layer);
            const auto* down = instance_.model->tier_down_bank(layer);
            if (mask.empty() || bank == nullptr || down == nullptr) { continue; }
            const auto& residency = residencies[static_cast<std::size_t>(layer)];
            const auto experts    = residency.size();
            std::vector<std::uint8_t> hot(experts, 0);
            std::vector<int> warm;
            for (std::size_t e = 0; e < experts; ++e) {
                const bool is_warm = (residency[e] & 0x80000000u) != 0;
                hot[e]             = is_warm ? 0 : 1;
                if (is_warm && mask[e] != 0) { warm.push_back(static_cast<int>(e)); }
            }
            if (warm.empty()) { continue; }
            // The burst budget makes the order matter: the class's most-exercised warm
            // experts go first, not the arbitrary id order.
            auto ranked = tier_policy_.class_top(session, layer, static_cast<int>(warm.size()));
            std::vector<int> ordered;
            ordered.reserve(warm.size());
            for (const int e : ranked) {
                if (hot[static_cast<std::size_t>(e)] == 0) { ordered.push_back(e); }
            }
            // The protect set = every cached session's experts plus the global top-K.
            // Without the union, one class's prefetch pass demotes another class's
            // promoted experts and the next pass of that class re-promotes them.
            std::vector<std::uint8_t> protect = tier_policy_.all_sessions_mask(layer);
            tier_append_global_protect(layer, protect);
            tier_apply_layer_swaps(layer, *bank, *down, ordered, hot, protect, budget, residency);
        }
        // PER-RANK, ONCE PER REQUEST: the swap count and the drain time, because the asymmetric
        // wait this instrument exists to measure is HOST-SIDE WAITING BETWEEN ENQUEUES, which no
        // enqueue counter can see. The rank is the device ordinal.
        //
        // WHAT ITS ZERO MEANS: on the 27B nvfp4.v3 lane tier_banks_ is 0 (engine_core.h:79 reads
        // instance.model->tier_bank_count()), so tier_prefetch returns before pass 1 and this line
        // never prints. That is an INACTIVITY, not an agreement -- do not read the absence of
        // [tierprof] lines as 'the tier drains are harmless'. They are not dead code: they are
        // correct reasoning about a configuration this lane does not have, and when the tiered lane
        // is exercised the cudaStreamSynchronize at engine_core.h:534 and the one at
        // flash_next_moe.cu:1541 are waiting for it. The cost here is nothing; on a tiered lane it
        // is one fprintf per request.
        std::fprintf(stderr, "[tierprof] rank=%d swaps=%zu prefetch_us=%lld pass1_us=%lld\n",
                     device_.device().index(), tier_swaps_last_,
                     static_cast<long long>(std::chrono::duration_cast<std::chrono::microseconds>(
                                                std::chrono::steady_clock::now() - prefetch_start)
                                                .count()),
                     static_cast<long long>(pass1_us));
        tier_swaps_last_ = 0;
    }

    // SP-4 tier policy: the global pin pass. Every `NINFER_TIER_PIN_EVERY` requests,
    // promote the globally most-used warm experts per layer and protect the top-K from
    // demotion in every later pass, so the steady-state hot tier keeps the load-bearing
    // experts resident regardless of which session is active.
    void tier_pin_top_experts() {
        if (instance_.model == nullptr || tier_banks_ == 0) { return; }
        const auto topk = tier_pin_topk();
        if (topk <= 0) { return; }
        const auto budget = static_cast<std::size_t>(tier_swaps_per_layer());
        // Pass 1: enqueue every layer's residency copy, then one synchronization.
        std::vector<std::vector<std::uint32_t>> residencies(static_cast<std::size_t>(tier_banks_));
        std::vector<int> read_layers;
        read_layers.reserve(static_cast<std::size_t>(tier_banks_));
        for (int layer = 0; layer < tier_banks_; ++layer) {
            const auto* bank = instance_.model->tier_gate_up_bank(layer);
            if (bank == nullptr || bank->expert_residency == nullptr) { continue; }
            auto& residency = residencies[static_cast<std::size_t>(layer)];
            residency.resize(static_cast<std::size_t>(bank->experts), 0);
            tier_enqueue_residency_read(*bank, residency);
            read_layers.push_back(layer);
        }
        CUDA_CHECK(cudaStreamSynchronize(device_.execution_view().stream()));
        // Pass 2: the host-side selection and the swaps.
        for (const int layer : read_layers) {
            const auto* bank = instance_.model->tier_gate_up_bank(layer);
            const auto* down = instance_.model->tier_down_bank(layer);
            if (bank == nullptr || down == nullptr) { continue; }
            const auto& residency = residencies[static_cast<std::size_t>(layer)];
            const auto experts    = residency.size();
            std::vector<std::uint8_t> hot(experts, 0);
            std::vector<int> warm_top;
            for (std::size_t e = 0; e < experts; ++e) {
                const bool is_warm = (residency[e] & 0x80000000u) != 0;
                hot[e]             = is_warm ? 0 : 1;
            }
            for (const int e : tier_policy_.top_experts(layer, topk)) {
                if (hot[static_cast<std::size_t>(e)] == 0) { warm_top.push_back(e); }
            }
            if (warm_top.empty()) { continue; }
            // The protect set = the global top-K plus every cached session's experts.
            std::vector<std::uint8_t> protect = tier_policy_.all_sessions_mask(layer);
            for (const int e : tier_policy_.top_experts(layer, topk)) {
                protect[static_cast<std::size_t>(e)] = 1;
            }
            tier_apply_layer_swaps(layer, *bank, *down, warm_top, hot, protect, budget, residency);
        }
    }

    // Extends a protect mask with the global top-K experts of one layer.
    void tier_append_global_protect(int layer, std::vector<std::uint8_t>& protect) const {
        const auto topk = tier_pin_topk();
        if (topk <= 0) { return; }
        for (const int e : tier_policy_.top_experts(layer, topk)) {
            protect[static_cast<std::size_t>(e)] = 1;
        }
    }

    enum class HostWorkClass : std::uint8_t {
        Decode,
        Prefill,
        Control,
    };

    using EngineHostPhase = RequestEngineHostPhase;

    [[nodiscard]] static nvtx::Name phase_range_name(EngineHostPhase phase) noexcept {
        switch (phase) {
        case EngineHostPhase::Boundary:
            return nvtx::Name::EngineBoundary;
        case EngineHostPhase::CommitOutput:
            return nvtx::Name::EngineCommitOutput;
        case EngineHostPhase::Maintenance:
            return nvtx::Name::EngineMaintenance;
        }
        return nvtx::Name::EngineBoundary;
    }

    struct ActiveExposure {
        std::shared_ptr<Request> request;
        std::uint32_t lane = 0;
    };

    struct ActiveExposureSet {
        std::array<ActiveExposure, kMaximumConcurrency> entries{};
        std::size_t size = 0;
    };

    struct HostPhaseMeasurement {
        Clock::time_point started;
        std::uint64_t accounted_before = 0;
        ActiveExposureSet exposed;
    };

    [[nodiscard]] static std::uint64_t elapsed_ns(Clock::time_point started,
                                                  Clock::time_point finished) noexcept {
        const auto count =
            std::chrono::duration_cast<std::chrono::nanoseconds>(finished - started).count();
        return count > 0 ? static_cast<std::uint64_t>(count) : 0;
    }

    [[nodiscard]] ActiveExposureSet active_exposure_set() const {
        ActiveExposureSet result;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            result.entries[result.size++] = ActiveExposure{.request = slots_[lane], .lane = lane};
        }
        return result;
    }

    [[nodiscard]] HostPhaseMeasurement begin_host_phase() const {
        return HostPhaseMeasurement{
            .started          = Clock::now(),
            .accounted_before = worker_accounted_elapsed_ns_,
            .exposed          = active_exposure_set(),
        };
    }

    void set_host_work_class(HostWorkClass work_class,
                             std::span<const std::uint32_t> decode_lanes = {}) noexcept {
        current_host_work_class_   = work_class;
        current_decode_lane_count_ = decode_lanes.size();
        for (std::size_t i = 0; i < decode_lanes.size(); ++i) {
            current_decode_lanes_[i] = decode_lanes[i];
        }
    }

    [[nodiscard]] bool current_decode_contains(std::uint32_t lane) const noexcept {
        return std::find(current_decode_lanes_.begin(),
                         current_decode_lanes_.begin() +
                             static_cast<std::ptrdiff_t>(current_decode_lane_count_),
                         lane) != current_decode_lanes_.begin() +
                                      static_cast<std::ptrdiff_t>(current_decode_lane_count_);
    }

    void add_class_host_time(std::uint64_t host_ns, std::uint64_t device_wait_ns) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        switch (current_host_work_class_) {
        case HostWorkClass::Decode:
            stats.decode_host_ns += host_ns;
            stats.decode_device_wait_ns += device_wait_ns;
            break;
        case HostWorkClass::Prefill:
            stats.prefill_host_ns += host_ns;
            stats.prefill_device_wait_ns += device_wait_ns;
            break;
        case HostWorkClass::Control:
            stats.control_host_ns += host_ns;
            stats.control_device_wait_ns += device_wait_ns;
            break;
        }
    }

    void expose_engine_phase(const ActiveExposureSet& exposed, EngineHostPhase phase,
                             std::uint64_t elapsed) noexcept {
        for (std::size_t i = 0; i < exposed.size; ++i) {
            const ActiveExposure& exposure = exposed.entries[i];
            RequestHostTiming& timing      = exposure.request->host_timing;
            timing.expose_engine(phase, elapsed,
                                 current_host_work_class_ == HostWorkClass::Decode &&
                                     current_decode_contains(exposure.lane));
        }
    }

    void finish_engine_phase(const HostPhaseMeasurement& measurement,
                             EngineHostPhase phase) noexcept {
        const std::uint64_t wall    = elapsed_ns(measurement.started, Clock::now());
        const std::uint64_t nested  = worker_accounted_elapsed_ns_ - measurement.accounted_before;
        const std::uint64_t own     = wall > nested ? wall - nested : 0;
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        switch (phase) {
        case EngineHostPhase::Boundary:
            stats.engine_boundary_ns += own;
            break;
        case EngineHostPhase::CommitOutput:
            stats.engine_commit_output_ns += own;
            break;
        case EngineHostPhase::Maintenance:
            stats.engine_maintenance_ns += own;
            break;
        }
        add_class_host_time(own, 0);
        expose_engine_phase(measurement.exposed, phase, own);
        worker_accounted_elapsed_ns_ += own;
    }

    void record_program_timing(runtime::ExecutionTiming timing,
                               const ActiveExposureSet& exposed) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        stats.program_submit_ns += timing.submit_host_ns;
        stats.program_post_ns += timing.post_host_ns;
        stats.device_wait_ns += timing.device_wait_ns;
        add_class_host_time(timing.host_ns(), timing.device_wait_ns);
        for (std::size_t i = 0; i < exposed.size; ++i) {
            const ActiveExposure& exposure = exposed.entries[i];
            RequestHostTiming& request     = exposure.request->host_timing;
            request.expose_program(timing, current_host_work_class_ == HostWorkClass::Decode &&
                                               current_decode_contains(exposure.lane));
        }
        worker_accounted_elapsed_ns_ += timing.elapsed_ns();
    }

    void finish_program_call(const HostPhaseMeasurement& measurement,
                             runtime::ExecutionTiming timing) noexcept {
        const std::uint64_t wall     = elapsed_ns(measurement.started, Clock::now());
        const std::uint64_t nested   = worker_accounted_elapsed_ns_ - measurement.accounted_before;
        const std::uint64_t observed = timing.elapsed_ns() + nested;
        if (wall > observed) { timing.submit_host_ns += wall - observed; }
        record_program_timing(timing, measurement.exposed);
    }

    void record_detail(std::uint64_t RuntimeHostWorkStats::* elapsed_member,
                       std::uint64_t RuntimeHostWorkStats::* invocation_member,
                       Clock::time_point started) noexcept {
        RuntimeHostWorkStats& stats = cumulative_stats_.host_work;
        stats.*elapsed_member += elapsed_ns(started, Clock::now());
        ++(stats.*invocation_member);
    }

    class DetailScope {
    public:
        DetailScope(EngineCore& owner, std::uint64_t RuntimeHostWorkStats::* elapsed_member,
                    std::uint64_t RuntimeHostWorkStats::* invocation_member,
                    nvtx::Name range_name) noexcept
            : owner_(owner), elapsed_member_(elapsed_member), invocation_member_(invocation_member),
              started_(Clock::now()) {
            range_.emplace(range_name, nvtx::Category::Control);
        }

        ~DetailScope() {
            range_.reset();
            owner_.record_detail(elapsed_member_, invocation_member_, started_);
        }

        DetailScope(const DetailScope&)            = delete;
        DetailScope& operator=(const DetailScope&) = delete;

    private:
        EngineCore& owner_;
        std::uint64_t RuntimeHostWorkStats::* elapsed_member_;
        std::uint64_t RuntimeHostWorkStats::* invocation_member_;
        Clock::time_point started_;
        std::optional<nvtx::ScopedRange> range_;
    };

    class EnginePhaseScope {
    public:
        EnginePhaseScope(EngineCore& owner, EngineHostPhase phase)
            : owner_(owner), phase_(phase), measurement_(owner.begin_host_phase()) {
            range_.emplace(phase_range_name(phase), nvtx::Category::Runtime);
        }

        ~EnginePhaseScope() { finish(); }

        EnginePhaseScope(const EnginePhaseScope&)            = delete;
        EnginePhaseScope& operator=(const EnginePhaseScope&) = delete;

        void pause_range() noexcept { range_.reset(); }

        void resume_range() noexcept {
            if (active_ && !range_) {
                range_.emplace(phase_range_name(phase_), nvtx::Category::Runtime);
            }
        }

        void finish() noexcept {
            if (!active_) { return; }
            range_.reset();
            owner_.finish_engine_phase(measurement_, phase_);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        EngineHostPhase phase_;
        HostPhaseMeasurement measurement_;
        std::optional<nvtx::ScopedRange> range_;
        bool active_ = true;
    };

    class ProgramCallScope {
    public:
        explicit ProgramCallScope(EngineCore& owner)
            : owner_(owner), measurement_(owner.begin_host_phase()) {}

        ~ProgramCallScope() noexcept { finish(failed_timing_); }

        ProgramCallScope(const ProgramCallScope&)            = delete;
        ProgramCallScope& operator=(const ProgramCallScope&) = delete;

        [[nodiscard]] runtime::ExecutionTiming& failed_timing() noexcept { return failed_timing_; }

        void finish(runtime::ExecutionTiming timing) noexcept {
            if (!active_) { return; }
            owner_.finish_program_call(measurement_, timing);
            active_ = false;
        }

    private:
        EngineCore& owner_;
        HostPhaseMeasurement measurement_;
        runtime::ExecutionTiming failed_timing_;
        bool active_ = true;
    };

    void publish_runtime_stats() {
        HostPhaseMeasurement measurement = begin_host_phase();
        std::optional<nvtx::ScopedRange> phase_range;
        phase_range.emplace(nvtx::Name::EngineMaintenance, nvtx::Category::Runtime);
        const Clock::time_point detail_started = Clock::now();
        std::optional<nvtx::ScopedRange> detail_range;
        detail_range.emplace(nvtx::Name::StatsPublication, nvtx::Category::Control);
        RuntimeStats snapshot = cumulative_stats_;
        resources_.populate_runtime_stats(*instance_.program, snapshot);
        {
            std::lock_guard lock(queue_mutex_);
            snapshot.waiting_requests = static_cast<std::uint32_t>(pending_.size());
        }
        snapshot.prefilling_requests = 0;
        if (const auto lane = scheduler_.prefill_lane();
            lane && slots_[*lane] != nullptr && !slots_[*lane]->capture_pending) {
            ++snapshot.prefilling_requests;
        }
        if (const auto lane = scheduler_.parked_prefill_lane(); lane && slots_[*lane] != nullptr) {
            ++snapshot.prefilling_requests;
        }
        snapshot.materializing_requests = materializing_.has_value() ? 1U : 0U;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] == nullptr) { continue; }
            ++snapshot.running_requests;
            if (slots_[lane]->is_decode_ready()) { ++snapshot.decode_ready_requests; }
            if (slots_[lane]->capture_pending) { ++snapshot.capture_pending_requests; }
            if (slots_[lane]->terminal_reason) { ++snapshot.terminal_pending_requests; }
        }
        detail_range.reset();
        record_detail(&RuntimeHostWorkStats::stats_publication_ns,
                      &RuntimeHostWorkStats::stats_publication_invocations, detail_started);
        phase_range.reset();
        finish_engine_phase(measurement, EngineHostPhase::Maintenance);
        snapshot.host_work = cumulative_stats_.host_work;
        std::lock_guard lock(stats_mutex_);
        published_stats_ = snapshot;
    }

    void record_admission_block(typename ResourceManagement::BlockReason reason) noexcept {
        using BlockReason = typename ResourceManagement::BlockReason;
        switch (reason) {
        case BlockReason::ContextTransaction:
            ++cumulative_stats_.admission_blocked_context_transaction;
            break;
        case BlockReason::UnsettledStateFork:
            ++cumulative_stats_.admission_blocked_unsettled_state_fork;
            break;
        case BlockReason::NoFreeLane:
            ++cumulative_stats_.admission_blocked_no_free_lane;
            break;
        case BlockReason::NoFeasiblePlan:
            ++cumulative_stats_.admission_blocked_no_feasible_plan;
            break;
        case BlockReason::None:
            break;
        }
    }

    void record_prefix_selection(const RequestPlanSummary& summary) noexcept {
        switch (summary.prefix_reuse_path) {
        case PrefixReusePath::Root:
            ++cumulative_stats_.root_selections;
            break;
        case PrefixReusePath::PrivateEndpoint:
            ++cumulative_stats_.private_endpoint_selections;
            break;
        case PrefixReusePath::PrivateTurnClosure:
            ++cumulative_stats_.private_turn_closure_selections;
            break;
        case PrefixReusePath::PrivateResponseReplay:
            ++cumulative_stats_.private_response_replay_selections;
            break;
        case PrefixReusePath::PrivateLongAnchor:
            ++cumulative_stats_.private_long_anchor_selections;
            break;
        case PrefixReusePath::SharedStablePrefix:
            ++cumulative_stats_.shared_stable_prefix_selections;
            break;
        }
        // The generic core's vocabulary: a non-root selection is a checkpoint selection. The
        // private_* counters above stay the lane's detailed breakdown.
        if (summary.prefix_reuse_path != PrefixReusePath::Root) {
            ++cumulative_stats_.checkpoint_selections;
        }
        cumulative_stats_.reused_prompt_tokens += summary.reusable_prompt_tokens;
        cumulative_stats_.prompt_tokens += summary.prompt_tokens;
        cumulative_stats_.last_selected_frontier_tokens = summary.reusable_prompt_tokens;
        reuse_trace_line(
            0,
            "admitted: prompt_tokens=%u reused_prompt_tokens=%u path=%d (reported hit) "
            "cumulative_reused=%llu",
            summary.prompt_tokens, summary.reusable_prompt_tokens,
            static_cast<int>(summary.prefix_reuse_path),
            static_cast<unsigned long long>(cumulative_stats_.reused_prompt_tokens));
    }

    GenerationResult wait_for_request(std::shared_ptr<Request> request, OutputSink* sink,
                                      const CancellationView& cancellation) {
        struct ConsumerGuard {
            EngineCore* owner;
            std::shared_ptr<Request> request;

            ~ConsumerGuard() { owner->release_consumer(request); }
        } guard{this, request};

        std::exception_ptr caller_error;
        std::optional<GenerationStart> start;
        std::optional<PromptProgress> progress;
        std::vector<typename Request::StreamEvent> events;
        for (;;) {
            start.reset();
            progress.reset();
            events.clear();
            bool done = false;
            {
                std::unique_lock lock(request->mutex);
                request->cv.wait_for(lock, std::chrono::milliseconds(10), [&] {
                    return request->response_done || request->stream_start.has_value() ||
                           request->stream_progress.has_value() || !request->events.empty();
                });
                start = std::move(request->stream_start);
                request->stream_start.reset();
                progress = std::move(request->stream_progress);
                request->stream_progress.reset();
                events.swap(request->events);
                done = request->response_done;
            }

            if (caller_error == nullptr && sink != nullptr) {
                try {
                    if (start) { sink->start(std::move(*start)); }
                    if (progress) { sink->progress(std::move(*progress)); }
                    for (auto& event : events) {
                        if (auto* timing = std::get_if<GenerationTimingObservation>(&event)) {
                            sink->timing(std::move(*timing));
                        } else {
                            OutputEvent published = std::move(std::get<OutputDelta>(event));
                            sink->publish(std::move(published));
                        }
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    request_admission_check();
                    queue_cv_.notify_one();
                }
            }

            if (caller_error == nullptr) {
                try {
                    if (cancellation.requested()) {
                        request->cancelled.store(true, std::memory_order_release);
                        request_admission_check();
                        queue_cv_.notify_one();
                    }
                } catch (...) {
                    caller_error = std::current_exception();
                    request->cancelled.store(true, std::memory_order_release);
                    request_admission_check();
                    queue_cv_.notify_one();
                }
            }
            if (!done) { continue; }

            if (caller_error != nullptr) { std::rethrow_exception(caller_error); }
            std::lock_guard lock(request->mutex);
            if (request->error != nullptr) { std::rethrow_exception(request->error); }
            return std::move(request->result);
        }
    }

    enum class AdmissionProgress : std::uint8_t {
        None,
        ControlProgress,
    };

    // Coalesces admission-visible queue/resource changes. Ordinary prefill/decode progress does not
    // re-arm a temporarily blocked inspection.
    void request_admission_check() noexcept {
        admission_check_pending_.store(true, std::memory_order_release);
    }

    [[nodiscard]] bool consume_admission_check() noexcept {
        return admission_check_pending_.exchange(false, std::memory_order_acq_rel);
    }

    struct MaterializingRequest {
        std::shared_ptr<Request> request;
        LaneId destination;
        GenerationBudget budget;
        RequestPlanSummary summary;
        BackfillClass backfill_class   = BackfillClass::None;
        std::uint64_t protection_epoch = 0;
        Clock::time_point started;
    };

    [[nodiscard]] std::optional<GenerationTimingObservation>
    record_committed_output(const std::shared_ptr<Request>& request,
                            std::uint32_t accepted_tokens) {
        if (accepted_tokens == 0) { return std::nullopt; }
        cumulative_stats_.generated_tokens += accepted_tokens;
        // Both wall bounds are recorded for every request, as the generic engine does: the serve
        // layer renders prompt and generation wall time into the protocol timings block, which is
        // not an optional observation. The flags below only add the per-phase observations.
        const Clock::time_point now = Clock::now();
        if (!request->first_token) { request->first_token = now; }
        request->last_token = now;
        if (!request->observation.phase_timings && !request->observation.live_timings) {
            return std::nullopt;
        }
        if (!request->admitted_at || !request->first_token) {
            throw std::logic_error("committed output has no observed admission boundary");
        }
        if (!request->observation.live_timings) { return std::nullopt; }
        if (request->generated.size() > std::numeric_limits<std::uint32_t>::max()) {
            throw std::overflow_error("generated token count exceeds observation domain");
        }
        return GenerationTimingObservation{
            .generated_tokens      = static_cast<std::uint32_t>(request->generated.size()),
            .prompt_elapsed_ns     = elapsed_ns(*request->admitted_at, *request->first_token),
            .generation_elapsed_ns = elapsed_ns(*request->first_token, *request->last_token),
        };
    }

    void append_output(const std::shared_ptr<Request>& request, PublishedOutput output,
                       std::optional<GenerationTimingObservation> timing = std::nullopt) {
        if (output.empty() && !timing) { return; }
        const bool streaming = request->consumer_mode == OutputConsumerMode::Streaming;
        {
            std::lock_guard lock(request->mutex);
            if (streaming && timing) { request->events.emplace_back(std::move(*timing)); }
            for (OutputDelta& delta : output) {
                std::string& full = delta.channel == OutputChannel::Reasoning ? request->reasoning
                                                                              : request->content;
                full += delta.text;
                if (streaming) { request->events.emplace_back(std::move(delta)); }
            }
        }
        if (streaming) { request->cv.notify_one(); }
    }

    void publish_prompt_progress(const std::shared_ptr<Request>& request) {
        if (!request->observation.prompt_progress) { return; }
        if (!request->admitted_begin || !request->admitted_at) {
            throw std::logic_error("prompt progress has no admitted request boundary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens ||
            request->computed_prompt_tokens > begin.prompt_tokens - begin.reused_prompt_tokens) {
            throw std::logic_error("prompt progress exceeds the admitted prompt frontier");
        }
        const PromptProgress progress{
            .total_prompt_tokens     = begin.prompt_tokens,
            .reused_prompt_tokens    = begin.reused_prompt_tokens,
            .processed_prompt_tokens = begin.reused_prompt_tokens + request->computed_prompt_tokens,
            .elapsed_ns              = elapsed_ns(*request->admitted_at, Clock::now()),
        };
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->stream_progress = progress;
        }
        request->cv.notify_one();
    }

    void publish_generation_start(const std::shared_ptr<Request>& request, BeginSummary begin) {
        if (request->admitted_begin) {
            throw std::logic_error("request admission published generation start twice");
        }
        request->admitted_begin = begin;
        // The prompt wall bound is recorded for every request; the observation flags only decide
        // which events are published from it.
        request->admitted_at = Clock::now();
        if (request->consumer_mode != OutputConsumerMode::Streaming) { return; }
        {
            std::lock_guard lock(request->mutex);
            if (request->stream_start || request->response_done) {
                throw std::logic_error("streaming request has an invalid generation-start state");
            }
            request->stream_start = GenerationStart{
                .prompt               = request->prompt_summary,
                .reused_prompt_tokens = begin.reused_prompt_tokens,
            };
        }
        request->cv.notify_one();
    }

    void release_reserved_capacity() noexcept {
        std::lock_guard lock(queue_mutex_);
        if (outstanding_ != 0) { --outstanding_; }
    }

    void release_consumer(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            request->consumer_released = true;
            if (request->response_done && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        if (release) { release_reserved_capacity(); }
    }

    void abandon_request(std::shared_ptr<Request> request) noexcept {
        request->cancelled.store(true, std::memory_order_release);
        request_admission_check();
        queue_cv_.notify_one();
        release_consumer(request);
    }

    bool mark_completed(const std::shared_ptr<Request>& request) noexcept {
        bool release = false;
        {
            std::lock_guard lock(request->mutex);
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release                    = true;
            }
        }
        return release;
    }

    void release_planning_state(const std::shared_ptr<Request>& request) noexcept {
        request->base_plan.reset();
    }

    void complete_error(const std::shared_ptr<Request>& request, std::exception_ptr error) {
        release_planning_state(request);
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->error         = std::move(error);
            request->response_done = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    // Best-effort noexcept completion for OOM/fatal paths.  Clears request
    // state (prompt, base_plan, sequence, lane, budget, terminal_reason),
    // releases reserved capacity if the consumer already left, sets
    // response_done, and notifies the consumer.  Each step is individually
    // guarded so a throw on one step does not skip the rest.
    void force_complete_error(const std::shared_ptr<Request>& request,
                              const std::exception_ptr& error) noexcept {
        try {
            request->prompt = {};
        } catch (...) {}
        try {
            request->base_plan.reset();
        } catch (...) {}
        try {
            request->model_state = EngineRequestState::ModelFinished;
        } catch (...) {}
        try {
            request->sequence.reset();
        } catch (...) {}
        try {
            request->lane.reset();
        } catch (...) {}
        try {
            request->budget.reset();
        } catch (...) {}
        try {
            request->terminal_reason.reset();
        } catch (...) {}
        bool release_capacity = false;
        try {
            std::lock_guard lock(request->mutex);
            if (!request->response_done) {
                request->error         = error;
                request->response_done = true;
            }
            if (request->consumer_released && !request->capacity_released) {
                request->capacity_released = true;
                release_capacity           = true;
            }
        } catch (...) {}
        if (release_capacity) {
            try {
                release_reserved_capacity();
            } catch (...) {}
        }
        try {
            request->cv.notify_one();
        } catch (...) {}
    }

    void complete_success(const std::shared_ptr<Request>& request, FinishReason reason) {
        HostPhaseMeasurement completion = begin_host_phase();
        double prompt_wall_seconds      = 0.0;
        double generation_wall_seconds  = 0.0;
        if (request->first_token) {
            if (!request->admitted_at || !request->last_token) {
                throw std::logic_error("observed request completed without stable timing bounds");
            }
            prompt_wall_seconds =
                std::chrono::duration<double>(*request->first_token - *request->admitted_at)
                    .count();
            generation_wall_seconds =
                std::chrono::duration<double>(*request->last_token - *request->first_token).count();
        }
        release_planning_state(request);
        request->prompt      = {};
        request->model_state = EngineRequestState::ModelFinished;
        if (!request->queue_wait_recorded) {
            request->host_timing.queue_wait_ns = elapsed_ns(request->submitted, Clock::now());
            request->queue_wait_recorded       = true;
        }
        GenerationResult result;
        result.prompt              = request->prompt_summary;
        result.generated_token_ids = std::move(request->generated);
        result.token_logprobs      = std::move(request->token_logprobs);
        result.content             = std::move(request->content);
        result.reasoning           = std::move(request->reasoning);
        result.tool_calls          = request->output.take_tool_calls();
        result.tool_call_parse     = request->output.tool_call_parse_diagnostics();
        result.reasoning_tokens    = request->output.reasoning_tokens();
        result.finish_reason       = reason;
        result.matched_stop_string = request->output.matched_stop_string();
        if (request->begin) {
            result.reused_prompt_tokens = request->begin->reused_prompt_tokens;
            result.prefix_reuse_path    = request->begin->prefix_reuse_path;
        }
        result.stats.timings                 = request->generation_timings;
        result.stats.timings.prepare_seconds = request->prepare_seconds;
        result.speculative                   = std::move(request->speculative_stats);
        result.stats.thinking                = request->output.thinking_stats();
        result.materialization               = request->materialization_diagnostics;
        if (request->first_token) {
            result.stats.timings.first_token_seconds =
                request->prepare_seconds +
                std::chrono::duration<double>(*request->first_token - request->submitted).count();
        }
        result.stats.timings.prompt_wall_seconds     = prompt_wall_seconds;
        result.stats.timings.generation_wall_seconds = generation_wall_seconds;
        result.stats.timings.total_seconds =
            request->prepare_seconds +
            std::chrono::duration<double>(Clock::now() - request->submitted).count();
        request->sequence.reset();
        request->lane.reset();
        request->budget.reset();
        request->terminal_reason.reset();
        finish_engine_phase(completion, EngineHostPhase::CommitOutput);
        result.stats.engine_timing           = request->host_timing.public_snapshot();
        result.stats.reused_prompt_tokens    = result.reused_prompt_tokens;
        result.stats.prefix_reuse_path       = result.prefix_reuse_path;
        result.stats.computed_prefill_tokens = request->computed_prompt_tokens;
        result.stats.speculative             = result.speculative;
        {
            std::lock_guard lock(request->mutex);
            if (request->response_done) { return; }
            request->result        = std::move(result);
            request->response_done = true;
        }
        if (mark_completed(request)) { release_reserved_capacity(); }
        request->cv.notify_one();
    }

    void complete_cancelled(const std::shared_ptr<Request>& request) {
        (void)request->output.preview_terminal(FinishReason::Cancelled);
        append_output(request, request->output.commit_preview());
        complete_success(request, FinishReason::Cancelled);
    }

    void complete_detached_cancelled(const std::shared_ptr<Request>& request) {
        try {
            complete_cancelled(request);
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            complete_error(request, error);
            throw;
        }
    }

    void remove_completed_slot(std::uint32_t lane) {
        slots_[lane].reset();
        request_admission_check();
    }

    [[nodiscard]] std::array<bool, kMaximumConcurrency> snapshot_cancellations() const noexcept {
        std::array<bool, kMaximumConcurrency> cancelled{};
        // An already-issued active unit may finish while another row owns the global resource
        // transaction.  Its cancellation cannot release topology until that transaction reaches
        // a stable terminal state.
        if (instance_.program->has_context_transaction()) { return cancelled; }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                cancelled[lane] = slots_[lane]->cancelled.load(std::memory_order_acquire);
            }
        }
        return cancelled;
    }

    bool settle_terminal_requests(HostPhaseMeasurement& boundary) {
        const bool manager_transaction = resources_.context_transaction_kind().has_value();
        const bool program_transaction = instance_.program->has_context_transaction();
        if (manager_transaction != program_transaction) {
            throw std::logic_error("Engine and Program disagree before terminal settlement");
        }
        if (program_transaction) { return false; }

        bool changed = false;
        for (;;) {
            std::optional<std::uint32_t> selected;
            for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                const auto& request = slots_[lane];
                if (request == nullptr || !request->terminal_reason) { continue; }
                if (!selected ||
                    request->publication_order < slots_[*selected]->publication_order) {
                    selected = lane;
                }
            }
            if (!selected) { break; }

            const std::uint32_t lane = *selected;
            const auto request       = slots_[lane];
            if (!request->is_model_finished() || request->capture_pending || !request->sequence ||
                !request->lane || request->lane->value != lane ||
                resources_.lane_state(LaneId{lane}) != LogicalLaneState::TerminalPending) {
                throw std::logic_error("terminal-pending request has invalid ownership");
            }
            const FinishReason reason = *request->terminal_reason;
            auto finished =
                resources_.finish(*instance_.program, *request->lane, *request->sequence);
            request->generation_timings = finished.timings;
            request->speculative_stats  = std::move(finished.speculative);
            request->terminal_reason.reset();

            tier_observe_request(*request);

            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            complete_success(request, reason);
            remove_completed_slot(lane);
            boundary = begin_host_phase();
            changed  = true;
        }
        if (changed) { publish_runtime_stats(); }
        return changed;
    }

    void cancel_active_requests(const std::array<bool, kMaximumConcurrency>& cancelled_at_boundary,
                                HostPhaseMeasurement& boundary) {
        if (instance_.program->has_context_transaction()) { return; }
        bool changed = false;
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            const auto& request = slots_[lane];
            if (request == nullptr || !cancelled_at_boundary[lane]) { continue; }
            if (request->capture_pending) { continue; }
            if (!request->sequence || !request->lane || request->lane->value != lane) {
                throw std::logic_error("active cancellation has no sequence binding");
            }
            (void)request->output.preview_terminal(FinishReason::Cancelled);
            auto aborted = resources_.abort(*instance_.program, *request->lane, *request->sequence);
            request->generation_timings = aborted.timings;
            request->speculative_stats  = std::move(aborted.speculative);
            if (scheduler_.prefill_lane() == lane) { scheduler_.clear_prefill_lane(lane); }
            if (scheduler_.parked_prefill_lane() == lane) {
                scheduler_.clear_parked_prefill_lane(lane);
            }
            append_output(request, request->output.commit_preview());
            finish_engine_phase(boundary, EngineHostPhase::Boundary);
            complete_success(request, FinishReason::Cancelled);
            remove_completed_slot(lane);
            boundary = begin_host_phase();
            changed  = true;
        }
        if (changed) { publish_runtime_stats(); }
    }

    [[nodiscard]] bool expire_pending_requests() {
        std::vector<std::shared_ptr<Request>> cancelled;
        std::vector<std::shared_ptr<Request>> expired;
        bool have_pending = false;
        {
            std::lock_guard lock(queue_mutex_);
            const auto now = Clock::now();
            for (auto it = pending_.begin(); it != pending_.end();) {
                if ((*it)->cancelled.load(std::memory_order_acquire)) {
                    cancelled.push_back(*it);
                    it = pending_.erase(it);
                } else if (now >= (*it)->deadline) {
                    expired.push_back(*it);
                    it = pending_.erase(it);
                } else {
                    ++it;
                }
            }
            have_pending = !pending_.empty();
        }
        for (const auto& request : cancelled) { scheduler_.on_waiting_removed(request->id); }
        for (const auto& request : expired) { scheduler_.on_waiting_removed(request->id); }
        try {
            for (const auto& request : cancelled) { complete_detached_cancelled(request); }
            for (const auto& request : expired) {
                complete_error(request,
                               std::make_exception_ptr(RequestError(
                                   RequestErrorKind::QueueTimeout,
                                   "inference request expired while waiting for admission")));
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            for (const auto& request : cancelled) { complete_error(request, error); }
            for (const auto& request : expired) { complete_error(request, error); }
            throw;
        }
        if (!cancelled.empty() || !expired.empty()) {
            request_admission_check();
            publish_runtime_stats();
        }
        return have_pending;
    }

    void commit_pending(PendingBatch&& pending, std::span<const std::uint32_t> lane_indices,
                        bool decode_round,
                        const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        const std::size_t row_count = lane_indices.size();
        if (row_count == 0 || row_count != pending.row_count() || pending.row_stride() == 0 ||
            (!pending.row_counts().empty() && pending.row_counts().size() != row_count) ||
            pending.tokens().size() < static_cast<std::size_t>(pending.row_stride()) * row_count) {
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            std::array<LaneId, kMaximumConcurrency> invalid_lanes{};
            for (std::size_t row = 0; row < row_count; ++row) {
                invalid_lanes[row] = LaneId{lane_indices[row]};
            }
            resources_.apply_discard(std::span<const LaneId>(invalid_lanes.data(), row_count),
                                     discarded);
            throw std::logic_error("pending batch returned an invalid ragged layout");
        }

        std::array<LaneId, kMaximumConcurrency> lanes{};
        std::array<CommitDecision, kMaximumConcurrency> decisions{};
        std::array<FinishReason, kMaximumConcurrency> finish_reasons{};
        std::array<ContinuationAction, kMaximumConcurrency> continuations{};
        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<std::size_t, kMaximumConcurrency> logprob_sizes{};
        std::array<bool, kMaximumConcurrency> cancelled{};
        bool generated_staged = false;
        std::array<std::shared_ptr<Request>, kMaximumConcurrency> terminal_requests{};
        std::array<std::uint32_t, kMaximumConcurrency> terminal_lanes{};
        std::array<FinishReason, kMaximumConcurrency> terminal_reasons{};
        std::size_t terminal_count = 0;
        for (std::size_t row = 0; row < row_count; ++row) {
            lanes[row] = LaneId{lane_indices[row]};
        }
        const auto rollback_generated = [&]() noexcept {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < row_count; ++row) {
                const auto& request = slots_[lane_indices[row]];
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                    // Reports grow with the tokens they describe, so a rolled-back round has to
                    // drop both halves or the two vectors stop being index-aligned.
                    request->token_logprobs.resize(logprob_sizes[row]);
                }
            }
            generated_staged = false;
        };
        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane = lane_indices[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->sequence || !request->lane ||
                    request->lane->value != lane || !request->budget) {
                    throw std::logic_error("pending row has no active Engine request");
                }
                if (decode_round) { ++request->host_timing.decode_rounds; }
                cancelled[row] = cancelled_at_unit_start[lane];
                const std::int32_t raw_count =
                    pending.row_counts().empty() ? 1 : pending.row_counts()[row];
                if (raw_count <= 0 || raw_count > static_cast<std::int32_t>(pending.row_stride())) {
                    throw std::logic_error("pending row has an invalid licensed extent");
                }
                const std::uint32_t count = static_cast<std::uint32_t>(raw_count);
                const auto row_tokens = pending.tokens().subspan(row * pending.row_stride(),
                                                                 static_cast<std::size_t>(count));
                generated_sizes[row]  = request->generated.size();
                logprob_sizes[row]    = request->token_logprobs.size();
                if (cancelled[row]) {
                    (void)request->output.preview_terminal(FinishReason::Cancelled);
                    decisions[row] = CommitDecision{
                        .accepted_tokens = 0,
                        .terminal        = true,
                        .cancelled       = true,
                    };
                    finish_reasons[row] = FinishReason::Cancelled;
                    continue;
                }
                const OutputDecision decision = request->output.preview_model(
                    row_tokens, request->budget->remaining(), request->budget->limit_reason());
                if (decision.accepted_tokens == 0 || decision.accepted_tokens > count ||
                    (!decision.finished() && decision.accepted_tokens != count) ||
                    (decision.finished() && decision.continuation != ContinuationAction::Decode) ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("output policy returned an invalid licensed prefix");
                }
                decisions[row] = CommitDecision{
                    .accepted_tokens              = decision.accepted_tokens,
                    .terminal                     = decision.finished(),
                    .cancelled                    = false,
                    .prefix_execution_split_after = decision.prefix_execution_split_after,
                };
                finish_reasons[row] = decision.finish_reason;
                continuations[row]  = decision.continuation;
            }
            generated_staged = true;
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (accepted == 0) { continue; }
                const auto& request = slots_[lane_indices[row]];
                if (request->generated.size() > request->generated.capacity() ||
                    accepted > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error("admission did not reserve generated-token capacity");
                }
                const auto first = pending.tokens().begin() +
                                   static_cast<std::ptrdiff_t>(row * pending.row_stride());
                request->generated.insert(request->generated.end(), first,
                                          first + static_cast<std::ptrdiff_t>(accepted));
                if (reports_token_logprobs_) {
                    // These spans view the Program's pinned egress and stop being valid once the
                    // round commits or aborts, so this is where they become owned data.
                    const auto reports = pending.scores();
                    const std::size_t column0 =
                        row * static_cast<std::size_t>(pending.row_stride());
                    if (reports.ranks < 1 ||
                        reports.chosen.size() < column0 + static_cast<std::size_t>(accepted) ||
                        reports.top_ids.size() != reports.top_logprobs.size() ||
                        reports.chosen.size() * static_cast<std::size_t>(reports.ranks) !=
                            reports.top_ids.size()) {
                        throw std::logic_error(
                            "a reported round did not publish one probability per token");
                    }
                    for (std::uint32_t taken = 0; taken < accepted; ++taken) {
                        const std::size_t column = column0 + taken;
                        GeneratedTokenLogprob report;
                        report.token   = first[taken];
                        report.logprob = reports.chosen[column];
                        for (std::int32_t rank = 0; rank < reports.ranks; ++rank) {
                            const std::size_t at = static_cast<std::size_t>(rank) +
                                                   column * static_cast<std::size_t>(reports.ranks);
                            // Ranks past the vocabulary hold the defined negative sentinel and end
                            // the list; everything before them is already in descending order.
                            if (reports.top_ids[at] < 0) { break; }
                            report.top.push_back(
                                TokenLogprob{static_cast<TokenId>(reports.top_ids[at]),
                                             reports.top_logprobs[at]});
                        }
                        request->token_logprobs.push_back(std::move(report));
                    }
                }
            }
        } catch (...) {
            const std::exception_ptr error = std::current_exception();
            rollback_generated();
            const auto discarded = instance_.program->abort_pending(std::move(pending));
            if (discarded.status == ConsumeStatus::Consumed) {
                resources_.apply_discard(std::span<const LaneId>(lanes.data(), row_count),
                                         discarded);
            } else if (!instance_.program->has_context_transaction()) {
                throw std::logic_error("Program could not abort a failed pending batch");
            }
            std::rethrow_exception(error);
        }

        std::optional<typename ModelContract::CommitResult> committed_storage;
        try {
            phase.pause_range();
            ProgramCallScope program_call(*this);
            auto committed = instance_.program->commit(
                std::move(pending), std::span<const CommitDecision>(decisions.data(), row_count),
                CommitObservation::ReleasedRowsOnly, &program_call.failed_timing());
            program_call.finish(committed.timing);
            committed_storage.emplace(std::move(committed));
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            if (!instance_.program->has_context_transaction()) {
                resources_.release_failed_commit(std::span<const LaneId>(lanes.data(), row_count));
            }
            throw;
        }
        generated_staged = false;
        auto& committed  = *committed_storage;
        if (committed.row_count != row_count) {
            throw std::logic_error("Runtime commit result is not row aligned");
        }
        for (std::size_t row = 0; row < row_count; ++row) {
            const CommitDisposition expected = cancelled[row] ? CommitDisposition::CancelledReleased
                                               : decisions[row].terminal
                                                   ? CommitDisposition::Finishable
                                                   : CommitDisposition::Active;
            if (committed.rows[row].disposition != expected) {
                throw std::logic_error("Runtime commit row disposition is invalid");
            }
            if (committed.captures[row].has_value() &&
                (decode_round || expected != CommitDisposition::Active)) {
                throw std::logic_error("Runtime exposed a capture outside a committed Begin row");
            }
        }
        resources_.apply_commit(std::span<const LaneId>(lanes.data(), row_count), committed);
        const bool terminal_in_batch = std::any_of(
            decisions.begin(), decisions.begin() + static_cast<std::ptrdiff_t>(row_count),
            [](const CommitDecision& decision) { return decision.terminal; });

        for (std::size_t row = 0; row < row_count; ++row) {
            const auto& request  = slots_[lane_indices[row]];
            auto& observed       = request->speculative_stats;
            const auto& counters = committed.rows[row].speculative;
            cumulative_stats_.speculative_rounds += counters.rounds - observed.rounds;
            cumulative_stats_.speculative_draft_tokens +=
                counters.drafted_tokens - observed.drafted_tokens;
            cumulative_stats_.speculative_accepted_tokens +=
                counters.accepted_tokens - observed.accepted_tokens;
            cumulative_stats_.speculative_fallback_steps +=
                counters.fallback_steps - observed.fallback_steps;
            // --log-speculation-detail: one entry per committed decode step, from the same deltas
            // aggregated below. See the generic engine for the round/fallback distinction.
            if (request->observation.accepted_length_steps != 0 && counters.enabled &&
                decode_round &&
                observed.accepted_lengths.size() < request->observation.accepted_length_steps) {
                observed.accepted_lengths.push_back(
                    counters.rounds != observed.rounds
                        ? static_cast<std::uint8_t>(counters.accepted_tokens -
                                                    observed.accepted_tokens)
                        : kSpeculativeFallbackStep);
            }
            const std::size_t positions = counters.attempted_per_position.size();
            if (cumulative_stats_.speculative_attempted_per_position.size() < positions) {
                cumulative_stats_.speculative_attempted_per_position.resize(positions, 0);
                cumulative_stats_.speculative_accepted_per_position.resize(positions, 0);
            }
            // The Engine-side request record starts without per-position storage; the
            // program-side record owns it. Size the observed baseline before subtracting.
            if (observed.attempted_per_position.size() < positions) {
                observed.attempted_per_position.resize(positions, 0);
                observed.accepted_per_position.resize(positions, 0);
            }
            for (std::size_t i = 0; i < positions; ++i) {
                cumulative_stats_.speculative_attempted_per_position[i] +=
                    counters.attempted_per_position[i] - observed.attempted_per_position[i];
                cumulative_stats_.speculative_accepted_per_position[i] +=
                    counters.accepted_per_position[i] - observed.accepted_per_position[i];
                observed.attempted_per_position[i] = counters.attempted_per_position[i];
                observed.accepted_per_position[i]  = counters.accepted_per_position[i];
            }
            observed.rounds                 = counters.rounds;
            observed.drafted_tokens         = counters.drafted_tokens;
            observed.accepted_tokens        = counters.accepted_tokens;
            observed.fallback_steps         = counters.fallback_steps;
            observed.committed_draft_tokens = counters.committed_draft_tokens;
            if (cancelled[row]) {
                request->generation_timings = committed.rows[row].timings;
                request->speculative_stats  = std::move(committed.rows[row].speculative);
            }
        }

        if (decode_round) {
            ++cumulative_stats_.decode_rounds;
            cumulative_stats_.decode_row_rounds += row_count;
            for (std::size_t row = 0; row < row_count; ++row) {
                if (!cancelled[row]) {
                    cumulative_stats_.committed_decode_tokens += decisions[row].accepted_tokens;
                }
            }
        }

        try {
            for (std::size_t row = 0; row < row_count; ++row) {
                const std::uint32_t lane     = lane_indices[row];
                const auto& request          = slots_[lane];
                const std::uint32_t accepted = decisions[row].accepted_tokens;
                if (!cancelled[row]) {
                    request->budget->commit(accepted);
                    if (decode_round) { Scheduling::consume_service_work(*request, accepted); }
                }
                auto published = request->output.commit_preview();
                auto timing    = record_committed_output(request, accepted);
                append_output(request, std::move(published), std::move(timing));
                if (decisions[row].terminal) {
                    if (cancelled[row]) {
                        terminal_requests[terminal_count] = request;
                        terminal_lanes[terminal_count]    = lane;
                        terminal_reasons[terminal_count]  = finish_reasons[row];
                        ++terminal_count;
                    } else {
                        request->model_state     = EngineRequestState::ModelFinished;
                        request->terminal_reason = finish_reasons[row];
                    }
                } else if (committed.captures[row]) {
                    if (!request->is_prefilling()) {
                        throw std::logic_error("prompt-frontier capture lost its prefill owner");
                    }
                    const EngineRequestState post_capture_state =
                        continuations[row] == ContinuationAction::ApplyTargetControl
                            ? EngineRequestState::ControlReady
                            : EngineRequestState::DecodeReady;
                    if (terminal_in_batch) {
                        instance_.program->skip_capture(std::move(*committed.captures[row]));
                        request->model_state = post_capture_state;
                    } else {
                        reserve_active_capture(request, std::move(*committed.captures[row]),
                                               post_capture_state);
                    }
                    committed.captures[row].reset();
                    if (!request->capture_pending) {
                        request->model_state =
                            continuations[row] == ContinuationAction::ApplyTargetControl
                                ? EngineRequestState::ControlReady
                                : EngineRequestState::DecodeReady;
                    }
                } else {
                    request->model_state =
                        continuations[row] == ContinuationAction::ApplyTargetControl
                            ? EngineRequestState::ControlReady
                            : EngineRequestState::DecodeReady;
                }
            }
        } catch (...) {
            phase.finish();
            for (std::size_t index = 0; index < terminal_count; ++index) {
                complete_success(terminal_requests[index], terminal_reasons[index]);
                remove_completed_slot(terminal_lanes[index]);
            }
            throw;
        }
        phase.finish();
        for (std::size_t index = 0; index < terminal_count; ++index) {
            complete_success(terminal_requests[index], terminal_reasons[index]);
            remove_completed_slot(terminal_lanes[index]);
        }
    }

    [[nodiscard]] std::shared_ptr<Request> active_capture_owner() const {
        std::shared_ptr<Request> request;
        for (std::uint32_t candidate = 0; candidate < max_concurrency_; ++candidate) {
            if (slots_[candidate] == nullptr || !slots_[candidate]->capture_pending) { continue; }
            if (request != nullptr) {
                throw std::logic_error("multiple requests own one active-capture transaction");
            }
            request = slots_[candidate];
            if (!request->lane || request->lane->value != candidate || !request->sequence) {
                throw std::logic_error("capture-pending request has no active sequence binding");
            }
        }
        return request;
    }

    void reserve_active_capture(const std::shared_ptr<Request>& request, CaptureOffer&& offer,
                                EngineRequestState post_capture_state) {
        if (!request->lane || !request->sequence || request->capture_pending ||
            post_capture_state == EngineRequestState::Materializing ||
            post_capture_state == EngineRequestState::Waiting ||
            post_capture_state == EngineRequestState::ModelFinished) {
            throw std::logic_error("committed capture offer has invalid Engine ownership");
        }
        std::uint64_t blocked = 0;
        {
            std::lock_guard lock(queue_mutex_);
            blocked = pending_.size();
        }
        for (const auto& active : slots_) {
            if (active != nullptr && active != request && !active->terminal_reason) { ++blocked; }
        }
        const std::uint32_t blocked_runnable_requests =
            blocked > std::numeric_limits<std::uint32_t>::max()
                ? std::numeric_limits<std::uint32_t>::max()
                : static_cast<std::uint32_t>(blocked);
        const auto reserved = resources_.reserve_active_capture(
            *instance_.program, *request->lane, std::move(offer), blocked_runnable_requests,
            CancellationFlagView{&request->cancelled});
        if (reserved == ResourceManagement::ActiveCaptureReserveResult::Skipped) { return; }
        request->capture_pending    = true;
        request->post_capture_state = post_capture_state;
        (void)progress_context_transaction(false);
    }

    void
    resolve_prefill_progress(const std::shared_ptr<Request>& request,
                             typename ModelContract::PrefillProgress&& progress,
                             const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        ++cumulative_stats_.host_work.prefill_units;
        ++request->host_timing.prefill_units;
        cumulative_stats_.computed_prefill_tokens += progress.processed_prompt_tokens;
        Scheduling::consume_service_work(*request, 1);
        if (!request->admitted_begin) {
            throw std::logic_error("prefill progress has no committed admission summary");
        }
        const BeginSummary& begin = *request->admitted_begin;
        if (begin.reused_prompt_tokens > begin.prompt_tokens) {
            throw std::logic_error("admitted prefix exceeds its prompt");
        }
        const std::uint32_t suffix_tokens = begin.prompt_tokens - begin.reused_prompt_tokens;
        if (request->computed_prompt_tokens > suffix_tokens ||
            progress.processed_prompt_tokens > suffix_tokens - request->computed_prompt_tokens) {
            throw std::logic_error("prefill unit exceeded the admitted prompt suffix");
        }
        request->computed_prompt_tokens += progress.processed_prompt_tokens;
        if (progress.complete && request->computed_prompt_tokens != suffix_tokens) {
            throw std::logic_error("completed prefill did not reach the admitted prompt frontier");
        }
        if (progress.processed_prompt_tokens != 0) { publish_prompt_progress(request); }
        if (progress.capture) {
            if (progress.complete || progress.pending) {
                throw std::logic_error("prefill capture offer overlaps prompt completion");
            }
            reserve_active_capture(request, std::move(*progress.capture),
                                   EngineRequestState::Prefill);
            progress.capture.reset();
            return;
        }
        if (!progress.complete) { return; }
        if (!request->lane || !progress.pending) {
            throw std::logic_error("completed prefill has no lane or pending token");
        }
        if (!request->admitted_begin || progress.summary != *request->admitted_begin) {
            throw std::logic_error("runtime Begin summary differs from committed admission");
        }
        const std::uint32_t lane = request->lane->value;
        if (scheduler_.prefill_lane() == lane) {
            scheduler_.clear_prefill_lane(lane);
            request_admission_check();
        }
        request->begin = progress.summary;
        const std::array<std::uint32_t, 1> lanes{lane};
        phase.finish();
        commit_pending(std::move(*progress.pending), lanes, false, cancelled_at_unit_start);
        progress.pending.reset();
    }

    void run_prefill_step(const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange prefill_range(nvtx::Name::Prefill, nvtx::Category::Prefill);
        EnginePhaseScope setup(*this, EngineHostPhase::CommitOutput);
        const auto prefill_lane = scheduler_.prefill_lane();
        if (!prefill_lane) { throw std::logic_error("no request owns staged prefill"); }
        const std::uint32_t lane = *prefill_lane;
        const auto request       = slots_[lane];
        if (request == nullptr || !request->is_prefilling() || request->capture_pending) {
            throw std::logic_error("staged prefill lane has invalid request state");
        }
        if (!request->sequence) {
            throw std::logic_error("prefill request has no sequence handle");
        }
        // The final prefill chunk samples the first token: its mask must be resident before the
        // chunk executes. Grammar state has not advanced since submit, so this is the submit mask.
        stage_grammar_mask(request, *request->sequence);
        setup.finish();
        ProgramCallScope program_call(*this);
        auto progress =
            instance_.program->advance_prefill(*request->sequence, &program_call.failed_timing());
        program_call.finish(progress.timing);
        resolve_prefill_progress(request, std::move(progress), cancelled_at_unit_start);
        publish_runtime_stats();
    }

    [[nodiscard]] FifoSnapshot pending_snapshot() const {
        std::lock_guard lock(queue_mutex_);
        return Scheduling::fifo_snapshot(pending_);
    }

    [[nodiscard]] bool has_pending_requests() const {
        std::lock_guard lock(queue_mutex_);
        return !pending_.empty();
    }

    [[nodiscard]] bool erase_pending(const std::shared_ptr<Request>& request) {
        std::lock_guard lock(queue_mutex_);
        const auto it = std::find(pending_.begin(), pending_.end(), request);
        if (it == pending_.end()) { return false; }
        pending_.erase(it);
        return true;
    }

    void on_waiting_removed(const std::shared_ptr<Request>& request) noexcept {
        scheduler_.on_waiting_removed(request->id);
    }

    void ensure_base_plan(const std::shared_ptr<Request>& request) {
        if (!request->base_plan) {
            request->base_plan.emplace(
                instance_.program->plan_request(request->prompt, request->options.execution));
        }
        const RequestPlanSummary& summary = request->base_plan->summary();
        if (summary.service_work_quanta == 0) {
            throw std::logic_error("target request plan has invalid admission accounting");
        }
    }

    [[nodiscard]] ResourceInspection inspect_admission(const std::shared_ptr<Request>& request,
                                                       PlanningAllowance allowance) {
        allowance.cancellation = &request->cancelled;
        allowance.control_deadline_ns =
            static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(
                                           request->deadline.time_since_epoch())
                                           .count());
        return resources_.inspect(*instance_.program, request->prompt, *request->base_plan,
                                  request->publication_order, allowance);
    }

    [[nodiscard]] AdmissionProgress remove_pending_error(const std::shared_ptr<Request>& request,
                                                         std::exception_ptr error) {
        if (!erase_pending(request)) { return AdmissionProgress::None; }
        on_waiting_removed(request);
        complete_error(request, std::move(error));
        publish_runtime_stats();
        return AdmissionProgress::ControlProgress;
    }

    [[nodiscard]] AdmissionProgress progress_context_transaction(bool yield_requested) {
        const std::optional<ContextTransactionKind> kind = resources_.context_transaction_kind();
        if (kind.has_value() != instance_.program->has_context_transaction()) {
            throw std::logic_error("Engine and Program disagree on context-transaction ownership");
        }
        if (!kind) { return AdmissionProgress::None; }
        DetailScope detail(*this, &RuntimeHostWorkStats::context_progress_ns,
                           &RuntimeHostWorkStats::context_progress_invocations,
                           nvtx::Name::ContextProgress);
        ++cumulative_stats_.host_work.control_units;

        const std::shared_ptr<Request> capture = active_capture_owner();
        std::atomic<bool> yield{yield_requested};
        CancellationFlagView cancellation{&yield};
        switch (*kind) {
        case ContextTransactionKind::Materialization: {
            if (!materializing_ || capture) {
                throw std::logic_error("materialization has conflicting Engine ownership");
            }
            const MaterializingRequest& control = *materializing_;
            const std::uint32_t lane            = control.destination.value;
            const auto& request                 = control.request;
            if (request == nullptr || !request->is_materializing() || request->lane ||
                request->sequence || request->budget || lane >= max_concurrency_ ||
                slots_[lane] != nullptr) {
                throw std::logic_error("materializing request has invalid Engine ownership");
            }
            cancellation = CancellationFlagView{&request->cancelled};
            break;
        }
        case ContextTransactionKind::ActiveCapture:
            if (materializing_ || !capture) {
                throw std::logic_error("active capture has conflicting Engine ownership");
            }
            cancellation = CancellationFlagView{&capture->cancelled};
            break;
        }

        auto outcome = resources_.progress_context_transaction(*instance_.program, cancellation);
        return std::visit(
            [&](auto&& terminal) -> AdmissionProgress {
                using Outcome = std::decay_t<decltype(terminal)>;
                if constexpr (std::is_same_v<Outcome, ContextTransactionInProgress>) {
                    return AdmissionProgress::ControlProgress;
                } else if constexpr (std::is_same_v<
                                         Outcome,
                                         typename ResourceManagement::MaterializationOutcome>) {
                    if (*kind != ContextTransactionKind::Materialization || !materializing_) {
                        throw std::logic_error(
                            "materialization outcome has no Engine control record");
                    }
                    MaterializingRequest& control = *materializing_;
                    const std::uint32_t lane      = control.destination.value;
                    const auto request            = control.request;
                    if (terminal.status == ContextTransactionStatus::Aborted) {
                        if (terminal.activation) {
                            throw std::logic_error(
                                "aborted materialization retained an activation");
                        }
                        materializing_.reset();
                        complete_detached_cancelled(request);
                        request_admission_check();
                        publish_runtime_stats();
                        return AdmissionProgress::ControlProgress;
                    }
                    if (terminal.status != ContextTransactionStatus::Published ||
                        !terminal.activation) {
                        throw std::logic_error("published materialization has no adoption token");
                    }
                    auto activation = std::move(*terminal.activation);
                    terminal.activation.reset();
                    const SequenceHandle sequence = activation.sequence();
                    resources_.adopt(*instance_.program, std::move(activation));
                    request->sequence.emplace(sequence);
                    request->budget.emplace(std::move(control.budget));
                    request->lane.emplace(control.destination);
                    request->remaining_service_work      = control.summary.service_work_quanta;
                    request->backfill_epoch              = control.protection_epoch;
                    request->backfill_class              = control.backfill_class;
                    request->materialization_diagnostics = terminal.diagnostics;
                    request->model_state                 = EngineRequestState::Prefill;
                    request->host_timing.queue_wait_ns =
                        elapsed_ns(request->submitted, Clock::now());
                    request->queue_wait_recorded = true;
                    slots_[lane]                 = request;
                    record_prefix_selection(control.summary);
                    materializing_.reset();
                    scheduler_.set_prefill_lane(lane);
                    request_admission_check();
                    publish_runtime_stats();
                    return AdmissionProgress::ControlProgress;
                } else if constexpr (std::is_same_v<
                                         Outcome,
                                         typename ResourceManagement::ActiveCaptureOutcome>) {
                    if (*kind != ContextTransactionKind::ActiveCapture || !capture) {
                        throw std::logic_error("active-capture outcome has no Engine owner");
                    }
                    if (terminal.status == ContextTransactionStatus::Published) {
                        ++cumulative_stats_.active_captures_completed;
                    } else if (terminal.status == ContextTransactionStatus::Aborted) {
                        ++cumulative_stats_.active_captures_aborted;
                    } else {
                        throw std::logic_error("active capture returned an invalid terminal state");
                    }
                    capture->capture_pending = false;
                    capture->model_state     = capture->post_capture_state;
                    request_admission_check();
                    publish_runtime_stats();
                    return AdmissionProgress::ControlProgress;
                }
                throw std::logic_error("unknown resource transaction outcome");
            },
            std::move(outcome));
    }

    [[nodiscard]] AdmissionProgress
    admit_planned_request(const std::shared_ptr<Request>& request,
                          typename ResourceManagement::Choice&& choice, AdmissionGrant grant) {
        if (Clock::now() >= request->deadline) {
            const AdmissionProgress progress = remove_pending_error(
                request, std::make_exception_ptr(RequestError(
                             RequestErrorKind::QueueTimeout,
                             "inference request expired while waiting for admission")));
            if (progress == AdmissionProgress::ControlProgress) { request_admission_check(); }
            return progress;
        }
        if (request->cancelled.load(std::memory_order_acquire)) {
            if (!erase_pending(request)) { return AdmissionProgress::None; }
            on_waiting_removed(request);
            complete_detached_cancelled(request);
            request_admission_check();
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }

        const LaneId destination         = choice.destination();
        const std::uint32_t lane         = destination.value;
        const RequestPlanSummary summary = choice.summary();
        if (grant.request_id() != request->id ||
            grant.service_work_quanta() != summary.service_work_quanta ||
            !scheduler_.validate_grant(grant)) {
            throw std::logic_error("admission choice lost its Scheduler grant");
        }
        GenerationBudget prepared_budget(summary.effective_output_tokens,
                                         summary.effective_limit_reason);
        try {
            request->generated.reserve(summary.effective_output_tokens);
            if (reports_token_logprobs_) {
                // One report per generated token, so the admission reservation covers both and the
                // commit path never grows the entry vector mid-round. Each entry's own ranking list
                // is small and fills once, at the round that produced it.
                request->token_logprobs.reserve(summary.effective_output_tokens);
            }
        } catch (...) {
            const AdmissionProgress progress =
                remove_pending_error(request, std::current_exception());
            if (progress == AdmissionProgress::ControlProgress) { request_admission_check(); }
            return progress;
        }
        MaterializingRequest control{
            .request          = request,
            .destination      = destination,
            .budget           = std::move(prepared_budget),
            .summary          = summary,
            .backfill_class   = grant.backfill_class(),
            .protection_epoch = grant.protection_epoch(),
            .started          = Clock::now(),
        };

        typename ResourceManagement::MaterializationReserveResult reserved;
        try {
            reserved = resources_.reserve_materialization(
                *instance_.program, std::move(choice), std::move(request->prompt),
                CancellationFlagView{&request->cancelled});
        } catch (const std::bad_alloc& oom) {
            std::fprintf(stderr, "[engine] OOM during materialization reserve: %s\n", oom.what());
            oom_backoff_ = kOomBackoffIterations;
            ++oom_recovery_count_;
            if (!erase_pending(request)) {
                // The prompt was already moved into reserve_materialization before the
                // throw, so the request is unrecoverable.  This is a logic error — the
                // request must have been in pending_ — but we cannot serve it with a
                // moved-from prompt.  Fail hard rather than silently producing garbage.
                throw std::logic_error("OOM admission lost its waiting request");
            }
            on_waiting_removed(request);
            force_complete_error(request, oom_fallback_error_);
            try {
                publish_runtime_stats();
            } catch (...) {}
            request_admission_check();
            return AdmissionProgress::ControlProgress;
        }
        if (reserved == ResourceManagement::MaterializationReserveResult::Stale) {
            request_admission_check();
            return AdmissionProgress::ControlProgress;
        }
        if (reserved == ResourceManagement::MaterializationReserveResult::Aborted) {
            if (!erase_pending(request)) {
                throw std::logic_error("aborted materialization lost its waiting request");
            }
            on_waiting_removed(request);
            complete_detached_cancelled(request);
            request_admission_check();
            publish_runtime_stats();
            return AdmissionProgress::ControlProgress;
        }
        if (!erase_pending(request)) {
            throw std::logic_error("admitted request disappeared from the FIFO queue");
        }
        release_planning_state(request);
        if (materializing_ || slots_[lane] != nullptr) {
            throw std::logic_error("reserved materialization destination is not empty");
        }
        request->model_state = EngineRequestState::Materializing;
        materializing_.emplace(std::move(control));
        scheduler_.commit_admission(std::move(grant));
        publish_generation_start(
            request, BeginSummary{.prompt_tokens        = summary.prompt_tokens,
                                  .reused_prompt_tokens = summary.reusable_prompt_tokens,
                                  .prefix_reuse_path    = summary.prefix_reuse_path});

        publish_runtime_stats();
        return progress_context_transaction(false);
    }

    [[nodiscard]] bool short_prefill(const RequestPlanSummary& plan) const {
        if (plan.reusable_prompt_tokens > plan.prompt_tokens) {
            throw std::logic_error("admission plan reuses more tokens than its prompt");
        }
        return plan.prompt_tokens - plan.reusable_prompt_tokens <= prefill_chunk_;
    }

    [[nodiscard]] bool prefill_owner_capture_pending() const noexcept {
        const auto lane = scheduler_.prefill_lane();
        return lane && slots_[*lane] != nullptr && slots_[*lane]->capture_pending;
    }

    // A ready FIFO head whose prefill needs more than one chunk waits while another request runs:
    // its prefill would take most of the GPU for its whole duration. It is admitted once nothing
    // else runs (a completion re-arms admission) or once it has waited long_prefill_wait_ since
    // submission (the worker re-arms admission at that time). Short requests behind it may
    // backfill (try_backfill); longer ones keep FIFO order.
    [[nodiscard]] bool defer_long_prefill(const std::shared_ptr<Request>& head,
                                          std::uint32_t other_runnable,
                                          const RequestPlanSummary& plan) {
        if (long_prefill_wait_.count() == 0 || other_runnable == 0) { return false; }
        if (short_prefill(plan)) { return false; }
        const Clock::time_point release = head->submitted + long_prefill_wait_;
        if (Clock::now() >= release) { return false; }
        long_prefill_release_ = release;
        return true;
    }

    // Persistent backfill around a FIFO head that cannot be admitted now: blocked on resources, or
    // (short_only) deferred as a long prefill, where only requests whose prefill fits one chunk
    // may pass it. The Program proof keeps the head admissible once its donors finish.
    [[nodiscard]] std::optional<AdmissionProgress>
    try_backfill(const FifoSnapshot& queued, const std::shared_ptr<Request>& head,
                 PlanningAllowance allowance, bool short_only, bool& control_progress) {
        const ActiveAdmissionSet active = scheduler_.active_admission_set(slots_, max_concurrency_);
        if (active.size == 0 ||
            !scheduler_.protect_blocked_head(head->id, active.span(),
                                             instance_.program->resource_revision())) {
            return std::nullopt;
        }
        const std::optional<std::uint64_t> protection_epoch = scheduler_.protection_epoch();
        if (!protection_epoch) {
            throw std::logic_error("blocked FIFO head has no protection epoch");
        }

        std::array<SequenceHandle, kMaximumConcurrency> persistent_borrowers{};
        std::size_t persistent_borrower_count = 0;
        for (const auto& active_request : slots_) {
            if (active_request == nullptr ||
                active_request->backfill_class != BackfillClass::Persistent ||
                active_request->backfill_epoch != *protection_epoch) {
                continue;
            }
            if (!active_request->sequence) {
                throw std::logic_error("persistent borrower has no sequence reservation");
            }
            persistent_borrowers[persistent_borrower_count++] = *active_request->sequence;
        }

        for (const std::shared_ptr<Request>& candidate : queued.backfill_candidates()) {
            if (candidate->cancelled.load(std::memory_order_acquire)) {
                if (erase_pending(candidate)) {
                    on_waiting_removed(candidate);
                    complete_detached_cancelled(candidate);
                    publish_runtime_stats();
                    control_progress = true;
                }
                continue;
            }
            if (Clock::now() >= candidate->deadline) {
                (void)remove_pending_error(
                    candidate, std::make_exception_ptr(RequestError(
                                   RequestErrorKind::QueueTimeout,
                                   "inference request expired while waiting for admission")));
                control_progress = true;
                continue;
            }
            try {
                ensure_base_plan(candidate);
            } catch (...) {
                (void)remove_pending_error(candidate, std::current_exception());
                control_progress = true;
                continue;
            }
            auto candidate_inspection = inspect_admission(candidate, allowance);
            if (candidate_inspection.readiness == Readiness::PermanentlyInfeasible) {
                (void)remove_pending_error(
                    candidate, std::make_exception_ptr(RequestError(
                                   RequestErrorKind::ContextLengthExceeded,
                                   "request reservation exceeds Engine shared KV capacity")));
                control_progress = true;
                continue;
            }
            if ((candidate_inspection.readiness != Readiness::Ready &&
                 candidate_inspection.readiness != Readiness::NeedsTransfer) ||
                !candidate_inspection.choice ||
                (short_only && !short_prefill(candidate_inspection.choice->summary()))) {
                continue;
            }
            const auto proof = resources_.prove_persistent_backfill(
                *instance_.program, *head->base_plan, *candidate_inspection.choice,
                std::span<const SequenceHandle>(persistent_borrowers.data(),
                                                persistent_borrower_count));
            if (!proof) { continue; }
            const RequestPlanSummary& candidate_plan = candidate_inspection.choice->summary();
            auto grant =
                scheduler_.qualify_backfill(candidate->id, candidate_plan.service_work_quanta,
                                            active.span(), proof->resource_revision());
            if (grant) {
                if (short_only) { ++cumulative_stats_.admission_short_backfills; }
                return admit_planned_request(candidate, std::move(*candidate_inspection.choice),
                                             std::move(*grant));
            }
        }
        return std::nullopt;
    }

    // Admission runs with no staged prefill, or while one is staged and may yield
    // (Scheduler::prefill_yield_open). In the second case only a ready FIFO head whose prefill
    // fits one chunk is admitted: the staged prefill parks, the short request prefills, and the
    // parked one resumes. Behind a deferred long head, ready short requests backfill.
    AdmissionProgress try_admit_one() {
        const bool yield_admission = scheduler_.prefill_lane().has_value();
        const auto other_runnable  = static_cast<std::uint32_t>(
            std::count_if(slots_.begin(), slots_.end(), [](const auto& request) {
                return request && !request->capture_pending &&
                       (request->is_decode_ready() || request->is_prefilling());
            }));
        const PlanningAllowance allowance = PlanningAllowance::boundary(other_runnable);
        DetailScope detail(*this, &RuntimeHostWorkStats::admission_policy_ns,
                           &RuntimeHostWorkStats::admission_policy_invocations,
                           nvtx::Name::AdmissionPolicy);
        bool control_progress = false;
        for (;;) {
            const FifoSnapshot queued = pending_snapshot();
            if (queued.empty()) {
                scheduler_.observe_fifo_head(std::nullopt);
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }
            const std::shared_ptr<Request>& head = queued.head();
            scheduler_.observe_fifo_head(head->id);
            if (head->cancelled.load(std::memory_order_acquire)) {
                if (erase_pending(head)) {
                    on_waiting_removed(head);
                    complete_detached_cancelled(head);
                    publish_runtime_stats();
                    control_progress = true;
                }
                continue;
            }
            if (Clock::now() >= head->deadline) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::QueueTimeout,
                              "inference request expired while waiting for admission")));
                control_progress = true;
                continue;
            }

            try {
                ensure_base_plan(head);
            } catch (...) {
                (void)remove_pending_error(head, std::current_exception());
                control_progress = true;
                continue;
            }
            auto head_inspection = inspect_admission(head, allowance);
            if (head_inspection.readiness == Readiness::PermanentlyInfeasible) {
                (void)remove_pending_error(
                    head, std::make_exception_ptr(RequestError(
                              RequestErrorKind::ContextLengthExceeded,
                              "request reservation exceeds Engine shared KV capacity")));
                control_progress = true;
                continue;
            }
            if (head_inspection.readiness == Readiness::Ready ||
                head_inspection.readiness == Readiness::NeedsTransfer) {
                if (!head_inspection.choice) {
                    throw std::logic_error("ready resource inspection has no admission choice");
                }
                if (yield_admission) {
                    if (!short_prefill(head_inspection.choice->summary())) {
                        return control_progress ? AdmissionProgress::ControlProgress
                                                : AdmissionProgress::None;
                    }
                    scheduler_.park_prefill_lane();
                    ++cumulative_stats_.admission_prefill_yields;
                } else if (defer_long_prefill(head, other_runnable,
                                              head_inspection.choice->summary())) {
                    ++cumulative_stats_.admission_deferred_long_prefill;
                    if (auto backfilled =
                            try_backfill(queued, head, allowance, true, control_progress)) {
                        return *backfilled;
                    }
                    return control_progress ? AdmissionProgress::ControlProgress
                                            : AdmissionProgress::None;
                }
                AdmissionGrant grant = scheduler_.grant_head(
                    head->id, head_inspection.choice->summary().service_work_quanta);
                return admit_planned_request(head, std::move(*head_inspection.choice),
                                             std::move(grant));
            }
            if (yield_admission) {
                return control_progress ? AdmissionProgress::ControlProgress
                                        : AdmissionProgress::None;
            }

            record_admission_block(head_inspection.block_reason);
            if (head_inspection.block_reason ==
                ResourceManagement::BlockReason::UnsettledStateFork) {
                admission_waits_on_state_fork_ = true;
            }

            if (scheduler_.active_admission_set(slots_, max_concurrency_).size == 0) {
                throw std::logic_error("isolated-feasible request is blocked in an idle Engine");
            }
            if (auto backfilled = try_backfill(queued, head, allowance, false, control_progress)) {
                return *backfilled;
            }
            return control_progress ? AdmissionProgress::ControlProgress : AdmissionProgress::None;
        }
    }

    // Constrained rows stage a fresh grammar mask (position zero) before each sampling round:
    // decode rounds here, and the sampled prefill that produces the first token. No-op for
    // unconstrained rows, so unconstrained decoding is untouched.
    void stage_grammar_mask(const std::shared_ptr<Request>& request,
                            const SequenceHandle& sequence) {
        if (!request->output.constrained()) { return; }
        // The grammar emits one bit per tokenizer id (248077); the program row is one bit per
        // sampling token_domain (248320). Pad with zero words — ids beyond the tokenizer domain
        // are invalid and must stay masked out.
        const std::size_t words = request->output.grammar_mask_words();
        std::vector<std::uint32_t> mask(words);
        (void)request->output.grammar_masks({}, mask);
        const std::size_t stride = instance_.program->grammar_mask_stride();
        if (words > stride) {
            throw std::invalid_argument("grammar mask exceeds the vocabulary row stride");
        }
        if (words < stride) { mask.resize(stride, 0); }
        instance_.program->stage_grammar_mask(sequence, mask);
    }

    void stage_round_grammar_masks(const RoundMembership& membership) {
        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto& request = slots_[membership.lanes[row]];
            if (request == nullptr || !request->sequence) { continue; }
            stage_grammar_mask(request, membership.sequences[row]);
        }
    }

    // The Program's masked-accept refine asks back for the per-column masks of the drafts its
    // round just proposed. The grammar session owns the mask; the Program owns the staging and
    // the accept. `words` is the Program's full lane slab, so the live columns are padded to the
    // program stride and every unstaged column is cleared.
    static std::uint32_t fill_round_masks(void* context, std::uint32_t lane,
                                          std::span<const std::int32_t> drafts,
                                          std::span<std::uint32_t> words) {
        auto& self = *static_cast<EngineCore*>(context);
        if (lane >= kMaximumConcurrency || self.slots_[lane] == nullptr) {
            throw std::logic_error("round mask source has no active request");
        }
        const auto& request = self.slots_[lane];
        if (!request->output.constrained()) {
            throw std::logic_error("round mask source row is unconstrained");
        }
        const std::size_t grammar_words = request->output.grammar_mask_words();
        const std::size_t stride        = self.instance_.program->grammar_mask_stride();
        const std::size_t columns       = self.instance_.program->grammar_mask_columns();
        if (drafts.size() + 1 > columns || words.size() != stride * columns) {
            throw std::logic_error("round mask source has an invalid mask shape");
        }
        const std::size_t needed = (drafts.size() + 1) * grammar_words;
        self.round_mask_scratch_.resize(needed);
        const std::uint32_t dead = request->output.grammar_masks(drafts, self.round_mask_scratch_);
        for (std::size_t column = 0; column <= drafts.size(); ++column) {
            auto* target = words.data() + column * stride;
            std::memcpy(target, self.round_mask_scratch_.data() + column * grammar_words,
                        grammar_words * sizeof(std::uint32_t));
            std::memset(target + grammar_words, 0,
                        (stride - grammar_words) * sizeof(std::uint32_t));
        }
        std::fill(words.begin() + static_cast<std::ptrdiff_t>((drafts.size() + 1) * stride),
                  words.end(), 0);
        return dead;
    }

    void refine_masked_decode(const RoundMembership& membership) {
        if constexpr (requires(Program& program, std::span<const SequenceHandle> sequences,
                               const GrammarMaskSource& source) {
                          program.refine_masked_dflash_round(sequences, source);
                      }) {
            GrammarMaskSource source{this, &EngineCore::fill_round_masks};
            instance_.program->refine_masked_dflash_round(membership.sequence_span(), source);
        }
    }

    void run_decode_round(const RoundMembership& membership,
                          const std::array<bool, kMaximumConcurrency>& cancelled_at_unit_start) {
        nvtx::ScopedRange decode_range(nvtx::Name::Decode, nvtx::Category::Decode,
                                       static_cast<std::uint64_t>(membership.size));
        // Constrained rows consume a fresh grammar mask (position zero) each round, conditioned on
        // the grammar state advanced at the previous commit. The mask is uploaded before the round
        // enters the captured graph; unconstrained rows never touch the buffer.
        stage_round_grammar_masks(membership);
        ProgramCallScope program_call(*this);
        auto pending = instance_.program->decode(
            membership.sequence_span(), membership.budget_span(), &program_call.failed_timing());
        // A constrained speculative round proposes inside the round, so its verify-column masks
        // are only computable from the drafts it just produced. The Program re-runs the accept
        // for those rows with the masks staged here; unconstrained rows keep their round result.
        refine_masked_decode(membership);
        program_call.finish(pending.execution_timing());
        commit_pending(std::move(pending), membership.lane_span(), true, cancelled_at_unit_start);
        publish_runtime_stats();
    }

    void run_control_batch(const ControlMembership& membership) {
        nvtx::ScopedRange control_range(nvtx::Name::ControlBatch, nvtx::Category::Control,
                                        static_cast<std::uint64_t>(membership.size));
        EnginePhaseScope phase(*this, EngineHostPhase::CommitOutput);
        if (membership.empty() || membership.row_stride == 0 ||
            membership.tokens.size() !=
                static_cast<std::size_t>(membership.row_stride) * membership.size) {
            throw std::logic_error("thinking control membership is invalid");
        }

        std::array<std::size_t, kMaximumConcurrency> generated_sizes{};
        std::array<std::size_t, kMaximumConcurrency> logprob_sizes{};
        std::array<std::optional<std::uint32_t>, kMaximumConcurrency> prefix_execution_splits{};
        bool generated_staged         = false;
        const auto rollback_generated = [&]() noexcept {
            if (!generated_staged) { return; }
            for (std::size_t row = 0; row < membership.size; ++row) {
                const auto& request = slots_[membership.lanes[row]];
                if (request != nullptr && request->generated.size() >= generated_sizes[row]) {
                    request->generated.resize(generated_sizes[row]);
                    // The forced control spans append reports too, so a failed append has to drop
                    // them; leaving them behind shifts every later report by one position.
                    request->token_logprobs.resize(logprob_sizes[row]);
                }
            }
            generated_staged = false;
        };

        for (std::size_t row = 0; row < membership.size; ++row) {
            const auto& request = slots_[membership.lanes[row]];
            if (request == nullptr) {
                throw std::logic_error("thinking control membership lost its request");
            }
            generated_sizes[row] = request->generated.size();
            logprob_sizes[row]   = request->token_logprobs.size();
        }
        generated_staged = true;
        try {
            for (std::size_t row = 0; row < membership.size; ++row) {
                const std::uint32_t lane = membership.lanes[row];
                const auto& request      = slots_[lane];
                if (request == nullptr || !request->is_control_ready() ||
                    request->capture_pending || !request->budget || !request->sequence ||
                    !request->lane || request->lane->value != lane) {
                    throw std::logic_error("thinking control row lost its active request");
                }
                const std::span<const TokenId> tokens =
                    std::span<const TokenId>(membership.tokens)
                        .subspan(row * membership.row_stride, membership.row_stride);
                const OutputDecision decision =
                    request->output.preview_control(tokens, request->budget->remaining());
                if (decision.accepted_tokens != membership.row_stride || decision.finished() ||
                    decision.continuation != ContinuationAction::Decode ||
                    (decision.prefix_execution_split_after &&
                     (*decision.prefix_execution_split_after == 0 ||
                      *decision.prefix_execution_split_after > decision.accepted_tokens))) {
                    throw std::logic_error("target control preview returned an invalid decision");
                }
                prefix_execution_splits[row] = decision.prefix_execution_split_after;
                if (request->generated.size() > request->generated.capacity() ||
                    tokens.size() > request->generated.capacity() - request->generated.size()) {
                    throw std::logic_error(
                        "admission did not reserve thinking-control token capacity");
                }
                request->generated.insert(request->generated.end(), tokens.begin(), tokens.end());
                if (reports_token_logprobs_) {
                    // Engine-forced control spans, not draws: the target model's logits for these
                    // positions were never consumed, so each report says so rather than inventing
                    // one.
                    for (const TokenId forced : tokens) {
                        request->token_logprobs.push_back(
                            GeneratedTokenLogprob{.token = forced, .injected = true});
                    }
                }
            }
            phase.pause_range();
            ProgramCallScope program_call(*this);
            const runtime::ExecutionTiming timing = instance_.program->append_forced_tokens(
                membership.sequence_span(), membership.tokens, membership.row_stride,
                std::span<const std::optional<std::uint32_t>>(prefix_execution_splits.data(),
                                                              membership.size),
                &program_call.failed_timing());
            program_call.finish(timing);
            phase.resume_range();
        } catch (...) {
            rollback_generated();
            throw;
        }
        generated_staged = false;

        ++cumulative_stats_.host_work.control_units;
        for (const std::uint32_t lane : membership.lane_span()) {
            ++slots_[lane]->host_timing.control_units;
        }

        for (std::size_t row = 0; row < membership.size; ++row) {
            const std::uint32_t lane = membership.lanes[row];
            const auto& request      = slots_[lane];
            request->budget->commit(membership.row_stride);
            Scheduling::consume_service_work(*request, membership.row_stride);
            cumulative_stats_.committed_decode_tokens += membership.row_stride;
            auto timing = record_committed_output(request, membership.row_stride);
            append_output(request, request->output.commit_preview(), std::move(timing));
            request->model_state = EngineRequestState::DecodeReady;
        }
        publish_runtime_stats();
    }

public:
#if defined(NINFER_ENGINE_FAULT_INJECTION)
    // Test-only seam: each queued fault is rethrown at the top of the next worker unit,
    // before any work. Queueing several exercises the consecutive-recovery cap; a
    // logic_error exercises the invariant fail-all.
    void arm_next_worker_fault(std::exception_ptr fault) noexcept {
        std::lock_guard lock(fault_mutex_);
        worker_faults_.push_back(std::move(fault));
    }
#endif
private:
    // Recover from any std::bad_alloc in the work loop by clearing active state and
    // continuing.  The most common trigger is device-KV reservation failure, but host
    // allocations can also trigger it.  Errors active and materializing requests, resets
    // the scheduler and program state, but leaves pending requests in the FIFO so they
    // can retry once memory is freed.  The worker loop continues after this.
    // The worker holds execution_mutex_ across the failing operation and this cleanup, so
    // no Program introspection can observe a partially cleared physical state.
    // Returns false when the cleanup did not quiesce the Program: the cleanup then only
    // partially succeeded, and the Engine must fail rather than retry against a torn
    // state (contract 7.4).
    bool recover_from_oom_locked(std::exception_ptr error) noexcept {
        if (!error) { error = oom_fallback_error_; }
        try {
            scheduler_.reset();
        } catch (...) {}
        const std::shared_ptr<Request> materializing_request =
            materializing_ ? materializing_->request : nullptr;
        try {
            materializing_.reset();
        } catch (...) {}
        try {
            instance_.program->fail_all_cleanup();
        } catch (...) {}
        try {
            resources_.clear_after_program_cleanup();
        } catch (...) {}
        if (!instance_.program->quiescent_after_fail_all_cleanup()) {
            std::fprintf(stderr, "[engine] WORKER OOM: cleanup left the Program unquiesced — "
                                 "failing all\n");
            return false;
        }
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                auto slot_request = std::move(slots_[lane]);
                slots_[lane].reset();
                force_complete_error(slot_request, error);
            }
        }
        if (materializing_request != nullptr) {
            force_complete_error(materializing_request, error);
        }
        try {
            publish_runtime_stats();
        } catch (...) {}
        return true;
    }

    // The worker holds execution_mutex_ across the failing operation and this cleanup, so no
    // Program introspection can observe a partially cleared physical state.
    void fail_all_locked(std::exception_ptr error) noexcept {
        std::deque<std::shared_ptr<Request>> pending;
        {
            std::lock_guard lock(queue_mutex_);
            failed_ = true;
            pending.swap(pending_);
        }
        try {
            scheduler_.reset();
        } catch (...) {}
        const std::shared_ptr<Request> materializing_request =
            materializing_ ? materializing_->request : nullptr;
        try {
            materializing_.reset();
        } catch (...) {}
        try {
            instance_.program->fail_all_cleanup();
        } catch (...) {}
        try {
            resources_.clear_after_program_cleanup();
        } catch (...) {}
        for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
            if (slots_[lane] != nullptr) {
                auto slot_request = std::move(slots_[lane]);
                slots_[lane].reset();
                force_complete_error(slot_request, error);
            }
        }
        if (materializing_request != nullptr) {
            force_complete_error(materializing_request, error);
        }
        for (const auto& request : pending) { force_complete_error(request, error); }
        try {
            publish_runtime_stats();
        } catch (...) {}
    }

    void worker_loop() noexcept {
        bool previous_unit_was_decode = false;
        for (;;) {
            {
                std::unique_lock lock(queue_mutex_);
                if (!stopping_ && pending_.empty()) {
                    bool active = materializing_.has_value();
                    for (std::uint32_t lane = 0; lane < max_concurrency_; ++lane) {
                        active = active || slots_[lane] != nullptr;
                    }
                    if (!active) {
                        queue_cv_.wait(lock, [&] { return stopping_ || !pending_.empty(); });
                    }
                }
                if (stopping_) {
                    lock.unlock();
                    const auto error = std::make_exception_ptr(RequestError(
                        RequestErrorKind::Unavailable, "inference engine is shutting down"));
                    std::scoped_lock execution_lock(execution_mutex_);
                    fail_all_locked(error);
                    return;
                }
            }

            std::unique_lock execution_lock(execution_mutex_);
            try {
#if defined(NINFER_ENGINE_FAULT_INJECTION)
                {
                    std::exception_ptr armed;
                    std::lock_guard lock(fault_mutex_);
                    if (!worker_faults_.empty()) {
                        armed = std::move(worker_faults_.front());
                        worker_faults_.pop_front();
                    }
                    if (armed != nullptr) { std::rethrow_exception(armed); }
                }
#endif
                set_host_work_class(HostWorkClass::Control);
                HostPhaseMeasurement boundary = begin_host_phase();
                const bool have_pending       = expire_pending_requests();
                (void)progress_context_transaction(have_pending);
                (void)settle_terminal_requests(boundary);
                const auto cancelled_at_boundary = snapshot_cancellations();
                cancel_active_requests(cancelled_at_boundary, boundary);
                RoundMembership membership =
                    scheduler_.build_round_membership(slots_, max_concurrency_);
                if (admission_waits_on_state_fork_ &&
                    !instance_.program->has_unsettled_state_fork()) {
                    admission_waits_on_state_fork_ = false;
                    request_admission_check();
                }
                if (long_prefill_release_ && Clock::now() >= *long_prefill_release_) {
                    long_prefill_release_.reset();
                    request_admission_check();
                }
                // A prefill parked for a yield admission resumes once the short request finished
                // its prefill or never reached it (its materialization ended without a lane).
                if (!materializing_ && scheduler_.resume_parked_prefill()) {
                    request_admission_check();
                }
                const bool admission_check_pending =
                    admission_check_pending_.load(std::memory_order_acquire);
                const bool skip_admission = oom_backoff_ > 0;
                if (skip_admission) { --oom_backoff_; }
                if (!skip_admission &&
                    scheduler_.should_attempt_admission(
                        have_pending, admission_check_pending, !membership.empty(),
                        previous_unit_was_decode, instance_.program->has_context_transaction(),
                        prefill_owner_capture_pending()) &&
                    consume_admission_check()) {
                    (void)try_admit_one();
                    membership = scheduler_.build_round_membership(slots_, max_concurrency_);
                }

                // Cancellation is sampled once for the execution unit. A request arriving while
                // the GPU unit is in flight is observed at the next worker boundary; commit does
                // not reinterpret an already-issued unit with a later atomic read.
                const auto cancelled_at_unit_start = snapshot_cancellations();
                cancel_active_requests(cancelled_at_unit_start, boundary);
                const ControlMembership control_membership =
                    scheduler_.build_control_membership(slots_, max_concurrency_);
                if (!control_membership.empty()) {
                    set_host_work_class(HostWorkClass::Control);
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    run_control_batch(control_membership);
                    previous_unit_was_decode = true;
                    oom_recovery_count_      = 0;
                    continue;
                }
                membership = scheduler_.build_round_membership(slots_, max_concurrency_);

                bool prefill_runnable = false;
                if (const auto lane = scheduler_.prefill_lane(); lane) {
                    if (slots_[*lane] == nullptr || !slots_[*lane]->is_prefilling()) {
                        throw std::logic_error("prefill owner has no active Engine request");
                    }
                    prefill_runnable = !slots_[*lane]->capture_pending;
                }
                if (const auto lane = scheduler_.parked_prefill_lane(); lane) {
                    if (slots_[*lane] == nullptr || !slots_[*lane]->is_prefilling()) {
                        throw std::logic_error("parked prefill has no active Engine request");
                    }
                }
                const ExecutionAction action = scheduler_.choose_execution(
                    !membership.empty(), prefill_runnable, previous_unit_was_decode);
                if (action == ExecutionAction::Prefill) {
                    set_host_work_class(HostWorkClass::Prefill);
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    const Clock::time_point unit_started = Clock::now();
                    run_prefill_step(cancelled_at_unit_start);
                    scheduler_.record_prefill_unit(elapsed_ns(unit_started, Clock::now()));
                    previous_unit_was_decode = false;
                    oom_recovery_count_      = 0;
                    continue;
                }
                if (action == ExecutionAction::Decode) {
                    set_host_work_class(HostWorkClass::Decode, membership.lane_span());
                    finish_engine_phase(boundary, EngineHostPhase::Boundary);
                    const Clock::time_point unit_started = Clock::now();
                    run_decode_round(membership, cancelled_at_unit_start);
                    scheduler_.record_decode_unit(elapsed_ns(unit_started, Clock::now()));
                    previous_unit_was_decode = true;
                    oom_recovery_count_      = 0;
                    continue;
                }
                set_host_work_class(HostWorkClass::Control);
                finish_engine_phase(boundary, EngineHostPhase::Boundary);
                // Do NOT reset oom_recovery_count_ here: idle iterations and
                // admission-only iterations (where admit_planned_request caught
                // an OOM internally) did not complete a real work unit.  Only
                // successful control/prefill/decode above clears the streak.
            } catch (const std::bad_alloc& oom) {
                {
                    char buf[256];
                    buf[0] = '\0';
                    int n  = std::snprintf(buf, sizeof(buf), "[engine] WORKER OOM: %s - recovering",
                                           oom.what());
                    if (n < 0) {
                        n      = 0;
                        buf[0] = '\0';
                    }
                    if (materializing_ && (size_t)n < sizeof(buf)) {
                        n += std::snprintf(buf + n, sizeof(buf) - n, " mat=%llu",
                                           (unsigned long long)materializing_->request->id);
                    }
                    for (std::uint32_t lane = 0; lane < max_concurrency_ && (size_t)n < sizeof(buf);
                         ++lane) {
                        if (slots_[lane]) {
                            n += std::snprintf(buf + n, sizeof(buf) - n, " lane%u=%llu", lane,
                                               (unsigned long long)slots_[lane]->id);
                        }
                    }
                    std::fprintf(stderr, "%s\n", buf);
                }
                if (++oom_recovery_count_ > kOomMaxRecoveries) {
                    std::fprintf(stderr,
                                 "[engine] WORKER OOM: %u consecutive recoveries — failing all "
                                 "pending\n",
                                 oom_recovery_count_ - 1);
                    const std::exception_ptr fatal_error = oom_fallback_error_;
                    fail_all_locked(fatal_error);
                    return;
                }
                // Surface the typed retryable error, not the raw allocation exception:
                // the consumer's error contract is RequestError.
                HostPhaseMeasurement cleanup = begin_host_phase();
                const bool recovered         = recover_from_oom_locked(oom_fallback_error_);
                finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                if (!recovered) {
                    fail_all_locked(oom_fallback_error_);
                    return;
                }
                // Hold admission for a few iterations so the pending FIFO does not retry
                // straight into the allocation that just failed.
                oom_backoff_ = kOomBackoffIterations;
                // Scheduler state was cleared by recover_from_oom_locked; treat the next
                // iteration as a fresh scheduling boundary (no decode continuity).
                previous_unit_was_decode = false;
                continue;
            } catch (const std::logic_error& invariant) {
                // Invariant violation: the shared physical state can no longer be
                // safely interpreted. Contract 7.4 requires the whole Engine to fail;
                // invariant errors are never downgraded to a retry.
                std::fprintf(stderr, "[engine] WORKER INVARIANT: %s — failing all\n",
                             invariant.what());
                HostPhaseMeasurement cleanup = begin_host_phase();
                fail_all_locked(std::current_exception());
                finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                return;
            } catch (...) {
                const std::exception_ptr error = std::current_exception();
                try {
                    std::rethrow_exception(error);
                } catch (const std::exception& e) {
                    std::fprintf(stderr, "[engine] WORKER CRASH: %s\n", e.what());
                } catch (...) {
                    std::fprintf(stderr, "[engine] WORKER CRASH: unknown exception\n");
                }
                HostPhaseMeasurement cleanup = begin_host_phase();
                fail_all_locked(error);
                finish_engine_phase(cleanup, EngineHostPhase::Maintenance);
                try {
                    publish_runtime_stats();
                } catch (...) {}
                return;
            }
            execution_lock.unlock();
            std::unique_lock wait_lock(queue_mutex_);
            queue_cv_.wait_for(wait_lock, std::chrono::milliseconds(1));
        }
    }

    Instance& instance_;
    DeviceContext& device_;
    TierPolicy tier_policy_;
    int tier_banks_ = 0;
    // SP-4: serializes every tier swap. The submit thread (prefetch) and the worker
    // (pin pass) must never interleave promote/demote pairs - both read the residency
    // before their copies land, and interleaved pairs would double-move one expert.
    std::mutex tier_swap_mutex_;
    const std::uint32_t max_context_;
    const std::uint32_t max_concurrency_;
    const bool reports_token_logprobs_;
    const std::size_t max_outstanding_;
    const std::chrono::milliseconds pending_timeout_;
    const std::uint32_t prefill_chunk_;
    const std::chrono::milliseconds long_prefill_wait_;
    ResourceManagement resources_;

    // Diagnostic only: how many tier swaps this rank applied in the current request, printed with
    // the drain time at the end of tier_prefetch. Not read by any decision.
    mutable std::size_t tier_swaps_last_ = 0;
    mutable std::mutex execution_mutex_;
    mutable std::mutex queue_mutex_;
    mutable std::mutex stats_mutex_;
    std::condition_variable queue_cv_;
    std::deque<std::shared_ptr<Request>> pending_;
    std::size_t outstanding_              = 0;
    std::uint64_t next_request_id_        = 1;
    std::uint64_t next_publication_order_ = 1;
    std::array<std::shared_ptr<Request>, kMaximumConcurrency> slots_{};
    std::optional<MaterializingRequest> materializing_;
    Scheduling scheduler_;
    std::atomic<bool> admission_check_pending_{false};
    // The FIFO head was blocked by an unsettled StateImage fork. The fork settles in its lane's
    // next prefill or decode round, which does not otherwise re-arm admission.
    bool admission_waits_on_state_fork_ = false;
    // When a deferred long-prefill head reaches its wait limit; the worker re-arms admission then.
    std::optional<Clock::time_point> long_prefill_release_;
    std::uint64_t worker_accounted_elapsed_ns_ = 0;
    HostWorkClass current_host_work_class_     = HostWorkClass::Control;
    std::array<std::uint32_t, kMaximumConcurrency> current_decode_lanes_{};
    std::size_t current_decode_lane_count_ = 0;
    RuntimeStats cumulative_stats_;
    RuntimeStats published_stats_;
    // Packed tokenizer-domain masks for one lane's verify columns, reused across rounds.
    std::vector<std::uint32_t> round_mask_scratch_;
    bool stopping_                                       = false;
    bool failed_                                         = false;
    static constexpr std::uint32_t kOomBackoffIterations = 4;
    static constexpr std::uint32_t kOomMaxRecoveries     = 8; // before failing all pending
    std::uint32_t oom_backoff_        = 0; // iterations to skip admission after OOM
    std::uint32_t oom_recovery_count_ = 0; // consecutive OOMs without a successful work unit
#if defined(NINFER_ENGINE_FAULT_INJECTION)
    std::mutex fault_mutex_;
    std::deque<std::exception_ptr> worker_faults_;
#endif
    const std::exception_ptr oom_fallback_error_ = std::make_exception_ptr(
        RequestError(RequestErrorKind::Overloaded, "engine out of memory during execution"));
    std::thread worker_;
};

} // namespace ninfer::flashnext_runtime

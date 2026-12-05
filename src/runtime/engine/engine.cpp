#include "ninfer/engine.h"


#include "core/device.h"
#include "core/nvtx.h"
#include "core/startup.h"
#include <ninfer/models/qwen3_8_flash_next_125b_a6b/package.h>
#include "runtime/contract/sampling.h"
#include "runtime/contract/request.h"
#include "runtime/engine/causal_score_core.h"
#include "runtime/engine/engine_core.h"
#include "runtime/engine/flash_next/causal_score_core.h"
#include "runtime/engine/flash_next/engine_core.h"
#include "runtime/engine/flash_next/instance.h"
#include "runtime/engine/flash_next/memory_report.h"
#include "runtime/engine/startup.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <variant>

namespace ninfer {
namespace {

runtime::ResolvedRequestOptions resolve_request_options(const ModelSamplingDefaults& defaults,
                                                        SamplingMode mode, RequestOptions options) {
    if (options.execution.thinking.budget && *options.execution.thinking.budget == 0) {
        throw std::invalid_argument("thinking budget must be positive");
    }
    runtime::ResolvedRequestOptions resolved;
    resolved.execution.sampling =
        runtime::resolve_sampling(defaults, mode, options.execution.sampling);
    resolved.execution.requested_output_tokens = options.execution.requested_output_tokens;
    resolved.execution.allow_prefix_reuse      = options.execution.allow_prefix_reuse;
    resolved.execution.thinking                = options.execution.thinking;
    resolved.stop                              = std::move(options.stop);
    resolved.output                            = options.output;
    resolved.constraint                        = options.constraint;
    resolved.tool_choice                       = std::move(options.tool_choice);
    return resolved;
}

std::string context_capacity_error(std::size_t prompt_tokens, std::uint32_t max_context) {
    return "prepared prompt has " + std::to_string(prompt_tokens) +
           " tokens, exceeding Engine max_context " + std::to_string(max_context);
}

} // namespace

class PreparedPrompt::Impl {
public:
    template <class Prompt>
    Impl(PromptSummary prompt_summary, PromptPreparationStats preparation, SamplingMode mode,
         Prompt prepared)
        : summary(std::move(prompt_summary)), prepare(std::move(preparation)), sampling_mode(mode),
          value(std::move(prepared)) {}

    PromptSummary summary;
    PromptPreparationStats prepare;
    SamplingMode sampling_mode = SamplingMode::Thinking;
    std::variant<models::qwen::PreparedPrompt,
                 models::qwen3_8_flash_next_125b_a6b::Package::PreparedPrompt>
        value;
};

PreparedPrompt::PreparedPrompt() noexcept                            = default;
PreparedPrompt::~PreparedPrompt()                                    = default;
PreparedPrompt::PreparedPrompt(PreparedPrompt&&) noexcept            = default;
PreparedPrompt& PreparedPrompt::operator=(PreparedPrompt&&) noexcept = default;

PreparedPrompt::PreparedPrompt(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

const PromptSummary& PreparedPrompt::summary() const noexcept {
    static const PromptSummary empty;
    return impl_ != nullptr ? impl_->summary : empty;
}

std::span<const TokenId> PreparedPrompt::token_ids() const {
    static const std::span<const TokenId> empty;
    if (impl_ == nullptr) { return empty; }
    return std::visit([](const auto& value) { return value.token_ids(); }, impl_->value);
}

const PromptPreparationStats& PreparedPrompt::preparation_stats() const noexcept {
    static const PromptPreparationStats empty;
    return impl_ != nullptr ? impl_->prepare : empty;
}

PreparedPrompt::operator bool() const noexcept { return impl_ != nullptr; }

class GenerationHandle::Impl {
public:
    class Concept {
    public:
        virtual ~Concept() = default;
        virtual GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) = 0;
    };

    template <class Submission>
    class Model final : public Concept {
    public:
        Model(std::shared_ptr<void> keep_alive, Submission submission)
            : keep_alive_(std::move(keep_alive)), submission_(std::move(submission)) {}

        GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) override {
            return submission_.wait(sink, cancellation);
        }

    private:
        std::shared_ptr<void> keep_alive_;
        Submission submission_;
    };

    template <class Submission>
    Impl(std::shared_ptr<void> keep_alive, Submission submission,
         ResolvedSamplingParameters sampling)
        : state_(std::make_unique<Model<Submission>>(std::move(keep_alive), std::move(submission))),
          sampling_(sampling) {}

    GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
        return state_->wait(sink, cancellation);
    }

    [[nodiscard]] const ResolvedSamplingParameters& resolved_sampling() const noexcept {
        return sampling_;
    }

private:
    std::unique_ptr<Concept> state_;
    ResolvedSamplingParameters sampling_;
};

GenerationHandle::GenerationHandle() noexcept                              = default;
GenerationHandle::~GenerationHandle()                                      = default;
GenerationHandle::GenerationHandle(GenerationHandle&&) noexcept            = default;
GenerationHandle& GenerationHandle::operator=(GenerationHandle&&) noexcept = default;

GenerationHandle::GenerationHandle(std::unique_ptr<Impl> impl) noexcept : impl_(std::move(impl)) {}

GenerationHandle::operator bool() const noexcept { return impl_ != nullptr; }

const ResolvedSamplingParameters& GenerationHandle::resolved_sampling() const noexcept {
    static const ResolvedSamplingParameters empty;
    return impl_ != nullptr ? impl_->resolved_sampling() : empty;
}

GenerationResult GenerationHandle::wait(OutputSink* sink, const CancellationView& cancellation) {
    if (impl_ == nullptr) { throw std::logic_error("GenerationHandle is empty"); }
    std::unique_ptr<Impl> impl = std::move(impl_);
    return impl->wait(sink, cancellation);
}

class Engine::Impl {
public:
    using Qwen35              = runtime::InferenceInstance<models::qwen3_5::RuntimeTypes>;
    using GenerationCore      = runtime::EngineCore<Qwen35>;
    using ScoringCore         = runtime::CausalScoreCore<Qwen35>;
    using Qwen4               = runtime::InferenceInstance<models::qwen4_exp::RuntimeTypes>;
    using FlashInstance       = flashnext_runtime::FlashNextInstance;
    using FlashGenerationCore = flashnext_runtime::EngineCore<FlashInstance>;
    using FlashScoringCore    = flashnext_runtime::CausalScoreCore<FlashInstance>;
    using FlashInstance35B       = flashnext_runtime::FlashNext35BInstance;
    using FlashGenerationCore35B = flashnext_runtime::EngineCore<FlashInstance35B>;
    using FlashScoringCore35B    = flashnext_runtime::CausalScoreCore<FlashInstance35B>;
    using Core =
        std::variant<std::monostate, std::unique_ptr<GenerationCore>, std::unique_ptr<ScoringCore>,
                     std::unique_ptr<runtime::EngineCore<Qwen4>>,
                     std::unique_ptr<runtime::CausalScoreCore<Qwen4>>,
                     std::unique_ptr<FlashGenerationCore>, std::unique_ptr<FlashScoringCore>,
                     std::unique_ptr<FlashGenerationCore35B>,
                     std::unique_ptr<FlashScoringCore35B>>;

    explicit Impl(EngineOptions engine_options)
        : options(runtime::normalize_engine_options(std::move(engine_options))) {
        nvtx::ScopedRange load_range(nvtx::Name::EngineLoad, nvtx::Category::Runtime);
        auto constructed = runtime::construct_model(options);
        active           = std::move(constructed.instance);
        startup.load     = std::move(constructed.load);
        flash_execution  = std::move(constructed.execution);
        // Take the owner out of the local, or its destructor frees it here.
        sharded = std::move(constructed.sharded);
        std::visit(
            [&](const auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (flashnext_runtime::is_flash_next_instance_v<Instance>) {
                    sampling_defaults = Instance::ModelContract::sampling_defaults(
                        Instance::ModelContract::model_id);
                } else {
                    sampling_defaults = instance->frontend.sampling_defaults();
                }
            },
            active);
        initialize_description();
        StartupPhaseScope finalize_phase(options.startup_observer, StartupPhase::EngineFinalize);
        std::visit(
            [&](auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (flashnext_runtime::is_flash_next_instance_v<Instance>) {
                    if (options.purpose == EnginePurpose::CausalScoring) {
                        core = std::make_unique<flashnext_runtime::CausalScoreCore<Instance>>(
                            *instance, flash_execution->primary());
                    } else {
                        core = std::make_unique<flashnext_runtime::EngineCore<Instance>>(
                            *instance, flash_execution->primary(), options,
                            std::move(constructed.context_cost));
                    }
                } else if (options.purpose == EnginePurpose::CausalScoring) {
                    core = std::make_unique<runtime::CausalScoreCore<Instance>>(*instance);
                } else {
                    core = std::make_unique<runtime::EngineCore<Instance>>(
                        *instance, options, std::move(constructed.context_cost));
                }
            },
            active);
        finalize_phase.complete();
    }

    ~Impl() noexcept {
        if (flash_execution) { flash_execution->primary().bind_to_current_thread_noexcept(); }
        core.emplace<std::monostate>();
        if (flash_execution) {
            try {
                flash_execution->primary().synchronize();
            } catch (...) {}
        }
    }

#if defined(NINFER_ENGINE_FAULT_INJECTION)
    void arm_next_worker_fault(std::exception_ptr error) noexcept {
        auto* generation = std::get_if<std::unique_ptr<FlashGenerationCore>>(&core);
        if (generation != nullptr && *generation != nullptr) {
            (*generation)->arm_next_worker_fault(std::move(error));
        }
    }
#endif

    EngineOptions options;
    std::unique_ptr<ExecutionContext> flash_execution;
    // The two-GPU lane's group-scoped resources: the ONE mailbox and the ONE partial pair (plus the
    // logits pair) both Programs share. Declared after the devices and BEFORE the Programs, so it
    // is destroyed after the Programs that borrow it and before the devices it is allocated on.
    //
    // THIS MEMBER IS THE OWNER, and the boundary matters. `construct_model` returns the owner
    // inside `ConstructedModel`; a local of that type dies at the end of this constructor, so a
    // route that moves `instance` out and leaves `sharded` behind frees the mailbox and the partial
    // pair while both Programs keep raw pointers into it — the first column-parallel projection
    // then writes into freed device memory (cudaErrorIllegalAddress, Xid 31).
    std::unique_ptr<models::ShardedGroupOwner> sharded;
    runtime::ActiveModel active;
    EngineDescription description;
    StartupReport startup;
    ModelSamplingDefaults sampling_defaults;
    Core core;

private:
    void initialize_description() {
        description.architecture    = startup.load.architecture;
        description.model_name      = startup.load.model_name;
        description.max_context     = options.max_context;
        description.max_concurrency = options.max_concurrency;
        description.prefill_chunk   = options.prefill_chunk;
        description.kv_cache        = options.kv_cache;
        std::visit(
            [&](const auto& instance) {
                using Instance = typename std::remove_cvref_t<decltype(instance)>::element_type;
                if constexpr (flashnext_runtime::is_flash_next_instance_v<Instance>) {
                    description.kv_capacity = instance->kv_capacity_resolution.resolved_tokens;
                    // This route has no executor observations, so the startup record used to
                    // describe no device and no allocation. Report the one resident device.
                    const MemorySummary memory              = instance->program->memory_summary();
                    description.device_state_capacity       = memory.host_state_capacity_slots;
                    description.host_context_capacity_bytes = memory.host_kv_capacity_bytes;
                    startup.ranks.push_back(flashnext_runtime::rank_memory_budget(memory));
                    const DeviceMemorySnapshot physical =
                        device_memory_snapshot(Device::cuda(options.device));
                    description.ranks.push_back(
                        {0, 0, options.device, {}, physical.shared_physical_memory});
                } else {
                    const auto usage                        = instance->session->physical_usage();
                    description.device_state_capacity       = usage.capacity.state_slots;
                    description.host_context_capacity_bytes = usage.capacity.host_bytes;
                    description.kv_capacity = instance->kv_capacity_resolution.resolved_tokens;
                    startup.ranks           = instance->rank_budgets;
                    for (const auto& pool : instance->session->kv_pools())
                        description.kv_pools.push_back(
                            {pool.id.index, std::string(pool.label), 0, pool.device_page_groups});
                    // The observations arrive in rank order, so the loop index IS the rank. Using
                    // the observation's own `rank` field labelled every rank as 0, because a
                    // RankWorker does not carry its index -- the executor's order is the authority.
                    const auto observations = instance->executor->observations();
                    for (std::size_t rank_index = 0; rank_index < observations.size();
                         ++rank_index) {
                        const auto& rank = observations[rank_index];
                        int device       = options.device;
                        if (options.deployment)
                            for (const auto& configured : options.deployment->ranks)
                                if (configured.rank == static_cast<int>(rank_index))
                                    device = configured.device;
                        description.ranks.push_back(
                            {static_cast<int>(rank_index), rank.node, device, rank.hardware,
                             rank.physical_memory && rank.physical_memory->shared_physical_memory});
                    }
                }
            },
            active);
    }
};

Engine::Engine(EngineOptions options) {
    StartupObserver startup_observer = options.startup_observer;
    StartupPhaseScope startup_phase(startup_observer, StartupPhase::EngineStartup);
    impl_ = std::make_shared<Impl>(std::move(options));
    startup_phase.complete();
}

Engine::~Engine()                            = default;
Engine::Engine(Engine&&) noexcept            = default;
Engine& Engine::operator=(Engine&&) noexcept = default;

PreparedPrompt Engine::prepare(PromptInput input, const PreparationControl& control) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime);
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& instance) -> PreparedPrompt {
            auto prepared      = instance->frontend.prepare(std::move(input), control);
            PromptSummary info = prepared.summary();
            const SamplingMode sampling_mode =
                info.starts_in_reasoning ? SamplingMode::Thinking : SamplingMode::NonThinking;
            if (info.prompt_tokens > impl_->options.max_context) {
                throw std::logic_error("target Frontend admitted a prompt beyond Engine capacity");
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, sampling_mode, std::move(prepared)));
        },
        impl_->active);
}

PreparedPrompt Engine::prepare_tokens(std::vector<TokenId> token_ids,
                                      bool allow_prefix_identity) const {
    nvtx::ScopedRange prepare_range(nvtx::Name::FrontendPrepare, nvtx::Category::Runtime,
                                    static_cast<std::uint64_t>(token_ids.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& instance) -> PreparedPrompt {
            if (token_ids.size() > impl_->options.max_context) {
                throw RequestError(
                    RequestErrorKind::ContextLengthExceeded,
                    context_capacity_error(token_ids.size(), impl_->options.max_context));
            }
            auto prepared =
                instance->frontend.prepare_tokens(std::move(token_ids), allow_prefix_identity);
            PromptSummary info = prepared.summary();
            if (info.prompt_tokens > impl_->options.max_context) {
                throw std::logic_error("target Frontend admitted prompt tokens beyond capacity");
            }
            const PromptPreparationStats preparation = prepared.preparation_stats();
            return PreparedPrompt(std::make_unique<PreparedPrompt::Impl>(
                info, preparation, SamplingMode::Thinking, std::move(prepared)));
        },
        impl_->active);
}

std::vector<TokenId> Engine::tokenize_text(std::string_view text) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit([&](const auto& instance) { return instance->frontend.tokenize_text(text); },
                      impl_->active);
}

std::string Engine::detokenize_text(std::span<const TokenId> token_ids) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& instance) { return instance->frontend.detokenize_text(token_ids); },
        impl_->active);
}

std::vector<float> Engine::score_tokens(std::vector<TokenId> tokens, std::uint32_t first_target) {
    nvtx::ScopedRange score_range(nvtx::Name::Score, nvtx::Category::Scoring,
                                  static_cast<std::uint64_t>(tokens.size()));
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::CausalScoring) {
        throw std::logic_error("score_tokens requires a CausalScoring Engine");
    }
    if (tokens.size() < 2 || tokens.size() > impl_->options.max_context) {
        throw std::invalid_argument("score_tokens token count must be in [2,max_context]");
    }
    if (first_target == 0 || first_target >= tokens.size()) {
        throw std::invalid_argument("score_tokens first_target must be in [1,token_count-1]");
    }
    PreparedPrompt prompt      = prepare_tokens(std::move(tokens), false);
    const std::size_t expected = prompt.summary().prompt_tokens - first_target;
    std::vector<float> result  = std::visit(
        [&](auto& core) -> std::vector<float> {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (CoreState::element_type::purpose == EnginePurpose::CausalScoring) {
                using Prompt = typename CoreState::element_type::PreparedPrompt;
                auto* value  = std::get_if<Prompt>(&prompt.impl_->value);
                if (value == nullptr) {
                    throw std::invalid_argument("prompt belongs to another model family");
                }
                return core->score(std::move(*value), first_target);
            } else {
                throw std::logic_error("Engine scoring core is unavailable");
            }
        },
        impl_->core);
    if (result.size() != expected) {
        throw std::logic_error("target Program returned an invalid causal score count");
    }
    return result;
}

std::uint32_t Engine::count_tokens(PromptInput input, const PreparationControl& control) const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [&](const auto& instance) {
            return instance->frontend.count_tokens(std::move(input), control);
        },
        impl_->active);
}

ModelSamplingDefaults Engine::sampling_defaults() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->sampling_defaults;
}

GenerationHandle Engine::submit(PreparedPrompt prompt, RequestOptions options,
                                OutputConsumerMode consumer_mode,
                                GenerationObservationOptions observation,
                                std::chrono::steady_clock::time_point pending_deadline) {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    if (impl_->options.purpose != EnginePurpose::Generation) {
        throw std::logic_error("submit requires a Generation Engine");
    }
    if (prompt.impl_ == nullptr) { throw std::invalid_argument("PreparedPrompt is empty"); }
    if (consumer_mode != OutputConsumerMode::Streaming &&
        (observation.live_timings || observation.prompt_progress)) {
        throw std::invalid_argument("live generation observations require a Streaming consumer");
    }

    runtime::ResolvedRequestOptions resolved_options = resolve_request_options(
        impl_->sampling_defaults, prompt.impl_->sampling_mode, std::move(options));
    const ResolvedSamplingParameters resolved_sampling = resolved_options.execution.sampling;

    const PromptSummary prompt_summary = prompt.impl_->summary;
    if (prompt_summary.prompt_tokens > impl_->options.max_context) {
        throw RequestError(
            RequestErrorKind::ContextLengthExceeded,
            context_capacity_error(prompt_summary.prompt_tokens, impl_->options.max_context));
    }
    const double prepare_seconds = prompt.impl_->prepare.seconds;
    if (resolved_options.execution.requested_output_tokens == 0) {
        struct ImmediateSubmission {
            GenerationResult result;
            OutputConsumerMode consumer_mode = OutputConsumerMode::Aggregate;

            GenerationResult wait(OutputSink* sink, const CancellationView& cancellation) {
                const bool streaming = consumer_mode == OutputConsumerMode::Streaming;
                if (streaming != (sink != nullptr)) {
                    throw std::invalid_argument(
                        "GenerationHandle wait sink does not match its submitted consumer mode");
                }
                if (cancellation.requested()) { result.finish_reason = FinishReason::Cancelled; }
                return std::move(result);
            }
        } immediate{.consumer_mode = consumer_mode};

        immediate.result.prompt        = prompt_summary;
        immediate.result.finish_reason = FinishReason::OutputLimit;
        immediate.result.stats.thinking.configured_budget =
            resolved_options.execution.thinking.budget;
        immediate.result.stats.timings.prepare_seconds = prepare_seconds;
        immediate.result.stats.timings.total_seconds   = prepare_seconds;
        prompt.impl_.reset();
        return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
            impl_, std::move(immediate), resolved_sampling));
    }

    return std::visit(
        [&](auto& core) -> GenerationHandle {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else if constexpr (CoreState::element_type::purpose == EnginePurpose::CausalScoring) {
                throw std::logic_error("Engine generation core is unavailable");
            } else {
                using Prompt = typename CoreState::element_type::PreparedPrompt;
                auto* value  = std::get_if<Prompt>(&prompt.impl_->value);
                if (value == nullptr) {
                    throw std::invalid_argument("prompt belongs to another model family");
                }
                auto submission = core->submit(std::move(*value), prompt_summary, prepare_seconds,
                                               std::move(resolved_options), consumer_mode,
                                               std::move(observation), pending_deadline);
                return GenerationHandle(std::make_unique<GenerationHandle::Impl>(
                    impl_, std::move(submission), resolved_sampling));
            }
        },
        impl_->core);
}

GenerationResult Engine::generate(PreparedPrompt prompt, RequestOptions options, OutputSink* sink,
                                  const CancellationView& cancellation) {
    const OutputConsumerMode consumer_mode =
        sink != nullptr ? OutputConsumerMode::Streaming : OutputConsumerMode::Aggregate;
    return submit(std::move(prompt), std::move(options), consumer_mode, {})
        .wait(sink, cancellation);
}

const EngineOptions& Engine::options() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->options;
}

const EngineDescription& Engine::description() const {
    if (!impl_) throw std::logic_error("Engine is moved from");
    return impl_->description;
}

const StartupReport& Engine::startup_report() const {
    if (!impl_) throw std::logic_error("Engine is moved from");
    return impl_->startup;
}

EngineSnapshot Engine::snapshot() const {
    if (!impl_) throw std::logic_error("Engine is moved from");
    auto result = std::visit(
        [](const auto& core) -> EngineSnapshot {
            using State = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<State, std::monostate>)
                throw std::logic_error("Engine core is unavailable");
            else
                return core->snapshot();
        },
        impl_->core);
    result.media =
        std::visit([](const auto& instance) { return instance->frontend.media_cache_summary(); },
                   impl_->active);
    return result;
}

bool Engine::is_available() const {
    if (impl_ == nullptr) { return false; }
    return std::visit(
        [](const auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                return false;
            } else {
                return core != nullptr && core->is_available();
            }
        },
        impl_->core);
}

void Engine::reset_measurement_peaks() {
    if (impl_ == nullptr) { return; }
    std::visit(
        [](auto& core) {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (!std::is_same_v<CoreState, std::monostate>) {
                core->reset_measurement_peaks();
            }
        },
        impl_->core);
}

LoadSummary Engine::load_summary() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return impl_->startup.load;
}

RuntimeStats Engine::runtime_stats() const {
    if (impl_ == nullptr) { throw std::logic_error("Engine is moved from"); }
    return std::visit(
        [](const auto& core) -> RuntimeStats {
            using CoreState = std::remove_cvref_t<decltype(core)>;
            if constexpr (std::is_same_v<CoreState, std::monostate>) {
                throw std::logic_error("Engine core is unavailable");
            } else {
                return core->runtime_stats();
            }
        },
        impl_->core);
}

#if defined(NINFER_ENGINE_FAULT_INJECTION)
void Engine::arm_next_worker_fault(WorkerFault fault) noexcept {
    if (impl_ == nullptr) { return; }
    std::exception_ptr error =
        fault == WorkerFault::Oom
            ? std::make_exception_ptr(std::bad_alloc())
            : std::make_exception_ptr(std::logic_error("test-injected invariant violation"));
    impl_->arm_next_worker_fault(std::move(error));
}
#endif

} // namespace ninfer

#pragma once

#include "ninfer/types.h"
#include "runtime/engine/causal_score_queue.h"
#include "runtime/engine/kv_capacity.h"
#include "runtime/observability/snapshot.h"

#include <cstdint>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <variant>
#include <vector>

namespace ninfer::runtime {

// One scoring job owns the execution slot until its result is delivered.
template <class Instance>
class CausalScoreCore {
public:
    static constexpr EnginePurpose purpose = EnginePurpose::CausalScoring;

    using ModelContract  = typename Instance::ModelContract;
    using PreparedPrompt = typename ModelContract::PreparedPrompt;

    explicit CausalScoreCore(Instance& instance)
        : instance_(instance), queue_(*this, "causal scoring engine is unavailable") {
        published_snapshot_.ranks.assign(instance_.executor->observations().begin(),
                                         instance_.executor->observations().end());
        queue_.start([this] { instance_.executor->bind_to_current_thread(); });
    }

    ~CausalScoreCore() noexcept = default;

    CausalScoreCore(const CausalScoreCore&)            = delete;
    CausalScoreCore& operator=(const CausalScoreCore&) = delete;

    [[nodiscard]] std::vector<float> score(PreparedPrompt prompt, std::uint32_t first_target) {
        return queue_.score(std::move(prompt), first_target);
    }

    [[nodiscard]] EngineSnapshot snapshot() const {
        std::lock_guard lock(stats_mutex_);
        return published_snapshot_;
    }

    [[nodiscard]] RuntimeStats runtime_stats() const {
        std::lock_guard lock(stats_mutex_);
        return published_snapshot_.runtime;
    }

    [[nodiscard]] bool is_available() const { return queue_.is_available(); }

    void reset_measurement_peaks() {
        std::scoped_lock execution_lock(execution_mutex_);
        if (instance_.executor->has_pending_work())
            throw std::logic_error("measurement window requires an idle engine");
        instance_.session->reset_measurement_peaks();
        std::lock_guard stats_lock(stats_mutex_);
        const auto ranks = instance_.executor->observations();
        published_snapshot_.ranks.assign(ranks.begin(), ranks.end());
    }

private:
    template <class, class>
    friend class ninfer::runtime::CausalScoreQueue;

    void publish() {
        std::lock_guard lock(stats_mutex_);
        published_snapshot_.stamp = {published_snapshot_.stamp.sequence + 1, observation_time_ns()};
        published_snapshot_.scoring    = scoring_;
        published_snapshot_.executions = instance_.executor->execution_statistics();
        const auto ranks               = instance_.executor->observations();
        published_snapshot_.ranks.assign(ranks.begin(), ranks.end());
    }

    [[nodiscard]] std::uint64_t job_started() const { return observation_time_ns(); }

    void job_begin() {
        execution_started_   = false;
        scoring_.active_jobs = 1;
        publish();
    }

    std::vector<float> run(PreparedPrompt prompt, std::uint32_t first_target) {
        std::scoped_lock lock(execution_mutex_);
        execution_started_ = false;
        const auto ticket  = instance_.session->start_score(std::move(prompt), first_target);
        if (!ticket) {
            instance_.executor->fail("scoring execution slot is occupied");
            throw std::logic_error("scoring execution slot is occupied");
        }
        execution_started_ = true;
        instance_.executor->flush();
        for (;;) {
            auto event = instance_.session->poll();
            if (event) {
                if (event->ticket != *ticket ||
                    !std::holds_alternative<typename ModelContract::ScoreComplete>(event->result)) {
                    throw std::logic_error("scoring received an unrelated execution result");
                }
                return std::move(
                    std::get<typename ModelContract::ScoreComplete>(event->result).logprobs);
            }
            instance_.executor->flush();
            std::this_thread::yield();
        }
    }

    void job_succeeded(const std::vector<float>& result, std::uint64_t started) {
        ++scoring_.completed_jobs;
        scoring_.scored_tokens += result.size();
        scoring_.active_jobs = 0;
        scoring_.wall.observe(observation_time_ns() - started);
        publish();
    }

    bool job_failure_cleanup() {
        if (!execution_started_ && !instance_.executor->failed()) { return false; }
        std::scoped_lock lock(execution_mutex_);
        instance_.session->fail_all_cleanup();
        return true;
    }

    void job_failure_published(std::uint64_t) {
        ++scoring_.failed_jobs;
        scoring_.active_jobs = 0;
        publish();
    }

    Instance& instance_;
    mutable std::mutex execution_mutex_;
    mutable std::mutex stats_mutex_;
    EngineSnapshot published_snapshot_;
    ScoringStatistics scoring_;
    bool execution_started_ = false;
    CausalScoreQueue<PreparedPrompt, CausalScoreCore> queue_;
};

} // namespace ninfer::runtime

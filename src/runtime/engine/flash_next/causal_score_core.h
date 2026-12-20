#pragma once

#include "core/device.h"
#include "ninfer/types.h"
#include "runtime/engine/causal_score_queue.h"
#include "runtime/engine/kv_capacity.h"

#include <cstdint>
#include <mutex>
#include <utility>
#include <vector>

namespace ninfer::flashnext_runtime {

using namespace ninfer::runtime;

// Single-owner execution core for offline causal scoring. It deliberately has no request queue,
// Scheduler, ResourceManager, continuation catalog, or batching policy.
template <class Instance>
class CausalScoreCore {
public:
    using ModelContract  = typename Instance::ModelContract;
    using PreparedPrompt = typename ModelContract::PreparedPrompt;

    static constexpr EnginePurpose purpose = EnginePurpose::CausalScoring;

    CausalScoreCore(Instance& instance, DeviceContext& device)
        : instance_(instance), device_(device), queue_(*this, "causal scoring engine is stopping") {
        queue_.start([this] { device_.bind_to_current_thread(); });
    }

    ~CausalScoreCore() noexcept = default;

    CausalScoreCore(const CausalScoreCore&)            = delete;
    CausalScoreCore& operator=(const CausalScoreCore&) = delete;

    [[nodiscard]] std::vector<float> score(PreparedPrompt prompt, std::uint32_t first_target) {
        return queue_.score(std::move(prompt), first_target);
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

    [[nodiscard]] RuntimeStats runtime_stats() const noexcept { return {}; }

    [[nodiscard]] EngineSnapshot snapshot() const noexcept { return {}; }

    [[nodiscard]] bool is_available() const { return queue_.is_available(); }

    void reset_measurement_peaks() noexcept {
        try {
            std::scoped_lock lock(execution_mutex_);
            instance_.program->reset_memory_peaks();
        } catch (...) {}
    }

private:
    template <class, class>
    friend class ninfer::runtime::CausalScoreQueue;

    [[nodiscard]] std::uint64_t job_started() const noexcept { return 0; }

    void job_begin() noexcept {}

    void job_succeeded(const std::vector<float>&, std::uint64_t) noexcept {}

    bool job_failure_cleanup() noexcept { return false; }

    void job_failure_published(std::uint64_t) noexcept {}

    std::vector<float> run(PreparedPrompt prompt, std::uint32_t first_target) {
        std::scoped_lock lock(execution_mutex_);
        return instance_.program->causal_score(std::move(prompt), first_target);
    }

    Instance& instance_;
    DeviceContext& device_;
    mutable std::mutex execution_mutex_;
    CausalScoreQueue<PreparedPrompt, CausalScoreCore> queue_;
};

} // namespace ninfer::flashnext_runtime

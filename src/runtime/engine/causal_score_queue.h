#pragma once

#include <condition_variable>
#include <cstdint>
#include <exception>
#include <future>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace ninfer::runtime {

// Single-slot scoring queue shared by the legacy and flash-next causal-score cores. One worker
// thread owns the execution slot and each synchronous score() call holds it until its result is
// delivered. The Policy supplies backend-specific execution and observation hooks.
template <class PreparedPrompt, class Policy>
class CausalScoreQueue {
public:
    CausalScoreQueue(Policy& policy, std::string unavailable_message)
        : policy_(policy), unavailable_message_(std::move(unavailable_message)) {}

    ~CausalScoreQueue() noexcept {
        {
            std::lock_guard lock(queue_mutex_);
            stopping_ = true;
        }
        queue_cv_.notify_all();
        if (worker_.joinable()) { worker_.join(); }
    }

    CausalScoreQueue(const CausalScoreQueue&)            = delete;
    CausalScoreQueue& operator=(const CausalScoreQueue&) = delete;

    template <class Bind>
    void start(Bind bind) {
        std::promise<void> startup;
        std::future<void> started = startup.get_future();
        worker_ =
            std::thread([this, bind = std::move(bind), startup = std::move(startup)]() mutable {
                try {
                    bind();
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

    [[nodiscard]] std::vector<float> score(PreparedPrompt prompt, std::uint32_t first_target) {
        // One synchronous public call owns the sole job slot until its result is delivered.
        std::scoped_lock call_lock(call_mutex_);
        auto job                               = std::make_unique<Job>();
        job->prompt                            = std::move(prompt);
        job->first_target                      = first_target;
        std::future<std::vector<float>> result = job->promise.get_future();
        {
            std::lock_guard queue_lock(queue_mutex_);
            if (stopping_ || failed_) { throw std::runtime_error(unavailable_message_); }
            if (job_ != nullptr) {
                throw std::logic_error("causal scoring core already has an in-flight job");
            }
            job_ = std::move(job);
        }
        queue_cv_.notify_one();
        return result.get();
    }

    [[nodiscard]] bool is_available() const {
        std::lock_guard lock(queue_mutex_);
        return !stopping_ && !failed_;
    }

private:
    struct Job {
        PreparedPrompt prompt;
        std::uint32_t first_target = 0;
        std::promise<std::vector<float>> promise;
    };

    void worker_loop() noexcept {
        for (;;) {
            std::unique_ptr<Job> job;
            {
                std::unique_lock lock(queue_mutex_);
                queue_cv_.wait(lock, [&] { return stopping_ || job_ != nullptr; });
                if (job_ == nullptr) {
                    if (stopping_) { return; }
                    continue;
                }
                job = std::move(job_);
            }
            const auto started = policy_.job_started();
            policy_.job_begin();
            try {
                std::vector<float> result = policy_.run(std::move(job->prompt), job->first_target);
                policy_.job_succeeded(result, started);
                job->promise.set_value(std::move(result));
            } catch (...) {
                const auto error       = std::current_exception();
                const bool fail_engine = policy_.job_failure_cleanup();
                if (fail_engine) {
                    std::lock_guard lock(queue_mutex_);
                    failed_ = true;
                }
                policy_.job_failure_published(started);
                try {
                    job->promise.set_exception(error);
                } catch (...) {}
            }
        }
    }

    Policy& policy_;
    std::string unavailable_message_;
    mutable std::mutex call_mutex_;
    mutable std::mutex queue_mutex_;
    std::condition_variable queue_cv_;
    std::unique_ptr<Job> job_;
    bool stopping_ = false;
    bool failed_   = false;
    std::thread worker_;
};

} // namespace ninfer::runtime

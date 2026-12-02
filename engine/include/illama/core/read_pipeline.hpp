// Model-independent bounded read scheduling. Buffer ownership stays with the caller.
#pragma once
#include <algorithm>
#include <condition_variable>
#include <cstddef>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace illama::core {
inline bool schedule_enabled(const char* name) {
    const char* v = std::getenv(name);
    return v == nullptr || v[0] != '0';
}

// A slot can be filled again only after the consumer has queued its completion fence.
// The caller still waits that fence before writing the slot (DMA may be in flight).
class ReadWindow {
    std::mutex mu_;
    std::condition_variable cv_;
    size_t slots_ = 1, issued_ = 0;
    bool stopped_ = false;
public:
    void reset(size_t slots) {
        std::lock_guard<std::mutex> lock(mu_);
        slots_ = std::max<size_t>(1, slots); issued_ = 0; stopped_ = false;
    }
    bool acquire(size_t job) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return stopped_ || job < slots_ || issued_ > job - slots_; });
        return !stopped_;
    }
    void release(size_t job) {
        { std::lock_guard<std::mutex> lock(mu_); issued_ = std::max(issued_, job + 1); }
        cv_.notify_all();
    }
    void cancel() {
        { std::lock_guard<std::mutex> lock(mu_); stopped_ = true; }
        cv_.notify_all();
    }
};

// Demand-only producer ring: callers supply the exact requested work, its buffers,
// and completion fences. No model name, tensor layout or CUDA dependency here.
class ReadPipeline {
    ReadWindow window_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::vector<unsigned char> ready_;
    std::vector<std::thread> workers_;
    std::exception_ptr failure_;
    size_t next_ = 0;
    bool stop_ = false;
public:
    ReadPipeline(size_t jobs, size_t slots, size_t threads, std::function<void(size_t)> fill) : ready_(jobs, 0) {
        window_.reset(slots);
        try {
            for (size_t t = 0; t < std::min(jobs, std::max<size_t>(1, threads)); ++t)
                workers_.emplace_back([this, fill] {
                    try {
                        for (;;) {
                            size_t j;
                            { std::lock_guard<std::mutex> lock(mu_); if (stop_ || next_ == ready_.size()) return; j = next_++; }
                            if (!window_.acquire(j)) return;
                            fill(j);
                            { std::lock_guard<std::mutex> lock(mu_); ready_[j] = 1; }
                            cv_.notify_all();
                        }
                    } catch (...) {
                        { std::lock_guard<std::mutex> lock(mu_); if (!failure_) failure_ = std::current_exception(); stop_ = true; }
                        window_.cancel(); cv_.notify_all();
                    }
                });
        } catch (...) { cancel(); throw; }
    }
    ReadPipeline(const ReadPipeline&) = delete;
    ReadPipeline& operator=(const ReadPipeline&) = delete;
    ~ReadPipeline() { cancel(); }
    void wait(size_t j) {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [&] { return failure_ || ready_.at(j) || stop_; });
        if (failure_) std::rethrow_exception(failure_);
        if (!ready_[j]) throw std::runtime_error("read pipeline cancelled");
    }
    void release(size_t j) { window_.release(j); }
    void cancel() {
        { std::lock_guard<std::mutex> lock(mu_); stop_ = true; }
        window_.cancel(); cv_.notify_all();
        for (auto& t : workers_) if (t.joinable()) t.join();
    }
};
} // namespace illama::core

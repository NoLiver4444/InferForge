#pragma once

#include <chrono>
#include <cstdint>
#include <mutex>

namespace coursework {

struct MetricsSnapshot {
    std::uint64_t total_requests = 0;
    std::uint64_t successful_requests = 0;
    std::uint64_t failed_requests = 0;

    std::uint64_t inference_count = 0;
    double average_inference_time_ms = 0.0;
};

class MetricsCollector {
private:
    mutable std::mutex mutex_;

    std::uint64_t total_requests_ = 0;
    std::uint64_t successful_requests_ = 0;
    std::uint64_t failed_requests_ = 0;

    std::uint64_t inference_count_ = 0;

    std::chrono::nanoseconds total_inference_time_{0};

public:
    void recordRequest(bool successful);

    void recordInference(std::chrono::nanoseconds duration);

    MetricsSnapshot snapshot() const;
};

}  // namespace coursework
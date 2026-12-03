#include <coursework/metrics_collector.hpp>

#include <mutex>
#include <stdexcept>

namespace coursework {

void MetricsCollector::recordRequest(bool successful) {
    std::lock_guard<std::mutex> lock(mutex_);

    ++total_requests_;

    if (successful) {
        ++successful_requests_;
    } else {
        ++failed_requests_;
    }
}

void MetricsCollector::recordInference(std::chrono::nanoseconds duration) {
    if (duration.count() < 0) {
        throw std::invalid_argument("Inference duration must not be negative");
    }

    std::lock_guard<std::mutex> lock(mutex_);

    ++inference_count_;
    total_inference_time_ += duration;
}

MetricsSnapshot MetricsCollector::snapshot() const {
    std::lock_guard<std::mutex> lock(mutex_);

    MetricsSnapshot result;

    result.total_requests = total_requests_;
    result.successful_requests = successful_requests_;
    result.failed_requests = failed_requests_;
    result.inference_count = inference_count_;

    if (inference_count_ > 0) {
        const double total_ms =
            std::chrono::duration<double, std::milli>(total_inference_time_).count();

        result.average_inference_time_ms = total_ms / static_cast<double>(inference_count_);
    }

    return result;
}

}  // namespace coursework
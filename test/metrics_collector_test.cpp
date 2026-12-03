
#include <gtest/gtest.h>

#include <coursework/metrics_collector.hpp>

#include <chrono>
#include <thread>
#include <vector>

using namespace coursework;
using namespace std::chrono_literals;

TEST(MetricsCollectorTest, InitiallyEmpty) {
    MetricsCollector metrics;

    const auto result = metrics.snapshot();

    EXPECT_EQ(result.total_requests, 0);
    EXPECT_EQ(result.successful_requests, 0);
    EXPECT_EQ(result.failed_requests, 0);
    EXPECT_EQ(result.inference_count, 0);
    EXPECT_DOUBLE_EQ(result.average_inference_time_ms, 0.0);
}

TEST(MetricsCollectorTest, CountsRequests) {
    MetricsCollector metrics;

    metrics.recordRequest(true);
    metrics.recordRequest(true);
    metrics.recordRequest(false);

    const auto result = metrics.snapshot();

    EXPECT_EQ(result.total_requests, 3);
    EXPECT_EQ(result.successful_requests, 2);
    EXPECT_EQ(result.failed_requests, 1);
}

TEST(MetricsCollectorTest, CalculatesAverageInferenceTime) {
    MetricsCollector metrics;

    metrics.recordInference(10ms);
    metrics.recordInference(20ms);
    metrics.recordInference(30ms);

    const auto result = metrics.snapshot();

    EXPECT_EQ(result.inference_count, 3);
    EXPECT_DOUBLE_EQ(result.average_inference_time_ms, 20.0);
}

TEST(MetricsCollectorTest, RejectsNegativeDuration) {
    MetricsCollector metrics;

    EXPECT_THROW(metrics.recordInference(-1ns), std::invalid_argument);

    EXPECT_EQ(metrics.snapshot().inference_count, 0);
}

TEST(MetricsCollectorTest, ConcurrentRequestsAreCounted) {
    MetricsCollector metrics;

    constexpr int thread_count = 8;
    constexpr int requests_per_thread = 1000;

    std::vector<std::thread> threads;

    for (int i = 0; i < thread_count; ++i) {
        threads.emplace_back([&metrics]() {
            for (int j = 0; j < requests_per_thread; ++j) {
                metrics.recordRequest(true);
                metrics.recordInference(1ms);
            }
        });
    }

    for (auto& thread : threads) {
        thread.join();
    }

    const auto result = metrics.snapshot();

    EXPECT_EQ(result.total_requests, 8000);
    EXPECT_EQ(result.successful_requests, 8000);
    EXPECT_EQ(result.failed_requests, 0);

    EXPECT_EQ(result.inference_count, 8000);

    EXPECT_DOUBLE_EQ(result.average_inference_time_ms, 1.0);
}

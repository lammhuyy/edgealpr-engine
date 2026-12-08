#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "edgealpr/core/bounded_spsc_queue.hpp"

namespace edgealpr::core {

struct PercentileSummary {
  std::uint64_t count = 0;
  double min_us = 0.0;
  double p50_us = 0.0;
  double p95_us = 0.0;
  double p99_us = 0.0;
  double max_us = 0.0;
};

/// Single-writer, fixed-bucket log-linear latency histogram with zero heap allocations.
/// Covers 0 ns to ~17.18 seconds (2^34 ns) across 20 coarse bands x 32 sub-buckets,
/// plus an overflow counter for samples >= 2^34 ns.
class LatencyHistogram {
 public:
  static constexpr std::size_t kCoarseBands = 20;
  static constexpr std::size_t kSubBuckets = 32;
  static constexpr std::size_t kNumBuckets = kCoarseBands * kSubBuckets;

  LatencyHistogram() = default;

  /// Records one monotonic latency sample in nanoseconds (O(1), 0 allocations).
  void record_ns(std::int64_t ns) noexcept;

  /// Computes min/p50/p95/p99/max in microseconds. Safe on empty histograms (all 0.0).
  [[nodiscard]] PercentileSummary summarize() const noexcept;

  [[nodiscard]] std::uint64_t count() const noexcept { return count_; }
  [[nodiscard]] std::uint64_t overflow_count() const noexcept { return overflow_count_; }
  [[nodiscard]] std::int64_t min_ns() const noexcept { return min_ns_; }
  [[nodiscard]] std::int64_t max_ns() const noexcept { return max_ns_; }
  [[nodiscard]] std::uint64_t sum_ns() const noexcept { return sum_ns_; }

 private:
  std::array<std::uint64_t, kNumBuckets> buckets_{};
  std::uint64_t overflow_count_ = 0;
  std::uint64_t count_ = 0;
  std::int64_t min_ns_ = 0;
  std::int64_t max_ns_ = 0;
  std::uint64_t sum_ns_ = 0;
};

/// Complete pipeline observability snapshot assembled after all worker threads join.
struct PipelineMetrics {
  LatencyHistogram stage1_capture{};
  LatencyHistogram stage2_inference{};
  LatencyHistogram stage3_output{};
  LatencyHistogram end_to_end{};

  std::uint64_t frames_produced = 0;
  std::uint64_t frames_processed = 0;
  std::uint64_t dropped_pool_exhausted = 0;
  std::uint64_t dropped_q1_overflow = 0;
  std::uint64_t dropped_infer_error = 0;
  std::uint64_t dropped_q2_overflow = 0;
  std::uint64_t dropped_output_error = 0;
  std::uint64_t dropped_shutdown = 0;

  std::size_t pool_capacity = 0;
  std::size_t pool_in_use_at_shutdown = 0;

  std::uint64_t capture_errors = 0;
  std::uint64_t capture_retries = 0;
  std::uint64_t rss_start_bytes = 0;
  std::uint64_t rss_end_bytes = 0;

  std::uint64_t ocr_calls = 0;
  std::uint64_t tracks_created = 0;
  std::uint64_t tracks_confirmed = 0;
  std::uint64_t tracks_expired = 0;
  std::uint64_t tracks_dropped_capacity = 0;

  QueueSnapshot log_queue{};
  std::uint64_t log_records_written = 0;
  std::uint64_t log_write_errors = 0;

  double cpu_time_sec = 0.0;
  double wall_time_sec = 0.0;

  QueueSnapshot q1{};
  QueueSnapshot q2{};

  [[nodiscard]] std::uint64_t total_dropped() const noexcept;
  [[nodiscard]] bool accounting_ok() const noexcept;
  [[nodiscard]] std::string format_shutdown_report() const;
};

}  // namespace edgealpr::core

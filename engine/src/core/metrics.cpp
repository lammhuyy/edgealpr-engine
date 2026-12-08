#include "edgealpr/core/metrics.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>
#include <utility>

namespace edgealpr::core {

namespace {

constexpr std::uint64_t kBand0LimitNs = 1ULL << 15u;      // 32,768 ns
constexpr std::uint64_t kHistogramMaxNs = 1ULL << 34u;    // ~17.18 s

std::uint32_t floor_log2_u64(std::uint64_t v) noexcept {
  std::uint32_t r = 0;
  if (v >= (1ULL << 32u)) {
    v >>= 32u;
    r += 32u;
  }
  if (v >= (1ULL << 16u)) {
    v >>= 16u;
    r += 16u;
  }
  if (v >= (1ULL << 8u)) {
    v >>= 8u;
    r += 8u;
  }
  if (v >= (1ULL << 4u)) {
    v >>= 4u;
    r += 4u;
  }
  if (v >= (1ULL << 2u)) {
    v >>= 2u;
    r += 2u;
  }
  if (v >= (1ULL << 1u)) {
    r += 1u;
  }
  return r;
}

std::pair<std::uint64_t, std::uint64_t> bucket_bounds_ns(std::size_t idx) noexcept {
  const std::size_t band = idx / LatencyHistogram::kSubBuckets;
  const std::size_t sub = idx % LatencyHistogram::kSubBuckets;
  if (band == 0) {
    const std::uint64_t lo = static_cast<std::uint64_t>(sub) << 10u;
    const std::uint64_t hi = static_cast<std::uint64_t>(sub + 1u) << 10u;
    return {lo, hi};
  }
  const auto msb = static_cast<std::uint32_t>(band + 14u);
  const std::uint32_t shift = msb - 5u;
  const std::uint64_t base = 1ULL << msb;
  const std::uint64_t step = 1ULL << shift;
  const std::uint64_t lo = base + (static_cast<std::uint64_t>(sub) * step);
  const std::uint64_t hi = lo + step;
  return {lo, hi};
}

double percentile_from_buckets(const std::array<std::uint64_t, LatencyHistogram::kNumBuckets>& buckets,
                               std::uint64_t count,
                               std::int64_t min_ns,
                               std::int64_t max_ns,
                               double fraction) noexcept {
  if (count == 0) {
    return 0.0;
  }
  const double raw_rank = std::ceil(fraction * static_cast<double>(count));
  const auto target = std::max<std::uint64_t>(1u, static_cast<std::uint64_t>(raw_rank));

  std::uint64_t cumulative = 0;
  for (std::size_t idx = 0; idx < LatencyHistogram::kNumBuckets; ++idx) {
    cumulative += buckets[idx];
    if (cumulative >= target) {
      const auto [lo_ns, hi_ns] = bucket_bounds_ns(idx);
      const double midpoint_ns = (static_cast<double>(lo_ns) + static_cast<double>(hi_ns)) * 0.5;
      const double clamped_ns = std::clamp(
          midpoint_ns, static_cast<double>(min_ns), static_cast<double>(max_ns));
      return clamped_ns / 1000.0;
    }
  }
  return static_cast<double>(max_ns) / 1000.0;
}

void format_latency_line(std::ostringstream& oss,
                         const char* name,
                         const PercentileSummary& s) {
  oss << "  " << std::left << std::setw(23) << (std::string(name) + ':') << "count=" << s.count
      << " p50=" << s.p50_us << " p95=" << s.p95_us << " p99=" << s.p99_us
      << " min=" << s.min_us << " max=" << s.max_us << '\n';
}

void format_queue_line(std::ostringstream& oss,
                       const char* name,
                       const QueueSnapshot& q) {
  oss << "  " << std::left << std::setw(23) << (std::string(name) + ':')
      << "enqueued=" << q.counters.enqueued << " dequeued=" << q.counters.dequeued
      << " dropped=" << q.counters.dropped << " depth_final=" << q.current_depth
      << " depth_peak=" << q.peak_depth << " capacity=" << q.capacity << '\n';
}

}  // namespace

void LatencyHistogram::record_ns(std::int64_t ns) noexcept {
  const std::int64_t sample_ns = ns < 0 ? 0 : ns;
  const auto uval = static_cast<std::uint64_t>(sample_ns);

  if (count_ == 0) {
    min_ns_ = sample_ns;
    max_ns_ = sample_ns;
  } else {
    min_ns_ = std::min(min_ns_, sample_ns);
    max_ns_ = std::max(max_ns_, sample_ns);
  }
  ++count_;
  sum_ns_ += uval;

  if (uval < kBand0LimitNs) {
    const auto sub = static_cast<std::size_t>(uval >> 10u);
    ++buckets_[sub];
    return;
  }
  if (uval >= kHistogramMaxNs) {
    ++overflow_count_;
    return;
  }

  const std::uint32_t msb = floor_log2_u64(uval);  // 15..33
  const auto band = static_cast<std::size_t>(msb - 14u);
  const std::uint32_t shift = msb - 5u;
  const auto sub = static_cast<std::size_t>((uval >> shift) & 31u);
  ++buckets_[(band * kSubBuckets) + sub];
}

PercentileSummary LatencyHistogram::summarize() const noexcept {
  PercentileSummary summary{};
  if (count_ == 0) {
    return summary;
  }
  summary.count = count_;
  summary.min_us = static_cast<double>(min_ns_) / 1000.0;
  summary.max_us = static_cast<double>(max_ns_) / 1000.0;
  summary.p50_us = percentile_from_buckets(buckets_, count_, min_ns_, max_ns_, 0.50);
  summary.p95_us = percentile_from_buckets(buckets_, count_, min_ns_, max_ns_, 0.95);
  summary.p99_us = percentile_from_buckets(buckets_, count_, min_ns_, max_ns_, 0.99);
  summary.p95_us = std::max(summary.p95_us, summary.p50_us);
  summary.p99_us = std::max(summary.p99_us, summary.p95_us);
  return summary;
}

std::uint64_t PipelineMetrics::total_dropped() const noexcept {
  return dropped_pool_exhausted + dropped_q1_overflow + dropped_infer_error +
         dropped_q2_overflow + dropped_output_error + dropped_shutdown;
}

bool PipelineMetrics::accounting_ok() const noexcept {
  return frames_produced == frames_processed + total_dropped();
}

std::string PipelineMetrics::format_shutdown_report() const {
  std::ostringstream oss;
  const std::uint64_t dropped = total_dropped();
  const bool ok = accounting_ok();

  oss << "=== EdgeALPR Pipeline Shutdown Metrics ===\n";
  oss << "Frames:\n";
  oss << "  produced:              " << frames_produced << '\n';
  oss << "  processed:             " << frames_processed << '\n';
  oss << "  dropped_total:         " << dropped << '\n';
  oss << "    pool_exhausted:      " << dropped_pool_exhausted << '\n';
  oss << "    q1_cap_to_infer:     " << dropped_q1_overflow << '\n';
  oss << "    infer_error:         " << dropped_infer_error << '\n';
  oss << "    q2_infer_to_out:     " << dropped_q2_overflow << '\n';
  oss << "    output_error:        " << dropped_output_error << '\n';
  oss << "    shutdown_evicted:    " << dropped_shutdown << '\n';
  oss << "  accounting_ok:         " << (ok ? "true" : "false")
      << " (produced == processed + dropped_total)\n";

  oss << "Buffer Pool:\n";
  oss << "  capacity:              " << pool_capacity << '\n';
  oss << "  in_use_at_shutdown:    " << pool_in_use_at_shutdown << '\n';

  oss << "Capture:\n";
  oss << "  errors:                " << capture_errors << '\n';
  oss << "  retries:               " << capture_retries << '\n';

  const std::uint64_t rss_start_kb = rss_start_bytes / 1024u;
  const std::uint64_t rss_end_kb = rss_end_bytes / 1024u;
  const std::int64_t rss_delta_kb =
      static_cast<std::int64_t>(rss_end_kb) - static_cast<std::int64_t>(rss_start_kb);
  oss << "Memory (RSS):\n";
  oss << "  start_kb:              " << rss_start_kb << '\n';
  oss << "  end_kb:                " << rss_end_kb << '\n';
  oss << "  delta_kb:              " << rss_delta_kb << '\n';

  oss << "Queues:\n";
  format_queue_line(oss, "q1_cap_to_infer", q1);
  format_queue_line(oss, "q2_infer_to_out", q2);
  format_queue_line(oss, "q_log_writer", log_queue);

  const double ocr_ratio =
      frames_processed > 0
          ? static_cast<double>(ocr_calls) / static_cast<double>(frames_processed)
          : 0.0;
  oss << "ALPR & Tracking:\n";
  oss << "  ocr_calls:             " << ocr_calls << '\n';
  oss << std::fixed << std::setprecision(4);
  oss << "  ocr_calls_per_frame:   " << ocr_ratio << '\n';
  oss << "  tracks_created:        " << tracks_created << '\n';
  oss << "  tracks_confirmed:      " << tracks_confirmed << '\n';
  oss << "  tracks_expired:        " << tracks_expired << '\n';
  oss << "  tracks_dropped_cap:    " << tracks_dropped_capacity << '\n';
  oss << "Log Writer:\n";
  oss << "  records_written:       " << log_records_written << '\n';
  oss << "  records_dropped:       " << log_queue.counters.dropped << '\n';
  oss << "  write_errors:          " << log_write_errors << '\n';
  oss << "Process Timing:\n";
  oss << "  cpu_time_sec:          " << cpu_time_sec << '\n';
  oss << "  wall_time_sec:         " << wall_time_sec << '\n';

  oss << "Latency (us, steady_clock):\n";
  oss << std::fixed << std::setprecision(1);
  format_latency_line(oss, "stage1_capture", stage1_capture.summarize());
  format_latency_line(oss, "stage2_inference", stage2_inference.summarize());
  format_latency_line(oss, "stage3_output", stage3_output.summarize());
  format_latency_line(oss, "end_to_end", end_to_end.summarize());
  oss << "==========================================\n";
  return oss.str();
}

}  // namespace edgealpr::core

#include <gtest/gtest.h>

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <string>

#include "edgealpr/core/metrics.hpp"

#if defined(EDGEALPR_ENABLE_ALLOC_TRAP) && !defined(__SANITIZE_ADDRESS__) && \
    !defined(__SANITIZE_THREAD__)
#define EDGEALPR_ACTIVE_ALLOC_TRAP 1
#endif

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
namespace {
std::atomic<bool> g_trap_allocs{false};
std::atomic<std::uint64_t> g_hot_allocs{0};
}  // namespace

void* operator new(std::size_t size) {
  if (g_trap_allocs.load(std::memory_order_relaxed)) {
    g_hot_allocs.fetch_add(1, std::memory_order_relaxed);
  }
  void* ptr = std::malloc(size);
  if (ptr == nullptr) {
    throw std::bad_alloc();
  }
  return ptr;
}

void operator delete(void* ptr) noexcept {
  std::free(ptr);
}

void operator delete(void* ptr, std::size_t) noexcept {
  std::free(ptr);
}
#endif

namespace edgealpr::core::testing {

TEST(MetricsTest, EmptyHistogramIsSafeAndReturnsZeros) {
  LatencyHistogram hist;
  EXPECT_EQ(hist.count(), 0u);
  EXPECT_EQ(hist.overflow_count(), 0u);

  const auto s = hist.summarize();
  EXPECT_EQ(s.count, 0u);
  EXPECT_FALSE(std::isnan(s.p50_us));
  EXPECT_FALSE(std::isnan(s.p95_us));
  EXPECT_FALSE(std::isnan(s.p99_us));
  EXPECT_DOUBLE_EQ(s.min_us, 0.0);
  EXPECT_DOUBLE_EQ(s.p50_us, 0.0);
  EXPECT_DOUBLE_EQ(s.p95_us, 0.0);
  EXPECT_DOUBLE_EQ(s.p99_us, 0.0);
  EXPECT_DOUBLE_EQ(s.max_us, 0.0);
}

TEST(MetricsTest, RecordNsPerformsZeroHeapAllocations) {
  LatencyHistogram hist;
  hist.record_ns(1000);

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  for (std::int64_t i = 0; i < 200; ++i) {
    hist.record_ns(500 + (i * 10000));
  }
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif
  EXPECT_EQ(hist.count(), 201u);
}

TEST(MetricsTest, ComputesAccuratePercentilesAcrossMicrosecondToSecondRanges) {
  LatencyHistogram hist;
  // Insert 1000 samples: 10 us, 20 us, ..., 10,000 us (10 ms).
  for (int i = 1; i <= 1000; ++i) {
    hist.record_ns(static_cast<std::int64_t>(i) * 10'000);
  }
  // Add a 2-second sample and a >20s overflow sample via a second histogram check.
  const auto s = hist.summarize();
  EXPECT_EQ(s.count, 1000u);
  EXPECT_DOUBLE_EQ(s.min_us, 10.0);
  EXPECT_DOUBLE_EQ(s.max_us, 10'000.0);
  EXPECT_LE(s.min_us, s.p50_us);
  EXPECT_LE(s.p50_us, s.p95_us);
  EXPECT_LE(s.p95_us, s.p99_us);
  EXPECT_LE(s.p99_us, s.max_us);

  // Relative bucket width <= 3.125%, so percentiles should match within 5%.
  EXPECT_NEAR(s.p50_us, 5000.0, 250.0);
  EXPECT_NEAR(s.p95_us, 9500.0, 475.0);
  EXPECT_NEAR(s.p99_us, 9900.0, 495.0);

  LatencyHistogram overflow_hist;
  overflow_hist.record_ns(2'000'000'000LL);   // 2 s
  overflow_hist.record_ns(20'000'000'000LL);  // 20 s (overflow bucket)
  EXPECT_EQ(overflow_hist.overflow_count(), 1u);
  const auto os = overflow_hist.summarize();
  EXPECT_DOUBLE_EQ(os.max_us, 20'000'000.0);
}

TEST(MetricsTest, ShutdownReportFormattingAndAccountingInvariant) {
  PipelineMetrics m{};
  m.frames_produced = 100;
  m.frames_processed = 92;
  m.dropped_pool_exhausted = 1;
  m.dropped_q1_overflow = 3;
  m.dropped_infer_error = 1;
  m.dropped_q2_overflow = 2;
  m.dropped_output_error = 0;
  m.dropped_shutdown = 1;
  m.pool_capacity = 16;
  m.pool_in_use_at_shutdown = 0;
  m.capture_errors = 2;
  m.capture_retries = 3;
  m.rss_start_bytes = 20u * 1024u * 1024u;
  m.rss_end_bytes = 21u * 1024u * 1024u;
  m.q1 = QueueSnapshot{{99, 95, 3}, 0, 4, 4};
  m.q2 = QueueSnapshot{{94, 92, 2}, 0, 3, 4};
  m.stage1_capture.record_ns(15'000);
  m.stage2_inference.record_ns(25'000);
  m.stage3_output.record_ns(35'000);
  m.end_to_end.record_ns(80'000);

  EXPECT_EQ(m.total_dropped(), 8u);
  EXPECT_TRUE(m.accounting_ok());

  const std::string report = m.format_shutdown_report();
  EXPECT_NE(report.find("produced:              100"), std::string::npos);
  EXPECT_NE(report.find("processed:             92"), std::string::npos);
  EXPECT_NE(report.find("dropped_total:         8"), std::string::npos);
  EXPECT_NE(report.find("accounting_ok:         true"), std::string::npos);
  EXPECT_NE(report.find("in_use_at_shutdown:    0"), std::string::npos);
  EXPECT_NE(report.find("Capture:"), std::string::npos);
  EXPECT_NE(report.find("errors:                2"), std::string::npos);
  EXPECT_NE(report.find("retries:               3"), std::string::npos);
  EXPECT_NE(report.find("Memory (RSS):"), std::string::npos);
  EXPECT_NE(report.find("start_kb:              20480"), std::string::npos);
  EXPECT_NE(report.find("end_kb:                21504"), std::string::npos);
  EXPECT_NE(report.find("delta_kb:              1024"), std::string::npos);
  EXPECT_NE(report.find("q1_cap_to_infer:"), std::string::npos);
  EXPECT_NE(report.find("q2_infer_to_out:"), std::string::npos);
  EXPECT_NE(report.find("stage1_capture:"), std::string::npos);
  EXPECT_NE(report.find("p50="), std::string::npos);
  EXPECT_NE(report.find("p95="), std::string::npos);
  EXPECT_NE(report.find("p99="), std::string::npos);
  EXPECT_NE(report.find("stage2_inference:"), std::string::npos);
  EXPECT_NE(report.find("stage3_output:"), std::string::npos);
  EXPECT_NE(report.find("end_to_end:"), std::string::npos);
}

}  // namespace edgealpr::core::testing

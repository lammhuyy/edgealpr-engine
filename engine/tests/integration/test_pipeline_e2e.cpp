#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <new>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>
#include <unistd.h>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/signal_handler.hpp"
#include "edgealpr/io/synthetic_source.hpp"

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

namespace edgealpr::integration::testing {

namespace {

// Observer wrapper around JsonlWriter to inspect zero-copy handle pointers and seq_nos
// while delegating actual formatting and writing to JsonlWriter (zero hot-path allocs).
class ObservingJsonlSink final : public core::IResultSink {
 public:
  explicit ObservingJsonlSink(std::FILE* stream) : writer_(stream) {
    observed_seqs_.reserve(256);
    observed_ptrs_.reserve(256);
  }

  bool write_result(const pipeline::DetectionResult& result,
                    const std::string& model_package_version,
                    const std::string& backend_name) noexcept override {
    if (observed_seqs_.size() < observed_seqs_.capacity()) {
      observed_seqs_.push_back(result.seq_no);
      observed_ptrs_.push_back(result.frame.data);
    }
    return writer_.write_result(result, model_package_version, backend_name);
  }

  void flush() noexcept override { writer_.flush(); }

  const std::vector<std::uint64_t>& observed_seqs() const noexcept { return observed_seqs_; }
  const std::vector<const std::uint8_t*>& observed_ptrs() const noexcept { return observed_ptrs_; }
  std::uint64_t records_written() const noexcept { return writer_.records_written(); }

 private:
  io::JsonlWriter writer_;
  std::vector<std::uint64_t> observed_seqs_{};
  std::vector<const std::uint8_t*> observed_ptrs_{};
};

// Recording source wrapper verifying every produced frame's buffer pointer matches what Stage 3 receives.
class ObservingSource final : public core::IFrameSource {
 public:
  ObservingSource(std::uint32_t width,
                  std::uint32_t height,
                  double fps,
                  pipeline::PixelFormat format)
      : inner_(width, height, fps, format) {
    produced_ptrs_.reserve(256);
    produced_ts_.reserve(256);
  }

  core::FrameProduceStatus produce(core::FrameBufferPool& pool,
                                   const std::atomic<bool>& stop_requested,
                                   pipeline::Frame& out_frame) noexcept override {
    const auto status = inner_.produce(pool, stop_requested, out_frame);
    if (status == core::FrameProduceStatus::kProduced &&
        produced_ptrs_.size() < produced_ptrs_.capacity()) {
      produced_ptrs_.push_back(out_frame.buffer.data);
      produced_ts_.push_back(out_frame.capture_ts_monotonic_ns);
    }
    return status;
  }

  void notify_stop() noexcept override { inner_.notify_stop(); }

  const std::vector<const std::uint8_t*>& produced_ptrs() const noexcept { return produced_ptrs_; }
  const std::vector<std::int64_t>& produced_ts() const noexcept { return produced_ts_; }

 private:
  io::SyntheticFrameSource inner_;
  std::vector<const std::uint8_t*> produced_ptrs_{};
  std::vector<std::int64_t> produced_ts_{};
};

}  // namespace

TEST(PipelineE2ETest, RunsEndToEndWithZeroCopyAndExactAccounting) {
  core::PipelineOptions opts{};
  opts.width = 64;
  opts.height = 48;
  opts.fps = 60.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 16;
  opts.q1_capacity = 4;
  opts.q2_capacity = 4;
  opts.model_package_version = "0.1.0";
  opts.backend_name = "fake";

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{10.0f, 12.0f, 50.0f, 36.0f}, 0.93f, 1u, "51A-12345"}},
      {backends::CannedDetection{
          pipeline::BoundingBox{15.0f, 14.0f, 55.0f, 40.0f}, 0.89f, 2u, "30F-54321"}},
  };
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<ObservingSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<ObservingJsonlSink>(tmp);

  const auto* source_ptr = source.get();
  const auto* sink_ptr = sink.get();

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(350));
  pipeline.stop();

  const auto snap = pipeline.snapshot();
  EXPECT_GE(snap.frames_produced, 10u);
  EXPECT_GE(snap.frames_processed, 10u);
  EXPECT_TRUE(snap.accounting_ok());
  EXPECT_EQ(snap.pool_in_use, 0u);
  EXPECT_EQ(snap.result_pool_in_use, 0u);

  // Verify monotonic sequence numbers and zero-copy buffer pointer identity.
  const auto& seqs = source_ptr->produced_ts();
  for (std::size_t i = 1; i < seqs.size(); ++i) {
    EXPECT_GE(seqs[i], seqs[i - 1]);
  }
  const auto& out_seqs = sink_ptr->observed_seqs();
  const auto& out_ptrs = sink_ptr->observed_ptrs();
  const auto& in_ptrs = source_ptr->produced_ptrs();
  ASSERT_FALSE(out_seqs.empty());
  for (std::size_t i = 0; i < out_seqs.size(); ++i) {
    const std::uint64_t seq = out_seqs[i];
    if (i > 0) {
      EXPECT_GT(seq, out_seqs[i - 1]);
    }
    if (seq < in_ptrs.size()) {
      EXPECT_EQ(out_ptrs[i], in_ptrs[seq]);
    }
  }

  // Verify every emitted line on the JSONL stream is valid compact Contract D JSON.
  std::fflush(tmp);
  std::rewind(tmp);
  std::size_t line_count = 0;
  char line_buf[4096];
  while (std::fgets(line_buf, sizeof(line_buf), tmp) != nullptr) {
    const auto j = nlohmann::json::parse(line_buf);
    EXPECT_EQ(j.at("backend_name").get<std::string>(), "fake");
    EXPECT_EQ(j.at("model_package_version").get<std::string>(), "0.1.0");
    ++line_count;
  }
  std::fclose(tmp);
  EXPECT_EQ(line_count, sink_ptr->records_written());
  EXPECT_EQ(line_count, snap.frames_processed);
}

TEST(PipelineE2ETest, ZeroDetectionFramesStillCountAsProcessedAndReleaseHandles) {
  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 60.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 12;
  opts.q1_capacity = 4;
  opts.q2_capacity = 4;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {{}};  // Zero detections on every frame.
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<ObservingJsonlSink>(tmp);
  const auto* sink_ptr = sink.get();

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  pipeline.stop();

  const auto snap = pipeline.snapshot();
  EXPECT_GE(snap.frames_processed, 5u);
  EXPECT_EQ(sink_ptr->records_written(), 0u);
  EXPECT_TRUE(snap.accounting_ok());
  EXPECT_EQ(snap.pool_in_use, 0u);
  EXPECT_EQ(snap.result_pool_in_use, 0u);
  std::fclose(tmp);
}

TEST(PipelineE2ETest, SteadyStatePipelinePerformsZeroHeapAllocations) {
  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 60.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 16;
  opts.q1_capacity = 4;
  opts.q2_capacity = 4;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{2.0f, 3.0f, 20.0f, 15.0f}, 0.91f, 1u, "51A-00001"}}};
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<io::JsonlWriter>(tmp);

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  // Allow startup and initial warm frames to flow before arming trap.
  std::this_thread::sleep_for(std::chrono::milliseconds(100));

#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_hot_allocs.store(0, std::memory_order_relaxed);
  g_trap_allocs.store(true, std::memory_order_release);
#endif
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
#ifdef EDGEALPR_ACTIVE_ALLOC_TRAP
  g_trap_allocs.store(false, std::memory_order_release);
  EXPECT_EQ(g_hot_allocs.load(std::memory_order_relaxed), 0u);
#endif

  pipeline.stop();
  const auto snap = pipeline.snapshot();
  EXPECT_GE(snap.frames_processed, 8u);
  EXPECT_TRUE(snap.accounting_ok());
  EXPECT_EQ(snap.pool_in_use, 0u);
  EXPECT_EQ(snap.result_pool_in_use, 0u);
  std::fclose(tmp);
}

TEST(PipelineE2ETest, ImmediateSigintBeforeFirstFrameShutsDownCleanly) {
  io::SignalHandler signal_handler;

  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 30.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 12;
  opts.q1_capacity = 4;
  opts.q2_capacity = 4;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{1.0f, 1.0f, 10.0f, 10.0f}, 0.9f, 1u, "51A-11111"}}};
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(
          opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<io::JsonlWriter>(tmp);

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));

  // Send SIGINT immediately before starting/producing frames.
  ASSERT_EQ(::kill(::getpid(), SIGINT), 0);
  EXPECT_EQ(signal_handler.wait_for_sigint(std::chrono::milliseconds(1000)),
            io::SignalWaitResult::kSignaled);

  pipeline.start();
  const auto t0 = std::chrono::steady_clock::now();
  pipeline.stop();
  const auto elapsed = std::chrono::steady_clock::now() - t0;

  EXPECT_LT(elapsed, std::chrono::seconds(5));
  const auto metrics = pipeline.collect_metrics();
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_EQ(pipeline.snapshot().result_pool_in_use, 0u);
  const auto s1 = metrics.stage1_capture.summarize();
  EXPECT_GE(s1.p50_us, 0.0);
  std::fclose(tmp);
}

TEST(PipelineE2ETest, RepeatedSigintUnderLoadShutsDownWithinBoundWithMetrics) {
  io::SignalHandler signal_handler;

  core::PipelineOptions opts{};
  opts.width = 64;
  opts.height = 48;
  opts.fps = 60.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 16;
  opts.q1_capacity = 4;
  opts.q2_capacity = 4;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{5.0f, 5.0f, 40.0f, 30.0f}, 0.94f, 1u, "51A-22222"}}};
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(
          opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<io::JsonlWriter>(tmp);

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();

  std::thread killer([&]() {
    std::this_thread::sleep_for(std::chrono::milliseconds(250));
    ::kill(::getpid(), SIGINT);
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
    ::kill(::getpid(), SIGINT);
    ::kill(::getpid(), SIGINT);
  });

  EXPECT_EQ(signal_handler.wait_for_sigint(std::chrono::milliseconds(3000)),
            io::SignalWaitResult::kSignaled);
  const auto stop_start = std::chrono::steady_clock::now();
  pipeline.stop();
  const auto stop_elapsed = std::chrono::steady_clock::now() - stop_start;
  killer.join();

  EXPECT_LT(stop_elapsed, std::chrono::seconds(5));
  const auto metrics = pipeline.collect_metrics();
  EXPECT_GE(metrics.frames_produced, 10u);
  EXPECT_GE(metrics.frames_processed, 8u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_EQ(pipeline.snapshot().result_pool_in_use, 0u);

  EXPECT_GT(metrics.stage1_capture.count(), 0u);
  EXPECT_GT(metrics.stage2_inference.count(), 0u);
  EXPECT_GT(metrics.stage3_output.count(), 0u);
  EXPECT_GT(metrics.end_to_end.count(), 0u);
  std::fclose(tmp);
}

TEST(PipelineE2ETest, LowFpsPipelineStopsImmediatelyWithoutWaitingForFramePeriod) {
  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 0.1;  // 10-second frame period; shutdown must not wait for next frame.
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 12;
  opts.q1_capacity = 4;
  opts.q2_capacity = 4;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{1.0f, 1.0f, 10.0f, 10.0f}, 0.9f, 1u, "51A-11111"}}};
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(
          opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<io::JsonlWriter>(tmp);

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(50));

  const auto stop_start = std::chrono::steady_clock::now();
  pipeline.stop();
  const auto elapsed = std::chrono::steady_clock::now() - stop_start;

  EXPECT_LT(elapsed, std::chrono::seconds(2));
  const auto metrics = pipeline.collect_metrics();
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_EQ(pipeline.snapshot().result_pool_in_use, 0u);
  std::fclose(tmp);
}

}  // namespace edgealpr::integration::testing

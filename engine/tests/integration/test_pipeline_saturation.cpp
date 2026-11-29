#include <gtest/gtest.h>

#include <chrono>
#include <cstdio>
#include <memory>
#include <thread>
#include <vector>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/synthetic_source.hpp"

namespace edgealpr::integration::testing {

namespace {

class SequenceCapturingSink final : public core::IResultSink {
 public:
  explicit SequenceCapturingSink(std::FILE* stream) : writer_(stream) {
    seqs_.reserve(512);
  }

  bool write_result(const pipeline::DetectionResult& result,
                    const std::string& model_package_version,
                    const std::string& backend_name) noexcept override {
    if (seqs_.size() < seqs_.capacity()) {
      seqs_.push_back(result.seq_no);
    }
    return writer_.write_result(result, model_package_version, backend_name);
  }

  void flush() noexcept override { writer_.flush(); }

  const std::vector<std::uint64_t>& seqs() const noexcept { return seqs_; }

 private:
  io::JsonlWriter writer_;
  std::vector<std::uint64_t> seqs_{};
};

}  // namespace

TEST(PipelineSaturationTest, SlowStage2CausesNonBlockingQ1DropOldestMatchingSeqGaps) {
  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 30.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 12;
  opts.q1_capacity = 2;
  opts.q2_capacity = 2;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{1.0f, 1.0f, 10.0f, 10.0f}, 0.9f, 1u, "51A-11111"}}};
  backend_cfg.simulated_latency = std::chrono::milliseconds(80);  // > 2x 33.3ms frame period.
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<SequenceCapturingSink>(tmp);
  const auto* sink_ptr = sink.get();

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(550));
  pipeline.stop();

  const auto snap = pipeline.snapshot();
  // At 30 fps over ~550 ms, T1 should produce ~16 frames without blocking on 80 ms Stage 2.
  EXPECT_GE(snap.frames_produced, 12u);
  EXPECT_LE(snap.q1.peak_depth, opts.q1_capacity);
  EXPECT_GT(snap.dropped_q1_overflow, 0u);
  EXPECT_TRUE(snap.accounting_ok());
  EXPECT_EQ(snap.pool_in_use, 0u);
  EXPECT_EQ(snap.result_pool_in_use, 0u);

  // Verify observed gaps match total dropped frames when accounting for trailing shutdown drops.
  const auto& seqs = sink_ptr->seqs();
  ASSERT_GE(seqs.size(), 2u);
  std::uint64_t internal_gaps = seqs.front();
  for (std::size_t i = 1; i < seqs.size(); ++i) {
    EXPECT_GT(seqs[i], seqs[i - 1]);
    internal_gaps += (seqs[i] - seqs[i - 1] - 1u);
  }
  const std::uint64_t trailing_unseen = (snap.frames_produced - 1u) - seqs.back();
  EXPECT_EQ(internal_gaps + trailing_unseen, snap.total_dropped());
  std::fclose(tmp);
}

TEST(PipelineSaturationTest, SlowStage3CausesQ2DropOldestAndFullPoolReclamation) {
  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 60.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 16;
  opts.q1_capacity = 4;
  opts.q2_capacity = 2;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{1.0f, 1.0f, 10.0f, 10.0f}, 0.9f, 2u, "30F-22222"}}};
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<io::JsonlWriter>(tmp);
  sink->set_simulated_delay(std::chrono::milliseconds(50));

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(450));
  pipeline.stop();

  const auto snap = pipeline.snapshot();
  EXPECT_GE(snap.frames_produced, 15u);
  EXPECT_LE(snap.q2.peak_depth, opts.q2_capacity);
  EXPECT_GT(snap.dropped_q2_overflow, 0u);
  EXPECT_TRUE(snap.accounting_ok());
  EXPECT_EQ(snap.pool_in_use, 0u);
  EXPECT_EQ(snap.result_pool_in_use, 0u);
  std::fclose(tmp);
}

TEST(PipelineSaturationTest, BackendFaultInjectionDropsCleanlyWithExactAccounting) {
  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 60.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 20;
  opts.q1_capacity = 8;
  opts.q2_capacity = 8;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{2.0f, 2.0f, 12.0f, 12.0f}, 0.92f, 3u, "43A-33333"}}};
  backend_cfg.fault_rules = {
      backends::FaultRule{1u, inference::Status::Error(inference::StatusCode::kBackendError, "err1")},
      backends::FaultRule{3u, inference::Status::Error(inference::StatusCode::kBackendError, "err3")},
      backends::FaultRule{5u, inference::Status::Error(inference::StatusCode::kBackendError, "err5")},
  };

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
  std::this_thread::sleep_for(std::chrono::milliseconds(300));
  pipeline.stop();

  const auto snap = pipeline.snapshot();
  EXPECT_EQ(snap.dropped_infer_error, 3u);
  EXPECT_GE(snap.frames_processed, 5u);
  EXPECT_TRUE(snap.accounting_ok());
  EXPECT_EQ(snap.pool_in_use, 0u);
  EXPECT_EQ(snap.result_pool_in_use, 0u);
  std::fclose(tmp);
}

TEST(PipelineSaturationTest, Stage3WriteFailureDegradesGracefullyWithoutLeaks) {
  core::PipelineOptions opts{};
  opts.width = 32;
  opts.height = 32;
  opts.fps = 60.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 12;
  opts.q1_capacity = 4;
  opts.q2_capacity = 4;

  backends::FakeBackendConfig backend_cfg{};
  backend_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{2.0f, 2.0f, 12.0f, 12.0f}, 0.92f, 4u, "51A-44444"}}};
  auto backend = std::make_unique<backends::FakeBackend>(std::move(backend_cfg));
  ASSERT_TRUE(backend->load(
      backends::make_default_model_spec(opts.width, opts.height, 3, inference::Precision::kFp32, inference::DataType::kUInt8))
                  .ok());

  std::FILE* tmp = std::tmpfile();
  ASSERT_NE(tmp, nullptr);

  auto source = std::make_unique<io::SyntheticFrameSource>(
      opts.width, opts.height, opts.fps, opts.pixel_format);
  auto sink = std::make_unique<io::JsonlWriter>(tmp);
  sink->set_inject_write_error(true);

  core::Pipeline pipeline(opts, std::move(source), std::move(backend), std::move(sink));
  pipeline.start();
  std::this_thread::sleep_for(std::chrono::milliseconds(250));
  pipeline.stop();

  const auto snap = pipeline.snapshot();
  EXPECT_GT(snap.dropped_output_error, 0u);
  EXPECT_EQ(snap.frames_processed, 0u);
  EXPECT_TRUE(snap.accounting_ok());
  EXPECT_EQ(snap.pool_in_use, 0u);
  EXPECT_EQ(snap.result_pool_in_use, 0u);
  std::fclose(tmp);
}

}  // namespace edgealpr::integration::testing

#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <future>
#include <memory>
#include <string>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/capture/gst_file_source.hpp"
#include "edgealpr/capture/source_factory.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/config.hpp"
#include "edgealpr/io/jsonl_writer.hpp"

#ifdef EDGEALPR_HAS_ONNXRUNTIME
#include "edgealpr/backends/onnxruntime_backend.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"
#endif

namespace edgealpr::integration::testing {

namespace {

io::CaptureConfig make_clip_config(io::PlaybackMode mode, bool loop) {
  io::CaptureConfig cfg{};
  cfg.source_type = io::CaptureSourceType::kFile;
  cfg.source = "file";
  cfg.file_path = std::string(EDGEALPR_SOURCE_DIR) + "/tests/fixtures/tiny_test_clip.mkv";
  cfg.playback_mode = mode;
  cfg.loop = loop;
  cfg.width = 160u;
  cfg.height = 120u;
  cfg.fps = 15.0;
  cfg.pixel_format = pipeline::PixelFormat::kBGR8;
  cfg.buffer_pool_size = 16u;
  return cfg;
}

}  // namespace

TEST(GstFileSourceIntegrationTest, NativeModeNonLoopingDrainsCleanlyAtEof) {
  auto src = std::make_unique<capture::GStreamerFileSource>(
      make_clip_config(io::PlaybackMode::kNative, false));
  std::string err;
  ASSERT_TRUE(src->open(&err)) << err;

  backends::FakeBackendConfig be_cfg{};
  be_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{20.0f, 20.0f, 80.0f, 50.0f},
          0.95f,
          1u,
          "51A-12345",
      }},
  };
  auto backend = std::make_unique<backends::FakeBackend>(std::move(be_cfg));
  ASSERT_TRUE(backend->load(backends::make_default_model_spec(
                                160u, 120u, 3u, inference::Precision::kFp32,
                                inference::DataType::kUInt8))
                  .ok());

  const std::string log_path = "/tmp/edgealpr_test_gst_file_native.jsonl";
  std::remove(log_path.c_str());
  auto sink = std::make_unique<io::JsonlWriter>(log_path);

  std::promise<void> eos_promise;
  auto eos_future = eos_promise.get_future();

  core::PipelineOptions opts{};
  opts.width = 160u;
  opts.height = 120u;
  opts.fps = 15.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 16u;
  opts.q1_capacity = 4u;
  opts.q2_capacity = 4u;
  opts.pin_threads = false;
  opts.backend_name = "fake";
  opts.on_capture_eos = [&eos_promise]() { eos_promise.set_value(); };

  core::Pipeline pipeline(opts, std::move(src), std::move(backend), std::move(sink));
  pipeline.start();

  ASSERT_EQ(eos_future.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  pipeline.stop();
  const auto metrics = pipeline.collect_metrics();
  std::remove(log_path.c_str());

  EXPECT_EQ(metrics.frames_produced, 15u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_EQ(metrics.capture_errors, 0u);
}

TEST(GstFileSourceIntegrationTest, MaxSpeedLoopingProducesContinuousSeqNoAndStopsCleanly) {
  capture::GStreamerFileSource src(make_clip_config(io::PlaybackMode::kMaxSpeed, true));
  std::string err;
  ASSERT_TRUE(src.open(&err)) << err;

  core::FrameBufferPool pool(8, 160u, 120u, pipeline::PixelFormat::kBGR8);
  std::atomic<bool> stop{false};

  std::uint64_t expected_seq = 0;
  std::int64_t prev_ts = 0;
  for (int i = 0; i < 40; ++i) {
    pipeline::Frame frame{};
    ASSERT_EQ(src.produce(pool, stop, frame), core::FrameProduceStatus::kProduced);
    EXPECT_EQ(frame.seq_no, expected_seq++);
    EXPECT_GE(frame.capture_ts_monotonic_ns, prev_ts);
    prev_ts = frame.capture_ts_monotonic_ns;
    EXPECT_TRUE(pool.release(frame.buffer));
  }

  stop.store(true, std::memory_order_release);
  src.notify_stop();
  src.close();
  EXPECT_EQ(pool.in_use_count(), 0u);
}

#ifdef EDGEALPR_HAS_ONNXRUNTIME
TEST(GstFileSourceIntegrationTest, FileSourceRunsThroughOnnxRuntimeInferenceStage) {
  const char* env_dir = std::getenv("EDGEALPR_GOLDEN_FIXTURE_DIR");
  std::string pkg_dir;
  if (env_dir != nullptr && env_dir[0] != '\0') {
    pkg_dir = env_dir;
  } else {
#ifdef EDGEALPR_GOLDEN_FIXTURE_DIR
    pkg_dir = EDGEALPR_GOLDEN_FIXTURE_DIR;
#endif
  }
  if (pkg_dir.empty()) {
    GTEST_SKIP() << "EDGEALPR_GOLDEN_FIXTURE_DIR not set";
  }

  const auto pkg_res = model_package::load_model_package(pkg_dir, true);
  if (!pkg_res.ok() || !pkg_res.package.has_value()) {
    GTEST_SKIP() << "Golden package unavailable: " << pkg_res.status.message;
  }
  const auto& pkg = *pkg_res.package;
  const auto* det_entry = model_package::find_model_entry(
      pkg, model_package::ModelRole::kDetector, inference::Precision::kFp32);
  const auto* ocr_entry = model_package::find_model_entry(
      pkg, model_package::ModelRole::kOcr, inference::Precision::kFp32);
  ASSERT_NE(det_entry, nullptr);
  ASSERT_NE(ocr_entry, nullptr);

  backends::OnnxRuntimeBackendConfig ort_cfg{};
  ort_cfg.intra_op_threads = 1;
  auto det_be = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
  ASSERT_TRUE(det_be->load(model_package::to_model_spec(*det_entry)).ok());
  auto ocr_be = std::make_unique<backends::OnnxRuntimeBackend>(ort_cfg);
  ASSERT_TRUE(ocr_be->load(model_package::to_model_spec(*ocr_entry)).ok());

  auto stage = std::make_unique<vision::AlprInferenceStage>();
  vision::AlprInferenceStageConfig stage_cfg{};
  stage_cfg.max_src_width = 160u;
  stage_cfg.max_src_height = 120u;
  stage_cfg.ocr_conf_threshold = 0.0f;
  std::string stage_err;
  ASSERT_TRUE(stage->initialize(
      *det_entry, std::move(det_be), *ocr_entry, std::move(ocr_be), stage_cfg, &stage_err))
      << stage_err;

  auto src = std::make_unique<capture::GStreamerFileSource>(
      make_clip_config(io::PlaybackMode::kMaxSpeed, false));
  std::string err;
  ASSERT_TRUE(src->open(&err)) << err;

  const std::string log_path = "/tmp/edgealpr_test_gst_file_ort.jsonl";
  std::remove(log_path.c_str());
  auto sink = std::make_unique<io::JsonlWriter>(log_path);

  std::promise<void> eos_promise;
  auto eos_future = eos_promise.get_future();

  core::PipelineOptions opts{};
  opts.width = 160u;
  opts.height = 120u;
  opts.fps = 15.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 16u;
  opts.q1_capacity = 4u;
  opts.q2_capacity = 4u;
  opts.pin_threads = false;
  opts.model_package_version = pkg.manifest.package_version;
  opts.backend_name = "onnxruntime";
  opts.on_capture_eos = [&eos_promise]() { eos_promise.set_value(); };

  core::Pipeline pipeline(opts, std::move(src), std::move(stage), std::move(sink));
  pipeline.start();
  ASSERT_EQ(eos_future.wait_for(std::chrono::seconds(15)), std::future_status::ready);
  pipeline.stop();
  const auto metrics = pipeline.collect_metrics();
  std::remove(log_path.c_str());

  EXPECT_EQ(metrics.frames_produced, 15u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
}
#endif

}  // namespace edgealpr::integration::testing

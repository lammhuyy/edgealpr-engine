#include <gtest/gtest.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <future>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include <nlohmann/json.hpp>

#include "edgealpr/backends/fake_backend.hpp"
#include "edgealpr/capture/gst_file_source.hpp"
#include "edgealpr/capture/source_factory.hpp"
#include "edgealpr/core/pipeline.hpp"
#include "edgealpr/io/config.hpp"
#include "edgealpr/io/jsonl_writer.hpp"
#include "edgealpr/io/log_writer/async_log_writer.hpp"
#include "../unit/log_record_schema_validator.hpp"

#ifdef EDGEALPR_HAS_ONNXRUNTIME
#include "edgealpr/backends/onnxruntime_backend.hpp"
#include "edgealpr/model_package/package_loader.hpp"
#include "edgealpr/vision/alpr_inference_stage.hpp"
#endif

namespace edgealpr::integration::testing {

namespace {

io::CaptureConfig make_clip_config(io::PlaybackMode mode,
                                   bool loop,
                                   std::uint32_t width = 160u,
                                   std::uint32_t height = 120u,
                                   pipeline::PixelFormat fmt = pipeline::PixelFormat::kBGR8,
                                   std::uint32_t pool_size = 16u) {
  io::CaptureConfig cfg{};
  cfg.source_type = io::CaptureSourceType::kFile;
  cfg.source = "file";
  cfg.file_path = std::string(EDGEALPR_SOURCE_DIR) + "/tests/fixtures/tiny_test_clip.mkv";
  cfg.playback_mode = mode;
  cfg.loop = loop;
  cfg.width = width;
  cfg.height = height;
  cfg.fps = 15.0;
  cfg.pixel_format = fmt;
  cfg.buffer_pool_size = pool_size;
  return cfg;
}

io::RuntimeConfig make_runtime_config(const io::CaptureConfig& cap) {
  io::RuntimeConfig cfg{};
  cfg.capture = cap;
  return cfg;
}

std::vector<std::string> read_lines(const std::string& path) {
  std::ifstream ifs(path);
  std::vector<std::string> lines;
  std::string line;
  while (std::getline(ifs, line)) {
    if (!line.empty()) {
      lines.push_back(line);
    }
  }
  return lines;
}

}  // namespace

TEST(GstFileSourceIntegrationTest, NativeModeNonLoopingDrainsCleanlyAtEof) {
  auto src_res = capture::create_frame_source(
      make_runtime_config(make_clip_config(io::PlaybackMode::kNative, false)));
  ASSERT_TRUE(src_res.ok) << src_res.error;
  ASSERT_NE(src_res.source, nullptr);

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
  opts.buffer_pool_size = 24u;
  opts.q1_capacity = 16u;
  opts.q2_capacity = 4u;
  opts.pin_threads = false;
  opts.backend_name = "fake";
  opts.on_capture_eos = [&eos_promise]() { eos_promise.set_value(); };

  core::Pipeline pipeline(opts, std::move(src_res.source), std::move(backend), std::move(sink));
  pipeline.start();

  ASSERT_EQ(eos_future.wait_for(std::chrono::seconds(10)), std::future_status::ready);
  pipeline.stop();
  const auto metrics = pipeline.collect_metrics();
  const auto lines = read_lines(log_path);
  std::remove(log_path.c_str());

  EXPECT_EQ(metrics.frames_produced, 15u);
  EXPECT_EQ(metrics.frames_processed, 15u);
  EXPECT_EQ(metrics.dropped_shutdown, 0u);
  EXPECT_EQ(metrics.total_dropped(), 0u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_EQ(metrics.capture_errors, 0u);
  ASSERT_EQ(lines.size(), 15u);
  for (const auto& line : lines) {
    EXPECT_NE(line.find("51A-12345"), std::string::npos);
  }
}

TEST(GstFileSourceIntegrationTest, MaxSpeedSaturationAndMidPlaybackStopPreservesExactAccounting) {
  auto src_res = capture::create_frame_source(
      make_runtime_config(make_clip_config(io::PlaybackMode::kMaxSpeed, true, 160u, 120u,
                                           pipeline::PixelFormat::kBGR8, 12u)));
  ASSERT_TRUE(src_res.ok) << src_res.error;
  ASSERT_NE(src_res.source, nullptr);

  backends::FakeBackendConfig be_cfg{};
  be_cfg.canned_frames = {
      {backends::CannedDetection{
          pipeline::BoundingBox{10.0f, 10.0f, 60.0f, 40.0f},
          0.90f,
          1u,
          "51A-12345",
      }},
  };
  be_cfg.simulated_latency = std::chrono::milliseconds(40);
  auto backend = std::make_unique<backends::FakeBackend>(std::move(be_cfg));
  ASSERT_TRUE(backend->load(backends::make_default_model_spec(
                                160u, 120u, 3u, inference::Precision::kFp32,
                                inference::DataType::kUInt8))
                  .ok());

  const std::string log_path = "/tmp/edgealpr_test_gst_file_saturation.jsonl";
  std::remove(log_path.c_str());
  auto sink = std::make_unique<io::JsonlWriter>(log_path);

  core::PipelineOptions opts{};
  opts.width = 160u;
  opts.height = 120u;
  opts.fps = 15.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 12u;
  opts.q1_capacity = 2u;
  opts.q2_capacity = 2u;
  opts.pin_threads = false;
  opts.backend_name = "fake";

  core::Pipeline pipeline(opts, std::move(src_res.source), std::move(backend), std::move(sink));
  pipeline.start();

  const auto wait_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
  bool saturated = false;
  while (std::chrono::steady_clock::now() < wait_deadline) {
    const auto snap = pipeline.snapshot();
    if (snap.frames_produced >= 25u && snap.dropped_q1_overflow > 0u &&
        snap.frames_processed >= 2u) {
      saturated = true;
      break;
    }
    std::this_thread::sleep_for(std::chrono::milliseconds(10));
  }

  const auto stop_begin = std::chrono::steady_clock::now();
  pipeline.stop();
  const auto stop_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                           std::chrono::steady_clock::now() - stop_begin)
                           .count();
  const auto metrics = pipeline.collect_metrics();
  std::remove(log_path.c_str());

  EXPECT_TRUE(saturated);
  EXPECT_LT(stop_ms, 5000);
  EXPECT_GE(metrics.frames_produced, 25u);
  EXPECT_GT(metrics.dropped_q1_overflow, 0u);
  EXPECT_GT(metrics.frames_processed, 0u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_EQ(metrics.capture_errors, 0u);
}

TEST(GstFileSourceIntegrationTest, ScalesAndConvertsResolutionAndPixelFormat) {
  struct TargetLayout {
    std::uint32_t width;
    std::uint32_t height;
    pipeline::PixelFormat fmt;
  };
  const TargetLayout targets[] = {
      {320u, 240u, pipeline::PixelFormat::kRGB8},
      {128u, 96u, pipeline::PixelFormat::kNV12},
  };

  for (const auto& t : targets) {
    capture::GStreamerFileSource src(
        make_clip_config(io::PlaybackMode::kMaxSpeed, false, t.width, t.height, t.fmt, 4u));
    core::FrameBufferPool pool(4u, t.width, t.height, t.fmt);
    const std::size_t expected_bytes =
        core::FrameBufferPool::compute_frame_bytes(t.width, t.height, t.fmt);
    std::atomic<bool> stop{false};

    for (std::uint64_t expected_seq = 0; expected_seq < 3u; ++expected_seq) {
      pipeline::Frame frame{};
      ASSERT_EQ(src.produce(pool, stop, frame), core::FrameProduceStatus::kProduced);
      EXPECT_EQ(frame.width, t.width);
      EXPECT_EQ(frame.height, t.height);
      EXPECT_EQ(frame.pixel_format, t.fmt);
      EXPECT_EQ(frame.seq_no, expected_seq);

      bool any_non_zero = false;
      for (std::size_t i = 0; i < expected_bytes; ++i) {
        if (frame.buffer.data[i] != 0u) {
          any_non_zero = true;
          break;
        }
      }
      EXPECT_TRUE(any_non_zero);
      EXPECT_TRUE(pool.release(frame.buffer));
    }

    stop.store(true, std::memory_order_release);
    src.notify_stop();
    src.close();
    EXPECT_EQ(pool.in_use_count(), 0u);
    EXPECT_EQ(src.capture_stats().errors, 0u);
  }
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

  auto src_res = capture::create_frame_source(
      make_runtime_config(make_clip_config(io::PlaybackMode::kMaxSpeed, false, 160u, 120u,
                                           pipeline::PixelFormat::kBGR8, 24u)));
  ASSERT_TRUE(src_res.ok) << src_res.error;
  ASSERT_NE(src_res.source, nullptr);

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
  opts.buffer_pool_size = 24u;
  opts.q1_capacity = 16u;
  opts.q2_capacity = 4u;
  opts.pin_threads = false;
  opts.model_package_version = pkg.manifest.package_version;
  opts.backend_name = "onnxruntime";
  opts.on_capture_eos = [&eos_promise]() { eos_promise.set_value(); };

  core::Pipeline pipeline(opts, std::move(src_res.source), std::move(stage), std::move(sink));
  pipeline.start();
  ASSERT_EQ(eos_future.wait_for(std::chrono::seconds(15)), std::future_status::ready);
  pipeline.stop();
  const auto metrics = pipeline.collect_metrics();
  const auto lines = read_lines(log_path);
  std::remove(log_path.c_str());

  EXPECT_EQ(metrics.frames_produced, 15u);
  EXPECT_EQ(metrics.frames_processed, 15u);
  EXPECT_EQ(metrics.dropped_shutdown, 0u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);
  EXPECT_FALSE(lines.empty());
  for (const auto& line : lines) {
    EXPECT_NE(line.find("\"plate_text\""), std::string::npos);
    EXPECT_NE(line.find("\"confidence\""), std::string::npos);
    EXPECT_NE(line.find("\"bbox\""), std::string::npos);
    EXPECT_NE(line.find("\"backend_name\":\"onnxruntime\""), std::string::npos);
  }
}

TEST(GstFileSourceIntegrationTest, GatedFileSourceDeduplicatesTracksAndProducesSchemaValidJsonl) {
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
  stage_cfg.ocr_conf_threshold = 0.6f;
  stage_cfg.ocr_gating_enabled = true;
  stage_cfg.ocr_max_retries = 3u;
  stage_cfg.tracker = tracker::TrackerConfig{64, 3, 15, 0.3f};
  std::string stage_err;
  ASSERT_TRUE(stage->initialize(
      *det_entry, std::move(det_be), *ocr_entry, std::move(ocr_be), stage_cfg, &stage_err))
      << stage_err;

  auto src_res = capture::create_frame_source(
      make_runtime_config(make_clip_config(io::PlaybackMode::kNative, false)));
  ASSERT_TRUE(src_res.ok) << src_res.error;
  ASSERT_NE(src_res.source, nullptr);

  const std::string log_path = "/tmp/edgealpr_test_gst_file_ort_gated.jsonl";
  std::remove(log_path.c_str());
  io::log_writer::AsyncLogWriterConfig lw_cfg{};
  lw_cfg.file.path = log_path;
  lw_cfg.queue_capacity = 32u;
  lw_cfg.gated_mode = true;
  lw_cfg.pin_thread = false;
  lw_cfg.model_package_version = pkg.manifest.package_version;
  lw_cfg.backend_name = "onnxruntime";
  auto sink = std::make_unique<io::log_writer::AsyncLogWriter>(std::move(lw_cfg));

  std::promise<void> eos_promise;
  auto eos_future = eos_promise.get_future();

  core::PipelineOptions opts{};
  opts.width = 160u;
  opts.height = 120u;
  opts.fps = 15.0;
  opts.pixel_format = pipeline::PixelFormat::kBGR8;
  opts.buffer_pool_size = 24u;
  opts.q1_capacity = 16u;
  opts.q2_capacity = 4u;
  opts.pin_threads = false;
  opts.model_package_version = pkg.manifest.package_version;
  opts.backend_name = "onnxruntime";
  opts.on_capture_eos = [&eos_promise]() { eos_promise.set_value(); };

  core::Pipeline pipeline(opts, std::move(src_res.source), std::move(stage), std::move(sink));
  pipeline.start();
  ASSERT_EQ(eos_future.wait_for(std::chrono::seconds(15)), std::future_status::ready);
  pipeline.stop();
  const auto metrics = pipeline.collect_metrics();
  const auto lines = read_lines(log_path);
  std::remove(log_path.c_str());

  EXPECT_EQ(metrics.frames_produced, 15u);
  EXPECT_EQ(metrics.frames_processed, 15u);
  EXPECT_EQ(metrics.dropped_shutdown, 0u);
  EXPECT_TRUE(metrics.accounting_ok());
  EXPECT_EQ(metrics.pool_in_use_at_shutdown, 0u);

  const auto validator = edgealpr::testing::LogRecordSchemaValidator::load_from_file(
      edgealpr::testing::LogRecordSchemaValidator::default_schema_path(EDGEALPR_SOURCE_DIR));
  std::set<std::uint64_t> seen_track_ids;
  for (const auto& line : lines) {
    std::string err;
    EXPECT_TRUE(validator.validate_line(line, &err)) << err;
    const auto doc = nlohmann::json::parse(line);
    const auto tid = doc.at("track_id").get<std::uint64_t>();
    EXPECT_TRUE(seen_track_ids.insert(tid).second) << "Duplicate track_id emitted: " << tid;
  }
}
#endif

}  // namespace edgealpr::integration::testing

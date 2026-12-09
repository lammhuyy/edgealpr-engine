#include <gtest/gtest.h>

#include <cstdio>
#include <fstream>
#include <string>

#include "edgealpr/io/config.hpp"
#include "log_record_schema_validator.hpp"

namespace edgealpr::io::testing {

namespace {

std::string make_valid_json() {
  return R"({
    "contract_version": "0.1.0",
    "camera": {
      "source": "synthetic",
      "width": 640,
      "height": 480,
      "fps": 30.0,
      "pixel_format": "BGR8",
      "buffer_pool_size": 16
    },
    "backend": {
      "type": "fake",
      "precision": "fp32"
    },
    "thread_cpu_pinning": {
      "capture": 0,
      "detector": 1,
      "logger": 2
    },
    "thresholds": {
      "detector_conf": 0.5,
      "detector_nms_iou": 0.45,
      "ocr_conf": 0.6,
      "min_confirm_frames": 1
    },
    "model_package_path": "fake://0.1.0",
    "logging": {
      "path": "stdout",
      "max_file_size_mb": 10,
      "max_rotated_files": 3,
      "queue_capacity": 4
    },
    "rtsp": {
      "enabled": false
    }
  })";
}

}  // namespace

TEST(ConfigLoaderTest, ParsesValidContractDConfigAndConvertsToPipelineOptions) {
  const auto res = load_runtime_config_from_string(make_valid_json());
  ASSERT_TRUE(res.ok) << res.error;

  EXPECT_EQ(res.config.contract_version, "0.1.0");
  EXPECT_EQ(res.config.camera.source, "synthetic");
  EXPECT_EQ(res.config.camera.width, 640u);
  EXPECT_EQ(res.config.camera.height, 480u);
  EXPECT_DOUBLE_EQ(res.config.camera.fps, 30.0);
  EXPECT_EQ(res.config.camera.pixel_format, pipeline::PixelFormat::kBGR8);
  EXPECT_EQ(res.config.camera.buffer_pool_size, 16u);
  EXPECT_EQ(res.config.backend.type, "fake");
  EXPECT_EQ(res.config.backend.precision, inference::Precision::kFp32);
  EXPECT_EQ(res.config.thread_cpu_pinning.capture_core, 0);
  EXPECT_EQ(res.config.thread_cpu_pinning.inference_core, 1);
  EXPECT_EQ(res.config.thread_cpu_pinning.output_core, 2);
  EXPECT_EQ(res.config.q1_capacity, 4u);
  EXPECT_EQ(res.config.q2_capacity, 4u);
  EXPECT_FALSE(res.config.rtsp.enabled);

  const auto opts = to_pipeline_options(res.config);
  EXPECT_TRUE(opts.pin_threads);
  EXPECT_EQ(opts.capture_core, 0);
  EXPECT_EQ(opts.inference_core, 1);
  EXPECT_EQ(opts.output_core, 2);
  EXPECT_EQ(opts.model_package_version, "0.1.0");
  EXPECT_EQ(opts.backend_name, "fake");
}

TEST(ConfigLoaderTest, AcceptsInferenceKeyFallbackAndFileLoading) {
  std::string json = make_valid_json();
  const auto pos = json.find(R"("detector": 1)");
  ASSERT_NE(pos, std::string::npos);
  json.replace(pos, 13, R"("inference": 3)");

  const std::string path = "/tmp/edgealpr_test_valid_config.json";
  {
    std::ofstream ofs(path);
    ofs << json;
  }
  const auto res = load_runtime_config_from_file(path);
  std::remove(path.c_str());

  ASSERT_TRUE(res.ok) << res.error;
  EXPECT_EQ(res.config.thread_cpu_pinning.inference_core, 3);
}

TEST(ConfigLoaderTest, RejectsMissingFileAndMalformedJson) {
  const auto missing = load_runtime_config_from_file("/tmp/definitely_missing_edgealpr_cfg.json");
  EXPECT_FALSE(missing.ok);
  EXPECT_FALSE(missing.error.empty());

  const auto malformed = load_runtime_config_from_string("{not valid json");
  EXPECT_FALSE(malformed.ok);
  EXPECT_NE(malformed.error.find("Malformed JSON"), std::string::npos);
}

TEST(ConfigLoaderTest, RejectsUnknownFieldsAndBadContractMajorVersion) {
  std::string unknown_root = make_valid_json();
  const auto end_pos = unknown_root.rfind('}');
  unknown_root.insert(end_pos, R"(, "unexpected_key": 123)");
  EXPECT_FALSE(load_runtime_config_from_string(unknown_root).ok);

  std::string bad_major = make_valid_json();
  bad_major.replace(bad_major.find("0.1.0"), 5, "1.0.0");
  const auto major_res = load_runtime_config_from_string(bad_major);
  EXPECT_FALSE(major_res.ok);
  EXPECT_NE(major_res.error.find("major"), std::string::npos);

  std::string bad_semver = make_valid_json();
  bad_semver.replace(bad_semver.find("0.1.0"), 5, "01.0.0");
  EXPECT_FALSE(load_runtime_config_from_string(bad_semver).ok);
}

TEST(ConfigLoaderTest, RejectsInvalidBoundsNegativeCoreAndNonSkeletonOptions) {
  // Negative CPU core ID fails config validation.
  {
    std::string neg_core = make_valid_json();
    neg_core.replace(neg_core.find(R"("capture": 0)"), 12, R"("capture": -1)");
    EXPECT_FALSE(load_runtime_config_from_string(neg_core).ok);
  }

  // Unknown camera/capture source fails loudly.
  {
    std::string real_cam = make_valid_json();
    real_cam.replace(real_cam.find(R"("synthetic")"), 11, R"("/dev/video0")");
    EXPECT_FALSE(load_runtime_config_from_string(real_cam).ok);
  }

  // TensorRT backend gating: rejected when ENABLE_TENSORRT=OFF, accepted when ON.
  {
    std::string trt_be = make_valid_json();
    trt_be.replace(trt_be.find(R"("fake")"), 6, R"("tensorrt")");
    const auto res = load_runtime_config_from_string(trt_be);
#ifndef EDGEALPR_HAS_TENSORRT
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("TensorRT"), std::string::npos);
    EXPECT_NE(res.error.find("not compiled in"), std::string::npos);
#else
    EXPECT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.config.backend.type, "tensorrt");
    EXPECT_EQ(res.config.backend.gpu_index, 0u);
    EXPECT_EQ(res.config.backend.precision, inference::Precision::kFp32);
#endif
  }

  // RTSP enabled fails loudly.
  {
    std::string rtsp_on = make_valid_json();
    rtsp_on.replace(rtsp_on.find(R"("enabled": false)"), 16, R"("enabled": true)");
    EXPECT_FALSE(load_runtime_config_from_string(rtsp_on).ok);
  }

  // Undersized buffer_pool_size (< q1_cap + q2_cap + 3 = 11) fails loudly.
  {
    std::string small_pool = make_valid_json();
    small_pool.replace(small_pool.find(R"("buffer_pool_size": 16)"), 22, R"("buffer_pool_size": 8)");
    const auto res = load_runtime_config_from_string(small_pool);
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("undersized"), std::string::npos);
  }
}

TEST(ConfigLoaderTest, ValidatesOptionalRtspFieldsWhenDisabled) {
  auto with_rtsp = [&](const std::string& rtsp_obj) {
    std::string json = make_valid_json();
    const auto pos = json.find(R"("rtsp": {)");
    json.replace(pos, json.size() - pos, std::string("\"rtsp\": ") + rtsp_obj + "\n  }");
    return load_runtime_config_from_string(json);
  };

  // Valid optional RTSP fields with enabled=false succeed.
  {
    const auto res = with_rtsp(
        R"({"enabled": false, "host": "0.0.0.0", "port": 8554, "path": "/alpr", "width": 1280, "height": 720, "fps": 15.0, "bitrate_kbps": 2000})");
    EXPECT_TRUE(res.ok) << res.error;
  }

  // Invalid optional RTSP fields with enabled=false are rejected.
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "host": ""})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "port": 0})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "port": 70000})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "path": "alpr"})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "width": 0})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "height": 0})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "fps": 10.0})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "fps": "bad"})").ok);
  EXPECT_FALSE(with_rtsp(R"({"enabled": false, "bitrate_kbps": 50})").ok);
}

TEST(ConfigLoaderTest, AcceptsOnnxRuntimeBackendConfigAndExampleFile) {
  std::string ort_json = make_valid_json();
  ort_json.replace(ort_json.find(R"("fake")"), 6, R"("onnxruntime")");
  ort_json.replace(ort_json.find(R"("fp32")"), 6, R"("int8")");
  ort_json.replace(ort_json.find(R"("fake://0.1.0")"), 14, R"("/tmp/edgealpr-golden-pkg")");

  const auto res = load_runtime_config_from_string(ort_json);
  ASSERT_TRUE(res.ok) << res.error;
  EXPECT_EQ(res.config.backend.type, "onnxruntime");
  EXPECT_EQ(res.config.backend.precision, inference::Precision::kInt8);
  EXPECT_EQ(res.config.model_package_path, "/tmp/edgealpr-golden-pkg");

  const auto opts = to_pipeline_options(res.config);
  EXPECT_EQ(opts.backend_name, "onnxruntime");

#ifdef EDGEALPR_SOURCE_DIR
  const std::string example_path =
      std::string(EDGEALPR_SOURCE_DIR) + "/configs/onnxruntime_golden_example.json";
  const auto example_res = load_runtime_config_from_file(example_path);
  ASSERT_TRUE(example_res.ok) << example_res.error;
  EXPECT_EQ(example_res.config.backend.type, "onnxruntime");
  EXPECT_EQ(example_res.config.backend.precision, inference::Precision::kFp32);
#endif
}

TEST(ConfigLoaderTest, ParsesCaptureSyntheticFileAndCameraDefaults) {
  // 1. Canonical "capture" key with synthetic source.
  {
    std::string json = make_valid_json();
    const auto pos = json.find(R"("camera": {)");
    ASSERT_NE(pos, std::string::npos);
    json.replace(pos, 8, R"("capture")");
    const auto res = load_runtime_config_from_string(json);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.config.capture.source_type, CaptureSourceType::kSynthetic);
    EXPECT_EQ(res.config.capture.source, "synthetic");
  }

  // 2. Capture source "file" with existing tiny_test_clip.mkv.
#ifdef EDGEALPR_SOURCE_DIR
  {
    const std::string clip_path =
        std::string(EDGEALPR_SOURCE_DIR) + "/tests/fixtures/tiny_test_clip.mkv";
    const std::string file_json = R"({
      "contract_version": "0.1.0",
      "capture": {
        "source": "file",
        "file_path": ")" + clip_path + R"(",
        "playback_mode": "max_speed",
        "loop": true,
        "width": 160,
        "height": 120,
        "fps": 15.0,
        "pixel_format": "BGR8",
        "buffer_pool_size": 16
      },
      "backend": { "type": "fake", "precision": "fp32" },
      "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2 },
      "thresholds": { "detector_conf": 0.5, "detector_nms_iou": 0.45, "ocr_conf": 0.6 },
      "model_package_path": "fake://0.1.0",
      "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
      "rtsp": { "enabled": false }
    })";
    const auto res = load_runtime_config_from_string(file_json);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.config.capture.source_type, CaptureSourceType::kFile);
    EXPECT_EQ(res.config.capture.file_path, clip_path);
    EXPECT_EQ(res.config.capture.playback_mode, PlaybackMode::kMaxSpeed);
    EXPECT_TRUE(res.config.capture.loop);
  }
#endif

  // 3. Capture source "camera" applies 1280x720@30fps BGR8 + backoff defaults.
  {
    const std::string cam_default_json = R"({
      "contract_version": "0.1.0",
      "capture": {
        "source": "camera"
      },
      "backend": { "type": "fake", "precision": "fp32" },
      "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2 },
      "thresholds": { "detector_conf": 0.5, "detector_nms_iou": 0.45, "ocr_conf": 0.6 },
      "model_package_path": "fake://0.1.0",
      "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
      "rtsp": { "enabled": false }
    })";
    const auto res = load_runtime_config_from_string(cam_default_json);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.config.capture.source_type, CaptureSourceType::kCamera);
    EXPECT_EQ(res.config.capture.width, 1280u);
    EXPECT_EQ(res.config.capture.height, 720u);
    EXPECT_DOUBLE_EQ(res.config.capture.fps, 30.0);
    EXPECT_EQ(res.config.capture.pixel_format, pipeline::PixelFormat::kBGR8);
    EXPECT_EQ(res.config.capture.buffer_pool_size, 16u);
    EXPECT_EQ(res.config.capture.backoff.initial_ms, 250u);
    EXPECT_EQ(res.config.capture.backoff.max_ms, 10000u);
    EXPECT_DOUBLE_EQ(res.config.capture.backoff.multiplier, 2.0);
  }

  // 4. Custom camera_name and backoff overrides.
  {
    const std::string cam_custom_json = R"({
      "contract_version": "0.2.0",
      "capture": {
        "source": "camera",
        "camera_name": "/base/axi/pcie@120000/rp1/i2c@88000/imx708@1a",
        "width": 1920,
        "height": 1080,
        "fps": 25.0,
        "pixel_format": "NV12",
        "buffer_pool_size": 12,
        "backoff_initial_ms": 100,
        "backoff_max_ms": 5000,
        "backoff_multiplier": 1.5
      },
      "backend": { "type": "fake", "precision": "fp32" },
      "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2 },
      "thresholds": { "detector_conf": 0.5, "detector_nms_iou": 0.45, "ocr_conf": 0.6 },
      "model_package_path": "fake://0.1.0",
      "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
      "rtsp": { "enabled": false }
    })";
    const auto res = load_runtime_config_from_string(cam_custom_json);
    ASSERT_TRUE(res.ok) << res.error;
    ASSERT_TRUE(res.config.capture.camera_name.has_value());
    EXPECT_EQ(*res.config.capture.camera_name, "/base/axi/pcie@120000/rp1/i2c@88000/imx708@1a");
    EXPECT_EQ(res.config.capture.width, 1920u);
    EXPECT_EQ(res.config.capture.height, 1080u);
    EXPECT_DOUBLE_EQ(res.config.capture.fps, 25.0);
    EXPECT_EQ(res.config.capture.pixel_format, pipeline::PixelFormat::kNV12);
    EXPECT_EQ(res.config.capture.backoff.initial_ms, 100u);
    EXPECT_EQ(res.config.capture.backoff.max_ms, 5000u);
    EXPECT_DOUBLE_EQ(res.config.capture.backoff.multiplier, 1.5);
  }
}

TEST(ConfigLoaderTest, RejectsInvalidCaptureSectionsFilePathsAndBackoffBounds) {
  auto base_capture = [](const std::string& capture_obj) {
    return std::string(R"({
      "contract_version": "0.1.0",
      "capture": )") + capture_obj + R"(,
      "backend": { "type": "fake", "precision": "fp32" },
      "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2 },
      "thresholds": { "detector_conf": 0.5, "detector_nms_iou": 0.45, "ocr_conf": 0.6 },
      "model_package_path": "fake://0.1.0",
      "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
      "rtsp": { "enabled": false }
    })";
  };

  // Both "capture" and "camera" present -> error.
  {
    std::string both = make_valid_json();
    both.insert(both.find(R"("camera":)"),
                R"("capture": {"source": "camera"}, )");
    EXPECT_FALSE(load_runtime_config_from_string(both).ok);
  }

  // Neither "capture" nor "camera" -> error.
  {
    const std::string neither = R"({
      "contract_version": "0.1.0",
      "backend": { "type": "fake", "precision": "fp32" },
      "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2 },
      "thresholds": { "detector_conf": 0.5, "detector_nms_iou": 0.45, "ocr_conf": 0.6 },
      "model_package_path": "fake://0.1.0",
      "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
      "rtsp": { "enabled": false }
    })";
    EXPECT_FALSE(load_runtime_config_from_string(neither).ok);
  }

  // Missing file_path or directory path in "file" mode.
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      R"({"source": "file", "file_path": "/tmp/does_not_exist_edgealpr_video.mkv", "width": 160, "height": 120, "fps": 15.0, "pixel_format": "BGR8", "buffer_pool_size": 16})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      R"({"source": "file", "file_path": "/tmp", "width": 160, "height": 120, "fps": 15.0, "pixel_format": "BGR8", "buffer_pool_size": 16})")).ok);

#ifdef EDGEALPR_SOURCE_DIR
  const std::string clip_path =
      std::string(EDGEALPR_SOURCE_DIR) + "/tests/fixtures/tiny_test_clip.mkv";
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      std::string(R"({"source": "file", "file_path": ")") + clip_path +
      R"(", "playback_mode": "turbo", "width": 160, "height": 120, "fps": 15.0, "pixel_format": "BGR8", "buffer_pool_size": 16})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      std::string(R"({"source": "file", "file_path": ")") + clip_path +
      R"(", "loop": "yes", "width": 160, "height": 120, "fps": 15.0, "pixel_format": "BGR8", "buffer_pool_size": 16})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      std::string(R"({"source": "file", "file_path": ")") + clip_path +
      R"(", "backoff_max_ms": 5000, "width": 160, "height": 120, "fps": 15.0, "pixel_format": "BGR8", "buffer_pool_size": 16})")).ok);
#endif

  // Cross-source forbidden keys & invalid backoff bounds.
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      R"({"source": "synthetic", "loop": true, "width": 640, "height": 480, "fps": 30.0, "pixel_format": "BGR8", "buffer_pool_size": 16})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      R"({"source": "camera", "file_path": "/tmp/a.mkv"})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      R"({"source": "camera", "backoff_initial_ms": 0})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      R"({"source": "camera", "backoff_initial_ms": 500, "backoff_max_ms": 400})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(base_capture(
      R"({"source": "camera", "backoff_multiplier": 0.5})")).ok);
}

TEST(ConfigLoaderTest, ParsesOcrTrackerAndLogWriterPinningWithBackwardCompatibleDefaults) {
  // 1. Existing 0.1.0 config inherits defaults (gating="on", retries=3, max_tracks=64,
  // min_confirm_frames from thresholds.min_confirm_frames=1, max_missed=15, iou=0.3, log_writer=logger).
  {
    const auto res = load_runtime_config_from_string(make_valid_json());
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_TRUE(res.config.ocr.gating_enabled);
    EXPECT_EQ(res.config.ocr.max_retries, 3u);
    EXPECT_EQ(res.config.tracker.max_tracks, 64u);
    EXPECT_EQ(res.config.tracker.min_confirm_frames, 1u);
    EXPECT_EQ(res.config.tracker.max_missed_frames, 15u);
    EXPECT_DOUBLE_EQ(res.config.tracker.iou_threshold, 0.3);
    EXPECT_EQ(res.config.thread_cpu_pinning.log_writer_core, 2);

    const auto opts = to_pipeline_options(res.config);
    EXPECT_EQ(opts.log_writer_core, 2);
    EXPECT_EQ(opts.max_finalized_per_frame, 64u);
  }

  // 2. Explicit 0.3.0 config overrides ocr, tracker, and log_writer pinning.
  {
    const std::string cfg_030 = R"({
      "contract_version": "0.3.0",
      "capture": {
        "source": "synthetic",
        "width": 640,
        "height": 480,
        "fps": 30.0,
        "pixel_format": "BGR8",
        "buffer_pool_size": 16
      },
      "backend": { "type": "fake", "precision": "fp32" },
      "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2, "log_writer": 3 },
      "thresholds": { "detector_conf": 0.5, "detector_nms_iou": 0.45, "ocr_conf": 0.6 },
      "ocr": { "gating": "off", "max_retries": 2 },
      "tracker": {
        "max_tracks": 32,
        "min_confirm_frames": 4,
        "max_missed_frames": 20,
        "iou_threshold": 0.4
      },
      "model_package_path": "fake://0.1.0",
      "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
      "rtsp": { "enabled": false }
    })";
    const auto res = load_runtime_config_from_string(cfg_030);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_FALSE(res.config.ocr.gating_enabled);
    EXPECT_EQ(res.config.ocr.max_retries, 2u);
    EXPECT_EQ(res.config.tracker.max_tracks, 32u);
    EXPECT_EQ(res.config.tracker.min_confirm_frames, 4u);
    EXPECT_EQ(res.config.tracker.max_missed_frames, 20u);
    EXPECT_DOUBLE_EQ(res.config.tracker.iou_threshold, 0.4);
    EXPECT_EQ(res.config.thread_cpu_pinning.log_writer_core, 3);

    const auto opts = to_pipeline_options(res.config);
    EXPECT_EQ(opts.log_writer_core, 3);
    EXPECT_EQ(opts.max_finalized_per_frame, 64u);
  }

  // 3. max_tracks > 64 sizes PipelineOptions::max_finalized_per_frame accordingly.
  {
    std::string cfg_large = make_valid_json();
    const auto end_pos = cfg_large.rfind('}');
    cfg_large.insert(end_pos, R"(, "tracker": {"max_tracks": 128})");
    const auto res = load_runtime_config_from_string(cfg_large);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.config.tracker.max_tracks, 128u);
    EXPECT_EQ(to_pipeline_options(res.config).max_finalized_per_frame, 128u);
  }
}

TEST(ConfigLoaderTest, RejectsInvalidOcrTrackerAndLogWriterPinningFields) {
  auto make_with_extra = [](const std::string& extra) {
    std::string base = make_valid_json();
    const auto end_pos = base.rfind('}');
    base.insert(end_pos, ", " + extra);
    return base;
  };

  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("ocr": {"gating": "auto"})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("ocr": {"gating": true})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("ocr": {"max_retries": -1})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("ocr": {"max_retries": 33})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("ocr": {"unknown": 1})")).ok);

  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("tracker": {"max_tracks": 0})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("tracker": {"max_tracks": 1025})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("tracker": {"min_confirm_frames": 0})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("tracker": {"max_missed_frames": 0})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("tracker": {"iou_threshold": -0.1})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("tracker": {"iou_threshold": 1.1})")).ok);
  EXPECT_FALSE(load_runtime_config_from_string(make_with_extra(R"("tracker": {"extra": 1})")).ok);

  std::string neg_log_writer = make_valid_json();
  const auto logger_pos = neg_log_writer.find(R"("logger": 2)");
  ASSERT_NE(logger_pos, std::string::npos);
  neg_log_writer.replace(logger_pos, 11, R"("logger": 2, "log_writer": -1)");
  EXPECT_FALSE(load_runtime_config_from_string(neg_log_writer).ok);
}

TEST(ConfigLoaderTest, ValidatesTensorRtBackendFieldsPrecisionAndBuildGating) {
  // BF16 and FP8 are never offered on any backend.
  for (const char* bad_prec : {"bf16", "fp8"}) {
    std::string json = make_valid_json();
    json.replace(json.find(R"("fp32")"), 6, std::string("\"") + bad_prec + "\"");
    const auto res = load_runtime_config_from_string(json);
    EXPECT_FALSE(res.ok);
  }

  // FP16 is rejected on fake and onnxruntime backends.
  for (const char* cpu_be : {"fake", "onnxruntime"}) {
    std::string json = make_valid_json();
    json.replace(json.find(R"("fake")"), 6, std::string("\"") + cpu_be + "\"");
    json.replace(json.find(R"("fp32")"), 6, R"("fp16")");
    const auto res = load_runtime_config_from_string(json);
    EXPECT_FALSE(res.ok);
  }

  // Negative gpu_index and conflicting gpu_index/device_id fail cleanly.
  {
    std::string json = make_valid_json();
    json.replace(json.find(R"("precision": "fp32")"), 19,
                 R"("precision": "fp32", "gpu_index": -1)");
    EXPECT_FALSE(load_runtime_config_from_string(json).ok);
  }
  {
    std::string json = make_valid_json();
    json.replace(json.find(R"("precision": "fp32")"), 19,
                 R"("precision": "fp32", "gpu_index": 1, "device_id": 0)");
    EXPECT_FALSE(load_runtime_config_from_string(json).ok);
  }
  {
    std::string json = make_valid_json();
    json.replace(json.find(R"("precision": "fp32")"), 19,
                 R"("precision": "fp32", "gpu_index": 2)");
    const auto res = load_runtime_config_from_string(json);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.config.backend.gpu_index, 2u);
  }

  // Reject tensorrt_cache_dir inside model_package_path.
  {
    std::string json = make_valid_json();
    json.replace(json.find(R"("fake://0.1.0")"), 14, R"("/tmp/pkg_dir")");
    json.replace(json.find(R"("precision": "fp32")"), 19,
                 R"("precision": "fp32", "tensorrt_cache_dir": "/tmp/pkg_dir/cache")");
    const auto res = load_runtime_config_from_string(json);
    EXPECT_FALSE(res.ok);
    EXPECT_NE(res.error.find("model_package_path"), std::string::npos);
  }

#ifdef EDGEALPR_HAS_TENSORRT
  // TensorRT accepts fp32 and fp16, defaults gpu_index to 0, and rejects int8.
  {
    std::string json = make_valid_json();
    json.replace(json.find(R"("fake")"), 6, R"("tensorrt")");
    json.replace(json.find(R"("fp32")"), 6, R"("fp16")");
    json.replace(json.find(R"("precision": "fp16")"), 19,
                 R"("precision": "fp16", "gpu_index": 1, "tensorrt_cache_dir": "/tmp/trt_cache")");
    const auto res = load_runtime_config_from_string(json);
    ASSERT_TRUE(res.ok) << res.error;
    EXPECT_EQ(res.config.backend.type, "tensorrt");
    EXPECT_EQ(res.config.backend.precision, inference::Precision::kFp16);
    EXPECT_EQ(res.config.backend.gpu_index, 1u);
    ASSERT_TRUE(res.config.backend.tensorrt_cache_dir.has_value());
    EXPECT_EQ(*res.config.backend.tensorrt_cache_dir, "/tmp/trt_cache");
  }
  {
    std::string json = make_valid_json();
    json.replace(json.find(R"("fake")"), 6, R"("tensorrt")");
    json.replace(json.find(R"("fp32")"), 6, R"("int8")");
    EXPECT_FALSE(load_runtime_config_from_string(json).ok);
  }
#endif
}

#ifdef EDGEALPR_SOURCE_DIR
TEST(LogRecordSchemaValidatorTest, ValidatesContractDLogRecordSchemaConstraints) {
  const auto validator = edgealpr::testing::LogRecordSchemaValidator::load_from_file(
      edgealpr::testing::LogRecordSchemaValidator::default_schema_path(EDGEALPR_SOURCE_DIR));

  std::string err;
  const std::string valid_line =
      R"({"wall_ts_utc":"2026-12-08T12:00:00.123456Z","track_id":1,"plate_text":"51A-12345","confidence":0.91,"bbox":{"x1":10.0,"y1":20.0,"x2":110.0,"y2":60.0},"model_package_version":"0.1.0","backend_name":"onnxruntime"})";
  EXPECT_TRUE(validator.validate_line(valid_line, &err)) << err;

  // Missing required field, extra field, bad timestamp, empty plate_text, invalid confidence, bad backend_name.
  EXPECT_FALSE(validator.validate_line(
      R"({"wall_ts_utc":"2026-12-08T12:00:00Z","track_id":1,"plate_text":"51A","confidence":0.9,"bbox":{"x1":0,"y1":0,"x2":1,"y2":1},"model_package_version":"0.1.0"})"));
  EXPECT_FALSE(validator.validate_line(
      R"({"wall_ts_utc":"2026-12-08T12:00:00Z","track_id":1,"plate_text":"51A","confidence":0.9,"bbox":{"x1":0,"y1":0,"x2":1,"y2":1},"model_package_version":"0.1.0","backend_name":"fake","extra":true})"));
  EXPECT_FALSE(validator.validate_line(
      R"({"wall_ts_utc":"2026-12-08 12:00:00","track_id":1,"plate_text":"51A","confidence":0.9,"bbox":{"x1":0,"y1":0,"x2":1,"y2":1},"model_package_version":"0.1.0","backend_name":"fake"})"));
  EXPECT_FALSE(validator.validate_line(
      R"({"wall_ts_utc":"2026-12-08T12:00:00Z","track_id":1,"plate_text":"","confidence":0.9,"bbox":{"x1":0,"y1":0,"x2":1,"y2":1},"model_package_version":"0.1.0","backend_name":"fake"})"));
  EXPECT_FALSE(validator.validate_line(
      R"({"wall_ts_utc":"2026-12-08T12:00:00Z","track_id":1,"plate_text":"51A","confidence":1.2,"bbox":{"x1":0,"y1":0,"x2":1,"y2":1},"model_package_version":"0.1.0","backend_name":"fake"})"));
  EXPECT_FALSE(validator.validate_line(
      R"({"wall_ts_utc":"2026-12-08T12:00:00Z","track_id":1,"plate_text":"51A","confidence":0.9,"bbox":{"x1":0,"y1":0,"x2":1,"y2":1},"model_package_version":"0.1.0","backend_name":"unknown"})"));
}
#endif

}  // namespace edgealpr::io::testing

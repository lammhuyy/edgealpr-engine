#pragma once

#include <cstdint>
#include <optional>
#include <string>

#include "edgealpr/core/pipeline.hpp"
#include "inference_backend.hpp"
#include "messages.hpp"

namespace edgealpr::io {

enum class CaptureSourceType : std::uint8_t {
  kSynthetic = 0,
  kFile,
  kCamera,
};

enum class PlaybackMode : std::uint8_t {
  kNative = 0,
  kMaxSpeed,
};

struct BackoffConfig {
  std::uint32_t initial_ms = 250;
  std::uint32_t max_ms = 10000;
  double multiplier = 2.0;
};

struct CaptureConfig {
  CaptureSourceType source_type = CaptureSourceType::kSynthetic;
  std::string source{};
  std::string file_path{};
  PlaybackMode playback_mode = PlaybackMode::kNative;
  bool loop = false;
  std::optional<std::string> camera_name{};
  std::uint32_t width = 1280;
  std::uint32_t height = 720;
  double fps = 30.0;
  pipeline::PixelFormat pixel_format = pipeline::PixelFormat::kBGR8;
  std::uint32_t buffer_pool_size = 16;
  BackoffConfig backoff{};
};

/// Legacy alias snapshot synchronized from CaptureConfig for backward compatibility.
struct CameraConfig {
  std::string source{};
  std::uint32_t width = 0;
  std::uint32_t height = 0;
  double fps = 0.0;
  pipeline::PixelFormat pixel_format = pipeline::PixelFormat::kBGR8;
  std::uint32_t buffer_pool_size = 0;
};

struct BackendConfig {
  std::string type{};
  inference::Precision precision = inference::Precision::kFp32;
  std::uint32_t gpu_index = 0;
  std::optional<std::uint32_t> device_id{};
  std::optional<std::string> tensorrt_cache_dir{};
};

struct ThreadCpuPinningConfig {
  int capture_core = -1;
  int inference_core = -1;
  int output_core = -1;
  int log_writer_core = -1;
};

struct OcrConfig {
  bool gating_enabled = true;
  std::uint32_t max_retries = 3;
};

struct TrackerRuntimeConfig {
  std::uint32_t max_tracks = 64;
  std::uint32_t min_confirm_frames = 3;
  std::uint32_t max_missed_frames = 15;
  double iou_threshold = 0.3;
};

struct ThresholdsConfig {
  double detector_conf = 0.0;
  double detector_nms_iou = 0.0;
  double ocr_conf = 0.0;
  std::optional<std::uint32_t> min_confirm_frames{};
};

struct LoggingConfig {
  std::string path{};
  std::uint32_t max_file_size_mb = 0;
  std::uint32_t max_rotated_files = 0;
  std::uint32_t queue_capacity = 0;
};

struct RtspConfig {
  bool enabled = false;
};

struct RuntimeConfig {
  std::string contract_version{};
  CaptureConfig capture{};
  CameraConfig camera{};
  BackendConfig backend{};
  ThreadCpuPinningConfig thread_cpu_pinning{};
  ThresholdsConfig thresholds{};
  OcrConfig ocr{};
  TrackerRuntimeConfig tracker{};
  std::string model_package_path{};
  LoggingConfig logging{};
  RtspConfig rtsp{};
  std::uint32_t q1_capacity = 4;
  std::uint32_t q2_capacity = 0;
};

struct ConfigLoadResult {
  bool ok = false;
  RuntimeConfig config{};
  std::string error{};
};

/// Parses and validates JSON text against Contract D runtime_config.schema.json (0.4.0 / 0.3.0 / 0.2.0 / 0.1.0).
[[nodiscard]] ConfigLoadResult load_runtime_config_from_string(
    const std::string& json_text,
    std::uint32_t q1_capacity = 4);

/// Reads a JSON file from disk and validates it via load_runtime_config_from_string.
[[nodiscard]] ConfigLoadResult load_runtime_config_from_file(
    const std::string& file_path,
    std::uint32_t q1_capacity = 4);

/// Adapts a validated RuntimeConfig into core::PipelineOptions (with thread pinning enabled).
[[nodiscard]] core::PipelineOptions to_pipeline_options(const RuntimeConfig& config);

}  // namespace edgealpr::io

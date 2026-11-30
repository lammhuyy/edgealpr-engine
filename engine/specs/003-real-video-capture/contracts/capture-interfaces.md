# Contracts: Capture Interfaces & Runtime Configuration

**Feature Branch**: `003-real-video-capture`  
**Date**: 2026-11-30  
**Spec**: [spec.md](spec.md)

---

## 1. Runtime Configuration Contract (`external-outputs` `0.2.0` Backward-Compatible Addition)

The runtime configuration JSON schema extends `0.1.0` compatibly within major version `0.x.y` (`contract_version` remains `"0.1.0"` or `"0.2.0"`):

- Root object MUST contain `"capture"` **or** legacy `"camera"` (never both, never neither).
- `"capture"` (preferred) supports `"source": "synthetic" | "file" | "camera"`. Legacy `"camera"` supports the exact same schema for backward compatibility with Feature 001/002 configs.

### 1.1 `capture` Object Properties

| Field | Type | Required | Default | Constraints / Notes |
| --- | --- | --- | --- | --- |
| `source` | `string` | Yes | — | `"synthetic"`, `"file"`, or `"camera"` |
| `file_path` | `string` | If `source=="file"` | — | Non-empty readable regular file; forbidden for other sources |
| `playback_mode` | `string` | No | `"native"` | `"native"` or `"max_speed"`; forbidden unless `source=="file"` |
| `loop` | `boolean` | No | `false` | File-only; forbidden unless `source=="file"` |
| `camera_name` | `string` | No | `nullopt` | Non-empty `libcamerasrc` camera-name; forbidden unless `source=="camera"` |
| `width` | `integer` | `synthetic`/`file` | `1280` (`camera`) | `>= 1` |
| `height` | `integer` | `synthetic`/`file` | `720` (`camera`) | `>= 1` |
| `fps` | `number` | `synthetic`/`file` | `30.0` (`camera`) | `> 0.0`, finite |
| `pixel_format` | `string` | `synthetic`/`file` | `"BGR8"` (`camera`) | `"RGB8"`, `"BGR8"`, `"NV12"`, `"YUV420"`, `"Gray8"` |
| `buffer_pool_size` | `integer` | `synthetic`/`file` | `16` (`camera`) | `[2, 256]` and `>= q1_capacity + logging.queue_capacity + 3` |
| `backoff_initial_ms` | `integer` | No | `250` | `>= 1`; forbidden unless `source=="camera"` |
| `backoff_max_ms` | `integer` | No | `10000` | `>= backoff_initial_ms`; forbidden unless `source=="camera"` |
| `backoff_multiplier` | `number` | No | `2.0` | `>= 1.0`, finite; forbidden unless `source=="camera"` |

### 1.2 Concrete Config Examples

**File source (`configs/file_source_example.json`)**:
```json
{
  "contract_version": "0.1.0",
  "capture": {
    "source": "file",
    "file_path": "/path/to/plates.mp4",
    "playback_mode": "native",
    "loop": false,
    "width": 1280,
    "height": 720,
    "fps": 30.0,
    "pixel_format": "BGR8",
    "buffer_pool_size": 16
  },
  "backend": { "type": "onnxruntime", "precision": "fp32" },
  "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2 },
  "thresholds": { "detector_conf": 0.35, "detector_nms_iou": 0.45, "ocr_conf": 0.5, "min_confirm_frames": 1 },
  "model_package_path": "/tmp/edgealpr-golden-pkg",
  "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
  "rtsp": { "enabled": false }
}
```

**Raspberry Pi Camera Module 3 NoIR (`configs/camera_pi5_720p30.json`)**:
```json
{
  "contract_version": "0.1.0",
  "capture": {
    "source": "camera",
    "width": 1280,
    "height": 720,
    "fps": 30.0,
    "pixel_format": "BGR8",
    "buffer_pool_size": 16,
    "backoff_initial_ms": 250,
    "backoff_max_ms": 10000,
    "backoff_multiplier": 2.0
  },
  "backend": { "type": "onnxruntime", "precision": "fp32" },
  "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2 },
  "thresholds": { "detector_conf": 0.35, "detector_nms_iou": 0.45, "ocr_conf": 0.5, "min_confirm_frames": 1 },
  "model_package_path": "/path/to/model-pkg",
  "logging": { "path": "stdout", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 4 },
  "rtsp": { "enabled": false }
}
```

---

## 2. Public C++17 Interfaces

### 2.1 Core Pipeline Extensions (`include/edgealpr/core/`)

- `pipeline.hpp`:
  - `enum class FrameProduceStatus : std::uint8_t { kProduced = 0, kPoolExhausted, kEndOfStream, kStopped };`
  - `struct CaptureSourceStats { std::uint64_t errors = 0; std::uint64_t retries = 0; };`
  - `IFrameSource`: add virtual defaults `[[nodiscard]] virtual CaptureSourceStats capture_stats() const noexcept { return {}; }` and `virtual void close() noexcept {}` (called exclusively on T1 before exit).
  - `PipelineOptions`: add `std::function<void()> on_capture_eos{};` (invoked by T1 when `produce()` returns `kEndOfStream`).
- `process_memory.hpp`:
  - `[[nodiscard]] std::uint64_t read_process_rss_bytes() noexcept;` (reads Linux `/proc/self/statm` resident pages * page size; returns `0` if unavailable).
- `metrics.hpp`:
  - `PipelineMetrics`: add `capture_errors`, `capture_retries`, `rss_start_bytes`, `rss_end_bytes`; printed in `format_shutdown_report()` alongside `stage1_capture` (`p50`/`p95`/`p99`/`min`/`max`).

### 2.2 IO Extensions (`include/edgealpr/io/`)

- `config.hpp`:
  - `enum class CaptureSourceType : std::uint8_t { kSynthetic = 0, kFile, kCamera };`
  - `enum class PlaybackMode : std::uint8_t { kNative = 0, kMaxSpeed };`
  - `struct BackoffConfig { std::uint32_t initial_ms = 250; std::uint32_t max_ms = 10000; double multiplier = 2.0; };`
  - `struct CaptureConfig` (canonical source config) and `RuntimeConfig::capture` (keeping `RuntimeConfig::camera` synchronized).
- `signal_handler.hpp`:
  - `void notify_wakeup() const noexcept;` (writes 1 byte to `write_fd_` so T1 EOS wakes `wait_for_sigint()` immediately).

### 2.3 Capture Module (`include/edgealpr/capture/`, `src/capture/`)

- `frame_copy.hpp` (GStreamer-free):
  - `struct RawPlaneView { const std::uint8_t* data = nullptr; std::uint32_t stride_bytes = 0; std::uint32_t height = 0; std::uint32_t row_bytes = 0; };`
  - `bool copy_video_planes_to_pool(std::uint32_t width, std::uint32_t height, pipeline::PixelFormat fmt, const RawPlaneView* planes, std::size_t plane_count, pipeline::FrameBufferHandle& dst) noexcept;`
  - Performs **one** stride-aware copy of 1-plane (`RGB8`/`BGR8`/`Gray8`), 2-plane (`NV12`), or 3-plane (`YUV420`) video buffers into `dst.data`.
- `capture_session.hpp` (GStreamer-free):
  - `enum class SessionPullStatus : std::uint8_t { kFrame = 0, kPoolExhausted, kEndOfStream, kStopped, kError };`
  - `class ICaptureSession` (`open`, `pull_frame`, `notify_stop`, `close`).
- `retrying_frame_source.hpp` (GStreamer-free):
  - `class RetryingFrameSource final : public core::IFrameSource` accepting `io::BackoffConfig` and `std::function<std::unique_ptr<ICaptureSession>()>`.
- `gst_file_source.hpp` (Pimpl; zero `<gst/...>` in header):
  - `class GStreamerFileSource final : public core::IFrameSource` (`filesrc ! decodebin ! videoconvert ! videoscale ! capsfilter ! appsink`).
- `gst_camera_session.hpp` (Pimpl; zero `<gst/...>` in header):
  - `class GStreamerCameraSession final : public ICaptureSession` (`libcamerasrc ! videoconvert ! videoscale ! capsfilter ! appsink`).
- `source_factory.hpp`:
  - `struct SourceCreateResult { bool ok = false; std::unique_ptr<core::IFrameSource> source{}; std::string error{}; };`
  - `[[nodiscard]] SourceCreateResult create_frame_source(const io::RuntimeConfig& config);`
  - Uses existing `io::SyntheticFrameSource` for `kSynthetic`, `GStreamerFileSource` for `kFile`, and `RetryingFrameSource(GStreamerCameraSession)` for `kCamera`. Returns clear error when `EDGEALPR_HAS_GSTREAMER` is disabled and `kFile` or `kCamera` is requested.

---

## 3. CMake Build & Preset Contract

- `option(EDGEALPR_ENABLE_GSTREAMER "Enable GStreamer video file and Pi camera capture" OFF)` in `engine/CMakeLists.txt`.
- Target `edgealpr_capture` (STATIC) is always built with `frame_copy.cpp`, `retrying_frame_source.cpp`, and `source_factory.cpp`; when `EDGEALPR_ENABLE_GSTREAMER=ON`, `PkgConfig` imports `gstreamer-1.0`, `gstreamer-app-1.0`, and `gstreamer-video-1.0` **privately** into `edgealpr_capture` alongside `gst_file_source.cpp` and `gst_camera_session.cpp`, and sets `EDGEALPR_HAS_GSTREAMER=1`.
- `CMakePresets.json` adds `-gst` presets (`debug-gst`, `debug-ort-gst`, `release-ort-gst`, `asan-ubsan-gst`, `aarch64-cross-ort-gst`) so `scripts/test.sh <preset>` works uniformly with or without GStreamer.

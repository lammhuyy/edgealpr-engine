# Phase 0 Research: Real Video Capture (File & Live Camera)

**Feature Branch**: `003-real-video-capture`  
**Date**: 2026-11-30  
**Spec**: [spec.md](spec.md)

This document records the technical decisions for adding real video file playback and Raspberry Pi Camera Module 3 NoIR live capture to `edgealpr-engine` using GStreamer 1.x (`appsink`), while keeping GStreamer optional (`EDGEALPR_ENABLE_GSTREAMER=OFF` by default) and preserving the existing `SyntheticFrameSource` and `Pipeline::run_capture` entry point.

---

## R1. ONE-Copy Pool Ingestion (Documented Trade-Off vs. Zero-Copy DMABuf)

- **Decision**: Map each pulled `GstSample` via `GstVideoFrame` (or `GstBuffer` + `GstVideoInfo`), perform **ONE** stride-aware copy (`capture::copy_video_planes_to_pool`) into a preallocated `FrameBufferPool` slot acquired on Thread 1, and immediately unmap/unref the `GstSample` before pushing `pipeline::Frame` into `q1_`.
- **Rationale**:
  - `FrameBufferPool` already owns a single 64-byte cache-line aligned contiguous arena allocated once at startup, and downstream stages (`AlprInferenceStage`, `Preprocessor`, `JsonlWriter`) consume CPU-readable `FrameBufferHandle::data` pointers without GStreamer awareness.
  - Zero-copy DMABuf is explicitly out of scope and requires no deep research: it would couple `FrameBufferPool` and `Pipeline` to DMA-heap descriptors, V4L2/libcamera buffer lifetimes, and explicit CPU cache invalidation (`DMA_BUF_IOCTL_SYNC`) for ONNX Runtime CPU inference.
  - Keeping a single CPU copy localized to Stage 1 keeps `edgealpr_core`, `edgealpr_vision`, and `edgealpr_backend_onnxruntime` 100% unchanged and free of GStreamer headers.
  - For 720p (`1280x720` `BGR8`, ~2.76 MB) at 30 fps (~83 MB/s), a single sequential `memcpy` per row/plane takes sub-millisecond time on Cortex-A76 (Raspberry Pi 5) and x86_64, well within the 33.3 ms frame budget.
- **Alternatives Considered**:
  - *Zero-copy DMABuf / `GstBuffer` wrapped in `FrameBufferHandle`*: Rejected per non-goals and Constitution Principle III/X (would leak GStreamer buffer lifecycle and DMA cache management into core and inference stages).
  - *Double buffering inside `appsink` callback*: Rejected because copying directly in `produce()` on Thread 1 avoids an extra intermediate copy and extra mutex/queue.

---

## R2. GStreamer 1.x Pipelines (`filesrc + decodebin` & `libcamerasrc` + `appsink`)

- **Decision**:
  - Construct GStreamer pipelines programmatically using `gst_element_factory_make()` and `gst_bin_add_many()` inside `src/capture/gst_*.cpp`, keeping `<gst/...>` headers strictly out of public headers via Pimpl (`std::unique_ptr<Impl>`). Wrap all GLib/GStreamer handles (`GstElement`, `GstBus`, `GstCaps`, `GstSample`, `GstMessage`, `GError`, `gchar`) in RAII `std::unique_ptr` custom deleters.
  - **File source (`GStreamerFileSource`)**: `filesrc location=<path> ! decodebin ! videoconvert ! videoscale ! capsfilter ! appsink`. Attach a `pad-added` signal callback on `decodebin` that inspects negotiated video caps and links the first `video/x-raw` pad to `videoconvert`'s sink pad. Configure `appsink` with `emit-signals=false`, `max-buffers=2`, `drop=false`, and `sync=(playback_mode == kNative)`.
  - **Live camera source (`GStreamerCameraSession`)**: `libcamerasrc [camera-name=...] ! videoconvert ! videoscale ! capsfilter ! appsink` with `capsfilter` enforcing `video/x-raw,format=<gst_fmt>,width=<w>,height=<h>,framerate=<num>/<den>`. Configure `appsink` with `emit-signals=false`, `max-buffers=2`, `drop=true`, `sync=false`.
  - **Bounded sample pulling & immediate wakeup**: Both sources pull samples using `gst_app_sink_try_pull_sample(appsink, 50 * GST_MSECOND)` in a loop checking `stop_requested` and `stop_notified_` between polls (with a `std::mutex`/`std::condition_variable` or bounded wait for loop/retry states) so `notify_stop()` never blocks waiting for a long timeout or missing camera frame.
  - **Looping on file EOS**: When `gst_app_sink_is_eos()` or a bus `GST_MESSAGE_EOS` is observed and `loop == true`, attempt a flushing seek (`gst_element_seek_simple(pipeline, GST_FORMAT_TIME, GST_SEEK_FLAG_FLUSH | GST_SEEK_FLAG_KEY_UNIT, 0)`). If the demuxer/decoder rejects seeking, cleanly reset pipeline state (`GST_STATE_READY` -> `GST_STATE_PLAYING`) before failing. Keep `next_seq_no_` monotonically increasing across loops and take `capture_ts_monotonic_ns` from `std::chrono::steady_clock::now()` immediately after sample pull.
  - **Camera fault detection**: Poll `GstBus` for `GST_MESSAGE_ERROR` / `GST_MESSAGE_EOS` and enforce a bounded frame-stall watchdog (e.g., `max(2000 ms, 10 * frame_period_ms)` without any sample) so a wedged or unplugged `libcamerasrc` triggers `SessionPullStatus::kError`, clean `GST_STATE_NULL` teardown, and retry via `RetryingFrameSource`.
  - **Pixel format mapping**: Map `PixelFormat` cleanly to GStreamer caps formats (`RGB8 -> "RGB"`, `BGR8 -> "BGR"`, `NV12 -> "NV12"`, `YUV420 -> "I420"`, `Gray8 -> "GRAY8"`), with `copy_video_planes_to_pool` handling per-plane row strides (`GST_VIDEO_FRAME_PLANE_STRIDE`) so padded GStreamer rows pack tightly into `FrameBufferPool` slots.
- **Rationale**:
  - Programmatic element creation avoids string-escaping bugs with file paths containing spaces/special characters.
  - `decodebin` supports MKV, MP4, AVI, H.264, H.265, VP8, and MJPEG automatically across x86 and Pi 5 without hardcoding demuxers/decoders.
  - `appsink` with `try_pull_sample` keeps Thread 1 as the single synchronous puller (Constitution Principle IV) with zero signal-callback cross-thread locking on hot paths.
  - `max-buffers=2, drop=false` on file sources prevents silent frame drops inside `appsink` before `Pipeline` can account for them (`produced = processed + dropped`). `max-buffers=2, drop=true` on live camera keeps latency bounded to <= 2 frames if `libcamerasrc` produces faster than T1 pulls during transient jitter.
- **Alternatives Considered**:
  - *`gst_parse_launch()` pipeline strings*: Rejected due to path-quoting fragility and harder per-element property configuration.
  - *Infinite `gst_app_sink_pull_sample()`*: Rejected because `SIGINT` shutdown during a camera stall or slow stream would hang until `GST_STATE_NULL` / EOS completes externally.

---

## R3. Decoupled Retry/Backoff Wrapper (`ICaptureSession` + `RetryingFrameSource`)

- **Decision**: Separate retry/backoff state management from GStreamer inside `src/capture/retrying_frame_source.cpp` behind a small `ICaptureSession` interface (`open()`, `pull_frame()`, `close()`). `RetryingFrameSource` implements `core::IFrameSource` and wraps any `std::function<std::unique_ptr<ICaptureSession>()>` factory.
- **Rationale**:
  - Allows exhaustive, deterministic unit testing of exponential backoff growth, clamping at `backoff_max_ms`, backoff reset after healthy frame delivery, `capture_errors` / `capture_retries` counting, sequence-number continuity across reconnects, and immediate interruption of an active backoff sleep on `notify_stop()`—all using a fast fake `ICaptureSession` with **zero GStreamer dependency** even when `EDGEALPR_ENABLE_GSTREAMER=OFF`.
  - Ensures `RetryingFrameSource::produce()` acquires a `FrameBufferPool` slot only inside `pull_frame()` when a frame is ready, sleeps on a `std::condition_variable` between retries so `notify_stop()` wakes it in microseconds, and always closes the broken `ICaptureSession` on Thread 1 before sleeping.
- **Alternatives Considered**:
  - *Embedding backoff logic inside `GStreamerCameraSession`*: Rejected because it would require GStreamer installed to unit-test retry/backoff logic and would couple media teardown to backoff timing tests.

---

## R4. Runtime Configuration Backward-Compatible Extension (`capture` + Legacy `camera`)

- **Decision**: Extend `io::load_runtime_config_*` (minor `0.x` evolution of Contract D `external-outputs`) to accept `"capture"` as the primary source configuration block while continuing to accept existing `"camera"` blocks for backward compatibility (rejecting configs that omit both or provide both simultaneously):
  - `capture.source`: `"synthetic" | "file" | "camera"` (existing `"camera"` block maps `source: "synthetic" | "file" | "camera"` identically, though `"capture"` is the canonical key going forward).
  - Common fields: `width` (default `1280` when `source == "camera"`, required otherwise), `height` (default `720` when `source == "camera"`, required otherwise), `fps` (default `30.0` when `source == "camera"`, required otherwise), `pixel_format` (default `"BGR8"` when `source == "camera"`, required otherwise), `buffer_pool_size` (required or validated `>= q1 + q2 + 3`).
  - File-only fields (`source == "file"`): `file_path` (required non-empty readable regular file checked at startup), `playback_mode` (`"native"` [default] | `"max_speed"`), `loop` (`bool`, default `false`).
  - Camera-only optional fields (`source == "camera"`): `camera_name` (optional non-empty string passed to `libcamerasrc`), `backoff_initial_ms` (default `250`, `>= 1`), `backoff_max_ms` (default `10000`, `>= backoff_initial_ms`), `backoff_multiplier` (default `2.0`, `>= 1.0`).
  - Unknown fields inside `capture`/`camera`, or file-only fields on `"synthetic"`, fail loudly at startup (`ConfigLoadResult::ok == false`).
- **Rationale**:
  - Matches the spec requirement (`capture.source: synthetic | file | camera`), provides the requested camera defaults (`1280x720` at `30 fps`, `BGR8`), makes the backoff cap (`backoff_max_ms`) explicitly configurable, and avoids breaking any existing Feature 001/002 `configs/*.json` or `test_config.cpp` fixtures that still use `"camera"`.
- **Alternatives Considered**:
  - *Replacing `"camera"` with `"capture"` breaking all existing configs*: Rejected because it would break Feature 001/002 configs and tests unnecessarily.

---

## R5. Natural File EOF Drain vs. `SIGINT` Fast Stop & Capture Observability

- **Decision**:
  - Add `FrameProduceStatus::kEndOfStream`, `IFrameSource::capture_stats()` (returning `{errors, retries}`), and `IFrameSource::close()` (called by `Pipeline::run_capture()` immediately before T1 exits so GStreamer element destruction stays strictly on T1).
  - Add `PipelineOptions::on_capture_eos` (or internal `eos_reached` notification) and `SignalHandler::notify_wakeup()` (writes 1 byte to the non-blocking self-pipe or wakes `wait_for_sigint`) so when a non-looping file source hits `kEndOfStream`:
    1. T1 closes `source_` and signals `q1_.close()` **without** setting `stop_infer_ = true`, allowing T2 to drain all frames already queued in `q1_` through inference and into `q2_`, and T3 to flush all results in `q2_`—preventing spurious `dropped_shutdown` on natural EOF.
    2. `on_capture_eos` wakes `main()` from `wait_for_sigint()`, which then calls `pipeline->stop()` cleanly.
  - Conversely, on explicit `SIGINT` or `--duration-sec` expiry, `Pipeline::stop()` preserves the exact fast-shutdown drain behavior from Feature 001 (`stop_capture_ = true`, `source_->notify_stop()`, join T1, `stop_infer_ = true`, close `q1_`, join T2, evict remaining `q1_` to `dropped_shutdown_`, close `q2_`, join T3).
  - Add `capture_errors`, `capture_retries`, `rss_start_bytes`, and `rss_end_bytes` to `PipelineMetrics` and `format_shutdown_report()`, reading RSS from Linux `/proc/self/statm` (resident pages * `sysconf(_SC_PAGESIZE)`) at `Pipeline::start()` completion and right before `collect_metrics()`.
- **Rationale**:
  - Guarantees `produced = processed + dropped` across both natural non-looping EOF and mid-run `SIGINT` / mid-backoff `SIGINT`, while reporting start/end RSS and capture-to-queue latency (`stage1_capture`) in every run.
  - Calling `source_->close()` inside T1 upholds Principle IV (T1 exclusively owns and tears down GStreamer objects).
- **Alternatives Considered**:
  - *Treating natural file EOF identically to `stop_infer_ = true`*: Rejected because frames legitimately decoded right before EOF in `q1_` would be discarded as `dropped_shutdown` instead of completing inference/output.

---

## R6. Optional CMake Dependency, `src/capture/` Layout, and Checked-in Test Clip

- **Decision**:
  - Add `option(EDGEALPR_ENABLE_GSTREAMER "Enable GStreamer video file and Pi camera capture" OFF)` in `engine/CMakeLists.txt`.
  - Always build `edgealpr_capture` containing GStreamer-free capture code (`src/capture/frame_copy.cpp`, `src/capture/retrying_frame_source.cpp`, `src/capture/source_factory.cpp`). When `EDGEALPR_ENABLE_GSTREAMER=ON`, find `gstreamer-1.0`, `gstreamer-app-1.0`, `gstreamer-video-1.0` via `PkgConfig` (required), compile `src/capture/gst_file_source.cpp` and `src/capture/gst_camera_session.cpp`, link GStreamer privately into `edgealpr_capture`, and define `EDGEALPR_HAS_GSTREAMER=1`. When `OFF`, `source_factory` returns a clear startup error if `"file"` or `"camera"` is selected.
  - Add GStreamer-enabled CMake presets (`debug-gst`, `debug-ort-gst`, `release-ort-gst`, `asan-ubsan-gst`, `aarch64-cross-ort-gst`) to `CMakePresets.json` so `./scripts/test.sh <preset>` works out of the box both with and without GStreamer.
  - Check in a tiny deterministic test video clip `tests/fixtures/tiny_test_clip.mkv` (160x120, 15 frames at 15 fps, MJPEG inside Matroska, ~15–25 KB, generated once via `ffmpeg` with colored/numbered frames) so `decodebin` decodes it with standard `gst-plugins-base` + `gst-plugins-good` (no proprietary H.264/libav plugin assumptions).
- **Rationale**:
  - Satisfies Constitution Principle IX and user requirement: default `debug`, `debug-ort`, `asan-ubsan`, `tsan`, and `aarch64-cross` presets continue building and passing tests without GStreamer installed, while `scripts/test.sh` runs unit + integration suites cleanly for any preset.
- **Alternatives Considered**:
  - *Generating a test clip dynamically at test runtime via `ffmpeg`/`gst-launch`*: Rejected because the user explicitly asked for a tiny checked-in video clip and runtime tool spawning could fail in minimal environments.

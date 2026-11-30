# Implementation Plan: Real Video Capture (File & Live Camera)

**Branch**: `003-real-video-capture` | **Date**: 2026-11-30 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/003-real-video-capture/spec.md`

## Summary

Extend `edgealpr-engine` to ingest real video from files and the Raspberry Pi Camera Module 3 NoIR through the existing runtime config (`capture.source: synthetic | file | camera`) and the existing Stage 1 capture thread entry point (`core::IFrameSource` in `Pipeline::run_capture`), leaving `SyntheticFrameSource`, inference, tracking, and OCR behavior unchanged. GStreamer 1.x (`appsink`) is integrated in a new `src/capture/` module behind an optional CMake flag (`EDGEALPR_ENABLE_GSTREAMER`, default `OFF`) so default builds and tests continue working without GStreamer installed.

Decoded/captured `GstSample` frames are ingested with **ONE** stride-aware copy into existing `FrameBufferPool` slots ([research.md §R1](research.md#r1-one-copy-pool-ingestion-documented-trade-off-vs-zero-copy-dmabuf)), stamped with strictly increasing `seq_no` and `std::chrono::steady_clock` timestamps taken immediately on arrival, and pushed onto `q1_`:
- **File source (`GStreamerFileSource`)**: `filesrc ! decodebin ! videoconvert ! videoscale ! capsfilter ! appsink`, supporting configurable `native` (`sync=true`) or `max_speed` (`sync=false`) pacing, configurable `loop` (flushing seek to `0` with `READY -> PLAYING` fallback), and clean non-looping `kEndOfStream` drain ([research.md §R2, §R5](research.md)).
- **Live camera (`GStreamerCameraSession` + `RetryingFrameSource`)**: `libcamerasrc ! videoconvert ! videoscale ! capsfilter ! appsink` (default `1280x720` @ `30 fps`, `BGR8`), wrapped in a GStreamer-free `RetryingFrameSource` enforcing configurable bounded exponential backoff (`backoff_initial_ms`, `backoff_max_ms`, `backoff_multiplier`), fault/retry counting (`capture_errors`, `capture_retries`), and interruptible `std::condition_variable` waits so `SIGINT` never blocks ([research.md §R2, §R3](research.md)).
- **Observability & testing**: Records `stage1_capture` capture-to-queue latency and start/end process RSS in `PipelineMetrics` ([data-model.md §2.4](data-model.md#24-pipelinemetrics-additions)); tests include a tiny checked-in video clip (`tests/fixtures/tiny_test_clip.mkv`) for GStreamer file-source verification and a fake `ICaptureSession` for GStreamer-free retry/backoff unit tests, all runnable via `scripts/test.sh`.

## Technical Context

**Language/Version**: C++17 (`-std=c++17`, `-Wall -Wextra -Werror -Wpedantic`)

**Primary Dependencies**:
- Optional GStreamer 1.x (`gstreamer-1.0`, `gstreamer-app-1.0`, `gstreamer-video-1.0` via `PkgConfig`, gated behind `EDGEALPR_ENABLE_GSTREAMER=OFF` by default; `filesrc + decodebin`, `videoconvert`, `videoscale`, `appsink`, and `libcamerasrc` at runtime on Raspberry Pi 5)
- `nlohmann/json` (`3.11.3`, startup runtime config parsing only)
- Existing `edgealpr_core`, `edgealpr_io`, `edgealpr_model_package`, `edgealpr_vision`, `edgealpr_backends`, and optional `edgealpr_backend_onnxruntime` (`EDGEALPR_ENABLE_ONNXRUNTIME`)
- CMake `>= 3.20` with `CMakePresets.json` and `scripts/test.sh`

**Storage**: Startup-only reads of runtime JSON config and model packages; local video file decoding via GStreamer `filesrc`; zero runtime disk writes from capture.

**Testing**: GoogleTest suites invoked via `scripts/test.sh`:
- Always-on (`EDGEALPR_ENABLE_GSTREAMER=OFF` and `ON`): `test_config`, `test_frame_copy`, `test_capture_backoff` (against fake `ICaptureSession`), plus all existing unit/conformance/integration tests.
- GStreamer-enabled (`EDGEALPR_ENABLE_GSTREAMER=ON`): `test_gst_file_source` (against checked-in `tests/fixtures/tiny_test_clip.mkv`) and optional ONNX Runtime file-source end-to-end pipeline test.

**Target Platform**: Linux `x86_64` (development, file-source + ONNX Runtime, fake-session backoff tests, sanitizers) and Linux `aarch64` Raspberry Pi 5 (file-source + Camera Module 3 NoIR via `libcamerasrc` + ONNX Runtime).

**Project Type**: Native C++17 static libraries (`edgealpr_core`, `edgealpr_io`, `edgealpr_capture`, `edgealpr_model_package`, `edgealpr_vision`, `edgealpr_backends`, optional `edgealpr_backend_onnxruntime`) + CLI binary (`edgealpr_engine`).

**Performance Goals**: 720p (`1280x720`) @ `30 fps` sustained live camera capture with `<= 1` frame copy into preallocated `FrameBufferPool` slots, stable RSS across a 10-minute Pi 5 run, recorded `stage1_capture` capture-to-queue latency (`p50`/`p95`/`p99`), and unpaced `max_speed` file benchmarking.

**Constraints**: Zero changes to `SyntheticFrameSource`, inference, tracker, OCR, or JSONL output format; zero `<gst/...>` headers outside `src/capture/gst_*.cpp`; zero DMABuf zero-copy, encoding, or RTSP; default build and tests pass with `EDGEALPR_ENABLE_GSTREAMER=OFF`; clean shutdown within 5 s during active playback or retry backoff sleep.

**Scale/Scope**: One new module (`include/edgealpr/capture/`, `src/capture/`), minor extensions to `core` (`pipeline.hpp`, `metrics.hpp`, `process_memory.hpp`), `io` (`config.hpp`, `signal_handler.hpp`), `main.cpp`, `CMakeLists.txt`, `CMakePresets.json`, checked-in test clip (`tests/fixtures/tiny_test_clip.mkv`), and unit/integration tests.

## Constitution Check

*Violations only (all other principles — II RAII & Explicit Ownership, III Backend-Agnostic Core, V Bounded Queues & Backpressure, VI Fail-Loud Startup / Graceful Runtime Errors, VIII Measured Not Assumed, IX Build Discipline, and X Scope Control — pass pre- and post-design without deviation):*

1. **Principle I — Hot-Path Discipline**:
   - *Violation*: Steady-state GStreamer decoding/capture (`decodebin`, `libcamerasrc`, `appsink`) performs internal third-party buffer/sample allocations and uses a bounded `50 ms` `gst_app_sink_try_pull_sample` wait on Thread 1, plus **ONE** CPU memcpy from the mapped `GstSample` into `FrameBufferPool`. (Engine-owned code around the copy performs zero pool allocations and zero blocking on downstream queues.)
   - *Trade-off / Justification*: Documented ONE-copy trade-off vs. DMABuf zero-copy; justified in `Complexity Tracking`.
2. **Principle IV — Three-Thread Model with Owned Resources**:
   - *Violation*: GStreamer spawns internal streaming/decoder/libcamera helper threads beneath `filesrc`/`decodebin`/`libcamerasrc` that are not individually pinned by `thread_cpu_pinning`.
   - *Justification*: Thread 1 (`Pipeline::run_capture`) remains the sole owner that creates, pulls from, and closes the GStreamer pipeline, communicating with T2 solely via bounded `q1_`; justified in `Complexity Tracking`.
3. **Principle VII — Contract Fidelity (`external-outputs` `0.1.0`)**:
   - *Violation*: Extends the runtime config schema to accept `"capture"` (`capture.source: synthetic | file | camera`, `playback_mode`, `loop`, `file_path`, `camera_name`, `backoff_*`) as a backward-compatible minor evolution (`0.2.0`) alongside legacy `"camera"` `0.1.0` configs.
   - *Justification*: Explicitly required by `capture.source: synthetic | file | camera` and configurable backoff cap while keeping all existing `0.1.0` configs valid; justified in `Complexity Tracking`.

**Gate Result**: **PASS WITH JUSTIFIED VIOLATIONS** (recorded in `Complexity Tracking` below; re-checked post-design with zero unjustified violations).

## Architecture & CMake Target Dependency Graph

```text
edgealpr_contracts (INTERFACE: ../contracts/pipeline-messages, ../contracts/inference-backend)
  ^
  |--- edgealpr_core (STATIC: pools, SPSC queue, metrics, process_memory, pinning, pipeline)
  |
  |--- edgealpr_io (STATIC: config, synthetic_source [unchanged], jsonl_writer, signal_handler)
  |       `-- PUBLIC: edgealpr_core, nlohmann_json::nlohmann_json
  |
  `--- edgealpr_capture (STATIC: frame_copy, retrying_frame_source, source_factory,
          |              [gst_file_source, gst_camera_session when EDGEALPR_ENABLE_GSTREAMER=ON])
          |-- PUBLIC: edgealpr_contracts, edgealpr_core, edgealpr_io
          `-- PRIVATE: PkgConfig::GSTREAMER* (only when EDGEALPR_ENABLE_GSTREAMER=ON)

edgealpr_engine (EXECUTABLE: src/main.cpp)
  `-- links edgealpr_core, edgealpr_backends, edgealpr_io, edgealpr_capture,
            [edgealpr_model_package, edgealpr_vision, edgealpr_backend_onnxruntime]
```

## Project Structure

### Documentation (this feature)

```text
specs/003-real-video-capture/
├── spec.md                              # Feature specification (validated)
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 decisions (R1–R6)
├── data-model.md                        # Phase 1 entities, validation rules, state machines
├── quickstart.md                        # Phase 1 build, test, and Pi 5 validation guide
├── checklists/
│   └── requirements.md                  # Spec quality checklist
└── contracts/
    └── capture-interfaces.md            # Runtime config JSON + C++17 & CMake contracts
```

### Source Code (repository root: `engine/`)

```text
engine/
├── CMakeLists.txt                       # Add EDGEALPR_ENABLE_GSTREAMER option + edgealpr_capture target
├── CMakePresets.json                    # Add -gst presets (debug-gst, debug-ort-gst, etc.)
├── scripts/
│   └── test.sh                          # Unchanged invocation: ./scripts/test.sh <preset>
├── configs/
│   ├── file_source_example.json         # Sample capture.source="file" config
│   └── camera_pi5_720p30.json           # Sample capture.source="camera" (1280x720@30fps) config
├── include/edgealpr/
│   ├── core/
│   │   ├── metrics.hpp                  # Add capture_errors, capture_retries, rss_start/end_bytes
│   │   ├── pipeline.hpp                 # Add kEndOfStream, CaptureSourceStats, close(), on_capture_eos
│   │   └── process_memory.hpp           # Linux /proc/self/statm RSS reader
│   ├── io/
│   │   ├── config.hpp                   # CaptureConfig, BackoffConfig, CaptureSourceType, PlaybackMode
│   │   ├── signal_handler.hpp           # Add notify_wakeup() for natural file EOF exit
│   │   └── synthetic_source.hpp         # Unchanged (kept as is)
│   └── capture/
│       ├── capture_session.hpp          # GStreamer-free ICaptureSession interface
│       ├── frame_copy.hpp               # GStreamer-free stride-aware single copy into pool slot
│       ├── gst_camera_session.hpp       # Pimpl GStreamer libcamerasrc session (zero gst headers)
│       ├── gst_file_source.hpp          # Pimpl GStreamer filesrc+decodebin source (zero gst headers)
│       ├── retrying_frame_source.hpp    # GStreamer-free bounded exponential backoff IFrameSource
│       └── source_factory.hpp           # Selects SyntheticFrameSource / File / Camera from RuntimeConfig
├── src/
│   ├── core/
│   │   ├── metrics.cpp                  # Format RSS + capture error/retry stats in shutdown report
│   │   ├── pipeline.cpp                 # Call source_->close() on T1, handle kEndOfStream, sample RSS
│   │   └── process_memory.cpp           # /proc/self/statm RSS implementation
│   ├── io/
│   │   ├── config.cpp                   # Parse & validate capture.* (and legacy camera.*)
│   │   ├── signal_handler.cpp           # notify_wakeup() self-pipe write
│   │   └── synthetic_source.cpp         # Unchanged (kept as is)
│   ├── capture/
│   │   ├── frame_copy.cpp               # Single stride-aware plane copy into FrameBufferHandle
│   │   ├── retrying_frame_source.cpp    # Exponential backoff + cap + interruptible wait + counters
│   │   ├── source_factory.cpp           # Builds active IFrameSource (fails cleanly if GStreamer OFF)
│   │   ├── gst_file_source.cpp          # Compiled only when EDGEALPR_ENABLE_GSTREAMER=ON
│   │   └── gst_camera_session.cpp       # Compiled only when EDGEALPR_ENABLE_GSTREAMER=ON
│   └── main.cpp                         # Create source via capture::create_frame_source(), handle EOS wakeup
└── tests/
    ├── CMakeLists.txt                   # Always register unit tests; register gst tests if GStreamer ON
    ├── fixtures/
    │   └── tiny_test_clip.mkv           # Tiny checked-in MJPEG-in-Matroska clip (160x120, 15 frames)
    ├── unit/
    │   ├── test_config.cpp              # Extended for capture.* validation, camera defaults, backoff cap
    │   ├── test_frame_copy.cpp          # Stride-aware 1/2/3-plane copy into FrameBufferPool
    │   └── test_capture_backoff.cpp     # Retry/backoff logic, cap, reset, counters, SIGINT wake (fake session)
    └── integration/
        └── test_gst_file_source.cpp     # Compiled when EDGEALPR_ENABLE_GSTREAMER=ON; tests tiny_test_clip.mkv + pipeline
```

**Structure Decision**: Place all new capture abstractions, single-copy helpers, bounded backoff wrapper, and optional GStreamer implementations in `include/edgealpr/capture/` and `src/capture/` behind a dedicated `edgealpr_capture` CMake target. Keep `src/io/synthetic_source.cpp` completely untouched, keep GStreamer strictly optional via `EDGEALPR_ENABLE_GSTREAMER`, and keep retry/backoff and frame-copy unit tests runnable even when GStreamer is disabled.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
| --- | --- | --- |
| **Principle I**: GStreamer internal allocations, `50 ms` `try_pull_sample` wait on T1, and **ONE** CPU copy into `FrameBufferPool` | Real video decoding (`filesrc + decodebin`) and Pi Camera Module 3 NoIR ingestion (`libcamerasrc`) require GStreamer's buffer/caps negotiation; one copy into `FrameBufferPool` preserves existing pool ownership, alignment, and CPU access for ONNX Runtime without touching inference/vision/core. | Zero-copy DMABuf is explicitly a non-goal (requires DMA-heap plumbing, libcamera allocator coupling, and cache-sync semantics across inference). Infinite `pull_sample` would hang `SIGINT` shutdown. |
| **Principle IV**: Internal GStreamer streaming/decoder threads inside `filesrc`/`decodebin`/`libcamerasrc` | GStreamer elements drive demuxer/decoder pads and `libcamerasrc` callbacks on internal GLib/GStreamer streaming threads while Thread 1 pulls synchronously via `appsink`. | Writing raw V4L2/libcamera C++ + FFmpeg demuxers/decoders from scratch violates scope and duplicates GStreamer's hardware-agnostic decode/camera pipeline. |
| **Principle VII**: Backward-compatible `external-outputs` `0.2.0` `"capture"` block alongside legacy `"camera"` `0.1.0` | Prompt requires `capture.source: synthetic \| file \| camera`, playback/loop options, and configurable backoff cap while keeping existing `0.1.0` configs and tests working without breaking changes. | Overloading `"camera"` only would diverge from the requested `capture.source` config key; breaking `"camera"` would break existing Feature 001/002 config files and unit tests. |

---

description: "Task list for Real Video Capture (File & Live Camera)"
---

# Tasks: Real Video Capture (File & Live Camera)

**Input**: Design documents from `/specs/003-real-video-capture/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/capture-interfaces.md](contracts/capture-interfaces.md), [quickstart.md](quickstart.md)

**Tests**: Included where explicitly requested by the plan and specification (tiny checked-in video clip tests for the GStreamer file source, GStreamer-free retry/backoff tests against a fake `ICaptureSession`, frame-copy/config/metrics unit tests, and verification via `scripts/test.sh`).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (e.g., `[US1]`, `[US2]`)
- Include exact file paths in descriptions

## Path Conventions

- All engine paths below are relative to `engine/` unless prefixed with `../contracts/` (monorepo contracts root).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Optional GStreamer CMake plumbing, presets, checked-in video fixture, and minor runtime-config contract update

- [X] T001 Add `EDGEALPR_ENABLE_GSTREAMER` option (default `OFF`), optional `PkgConfig` discovery for `gstreamer-1.0`/`gstreamer-app-1.0`/`gstreamer-video-1.0`, static target `edgealpr_capture` with private GStreamer linkage (`EDGEALPR_HAS_GSTREAMER=1`), and `edgealpr_engine` linkage in `CMakeLists.txt`
- [X] T002 [P] Add GStreamer-enabled configure/build/test presets (`debug-gst`, `debug-ort-gst`, `release-ort-gst`, `asan-ubsan-gst`, `aarch64-cross-ort-gst`) in `CMakePresets.json`
- [X] T003 [P] Generate and check in the tiny deterministic MJPEG-in-Matroska test video clip (`160x120`, 15 frames at 15 fps) at `tests/fixtures/tiny_test_clip.mkv`
- [X] T004 [P] Update `../contracts/external-outputs/runtime_config.schema.json` and `../contracts/CHANGELOG.md` for backward-compatible minor `0.2.0` `"capture"` block alongside legacy `"camera"`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core pipeline lifecycle, RSS/fault metrics, runtime configuration parsing/validation, single-copy pool helper, and internal GStreamer RAII scaffolding required by both US1 and US2

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T005 [P] Implement `read_process_rss_bytes()` reading Linux `/proc/self/statm` in `include/edgealpr/core/process_memory.hpp` and `src/core/process_memory.cpp` and register it in `edgealpr_core` in `CMakeLists.txt`
- [X] T006 [P] Add `PipelineMetrics.capture_errors`, `PipelineMetrics.capture_retries`, `PipelineMetrics.rss_start_bytes`, and `PipelineMetrics.rss_end_bytes` (per `data-model.md`) and shutdown report formatting in `include/edgealpr/core/metrics.hpp` and `src/core/metrics.cpp`
- [X] T007 [P] Add `SignalHandler::notify_wakeup()` self-pipe wake method in `include/edgealpr/io/signal_handler.hpp` and `src/io/signal_handler.cpp`
- [X] T008 Extend `FrameProduceStatus` (`kEndOfStream`), `CaptureSourceStats` (`CaptureSourceStats.errors`, `CaptureSourceStats.retries` per `data-model.md`), `IFrameSource::capture_stats()`, `IFrameSource::close()`, and `PipelineOptions::on_capture_eos` in `include/edgealpr/core/pipeline.hpp` and `src/core/pipeline.cpp` (T1-owned `source_->close()`, natural EOF `q1_` drain vs. `SIGINT` fast stop, start/end RSS into `PipelineMetrics.rss_start_bytes` and `PipelineMetrics.rss_end_bytes`, and `capture_stats()` into `PipelineMetrics.capture_errors` and `PipelineMetrics.capture_retries` per `data-model.md`)
- [X] T009 [P] Define `CaptureSourceType`, `PlaybackMode`, `BackoffConfig` (`BackoffConfig.initial_ms`, `BackoffConfig.max_ms`, `BackoffConfig.multiplier` per `data-model.md`), and `CaptureConfig` (`CaptureConfig.source_type`, `CaptureConfig.source`, `CaptureConfig.file_path`, `CaptureConfig.playback_mode`, `CaptureConfig.loop`, `CaptureConfig.camera_name`, `CaptureConfig.width`, `CaptureConfig.height`, `CaptureConfig.fps`, `CaptureConfig.pixel_format`, `CaptureConfig.buffer_pool_size`, `CaptureConfig.backoff` per `data-model.md`) in `include/edgealpr/io/config.hpp`
- [X] T010 Implement `"capture"` and legacy `"camera"` JSON parsing and startup fail-loud validation in `src/io/config.cpp` enforcing `data-model.md` constraints for `CaptureConfig.source_type`, `CaptureConfig.source`, `CaptureConfig.file_path`, `CaptureConfig.playback_mode`, `CaptureConfig.loop`, `CaptureConfig.camera_name`, `CaptureConfig.width`, `CaptureConfig.height`, `CaptureConfig.fps`, `CaptureConfig.pixel_format`, `CaptureConfig.buffer_pool_size`, `CaptureConfig.backoff`, `BackoffConfig.initial_ms`, `BackoffConfig.max_ms`, and `BackoffConfig.multiplier` (depends on T009)
- [X] T011 [P] Implement GStreamer-free stride-aware single-copy helper (`RawPlaneView`, `copy_video_planes_to_pool()`) for `RGB8`, `BGR8`, `Gray8`, `NV12`, and `YUV420` in `include/edgealpr/capture/frame_copy.hpp` and `src/capture/frame_copy.cpp`
- [X] T012 [P] Create internal GStreamer RAII helpers (one-time `gst_init`, custom `std::unique_ptr` deleters, scoped `GstVideoFrame` map guard, `PixelFormat` to GStreamer format mapping) in `src/capture/gst_raii.hpp`
- [X] T013 [P] Extend `tests/unit/test_config.cpp` for `capture.*` validation, camera defaults, backoff cap/bounds, and missing-file rejection; add `tests/unit/test_frame_copy.cpp` and register it in `tests/CMakeLists.txt` (depends on T010, T011)

**Checkpoint**: Foundation ready — US1 (file source) and US2 (live camera & backoff) can now proceed

---

## Phase 3: User Story 1 - Video File Source Playback & Offline Pipeline Testing (Priority: P1) 🎯 MVP

**Goal**: Decode real video files via GStreamer (`filesrc + decodebin -> appsink`) into `FrameBufferPool` with ONE copy, configurable `native` / `max_speed` pacing and `loop`, clean non-looping EOF drain, and full `synthetic` preservation.

**Independent Test**: Run `test_gst_file_source` against `tests/fixtures/tiny_test_clip.mkv` (covering `native`, `max_speed`, `loop=false` EOF drain, `loop=true` continuous `seq_no`/monotonic timestamps, and `notify_stop()`) and run `edgealpr_engine` with `capture.source="file"` and `OnnxRuntimeBackend` on x86 and Pi 5, verifying JSONL detections, `produced == processed + dropped`, and `pool_in_use_at_shutdown == 0`.

### Implementation & Verification for User Story 1

- [X] T014 [P] [US1] Create Pimpl `GStreamerFileSource` public header (zero `<gst/...>` includes) in `include/edgealpr/capture/gst_file_source.hpp`
- [X] T015 [US1] Implement `GStreamerFileSource` in `src/capture/gst_file_source.cpp` (`filesrc ! decodebin ! videoconvert ! videoscale ! capsfilter ! appsink`, `pad-added` dynamic linking, `CaptureConfig.file_path`, `CaptureConfig.playback_mode`, `CaptureConfig.loop`, `CaptureConfig.width`, `CaptureConfig.height`, and `CaptureConfig.pixel_format` per `data-model.md`, `50 ms` `try_pull_sample` poll, ONE copy via `copy_video_planes_to_pool()`, monotonic `seq_no` and `steady_clock` timestamp, looping seek/reset, `kPoolExhausted`, `kEndOfStream`, and T1 `close()`) (depends on T011, T012, T014)
- [X] T016 [US1] Implement `capture::create_frame_source()` in `include/edgealpr/capture/source_factory.hpp` and `src/capture/source_factory.cpp` dispatching `CaptureConfig.source_type` (per `data-model.md`) to unchanged `io::SyntheticFrameSource` or `GStreamerFileSource` (failing cleanly with diagnostic when `EDGEALPR_ENABLE_GSTREAMER=OFF`) (depends on T014, T015)
- [X] T017 [US1] Wire `capture::create_frame_source()` and `PipelineOptions::on_capture_eos` -> `signal_handler->notify_wakeup()` into `src/main.cpp` (depends on T007, T008, T016)
- [X] T018 [P] [US1] Add sample file-source runtime configuration in `configs/file_source_example.json`
- [X] T019 [US1] Write GStreamer file-source integration tests in `tests/integration/test_gst_file_source.cpp` and register conditionally under `EDGEALPR_ENABLE_GSTREAMER=ON` in `tests/CMakeLists.txt` testing `tests/fixtures/tiny_test_clip.mkv` across `native` and `max_speed` pacing, `loop=false` EOF drain, `loop=true` continuous `seq_no`/monotonic timestamps, mid-playback stop, `produced == processed + dropped`, `pool_in_use == 0`, and ONNX Runtime detections when `EDGEALPR_HAS_ONNXRUNTIME=1` (depends on T003, T015, T016)

**Checkpoint**: User Story 1 is complete and independently testable via `tiny_test_clip.mkv` and end-to-end file playback with ONNX Runtime

---

## Phase 4: User Story 2 - Live Raspberry Pi Camera Capture & Fault-Resilient Recovery (Priority: P2)

**Goal**: Capture live frames from the Raspberry Pi Camera Module 3 NoIR via GStreamer (`libcamerasrc -> appsink`, defaulting to `1280x720` @ `30 fps` `BGR8`) wrapped in a GStreamer-free bounded exponential backoff retry loop that counts errors/retries, recovers automatically, and interrupts backoff sleeps immediately on `SIGINT`.

**Independent Test**: Run GStreamer-free `test_capture_backoff` against a fake `ICaptureSession` to verify exponential backoff, `backoff_max_ms` cap enforcement, reset on recovery, fault/retry counters, continuous `seq_no`, `produced == processed + dropped`, and immediate `notify_stop()` wakeup; on Pi 5 run `configs/camera_pi5_720p30.json` for 10 minutes recording start/end RSS and `stage1_capture` capture-to-queue latency.

### Implementation & Verification for User Story 2

- [X] T020 [P] [US2] Create GStreamer-free `ICaptureSession` interface (`SessionPullStatus`, `open`, `pull_frame`, `notify_stop`, `close`) in `include/edgealpr/capture/capture_session.hpp`
- [X] T021 [P] [US2] Implement `RetryingFrameSource` in `include/edgealpr/capture/retrying_frame_source.hpp` and `src/capture/retrying_frame_source.cpp` enforcing `BackoffConfig.initial_ms`, `BackoffConfig.max_ms`, and `BackoffConfig.multiplier` (per `data-model.md`), resetting backoff on healthy frames, maintaining monotonic `seq_no`, incrementing `CaptureSourceStats.errors` and `CaptureSourceStats.retries` (per `data-model.md`), and interrupting backoff waits immediately on `notify_stop()` (depends on T020)
- [X] T022 [P] [US2] Write GStreamer-free retry/backoff unit tests in `tests/unit/test_capture_backoff.cpp` and register unconditionally in `tests/CMakeLists.txt` against a fake `ICaptureSession` verifying exponential growth, `backoff_max_ms` cap enforcement, reset on recovery, `errors`/`retries` counters, continuous `seq_no`, immediate `notify_stop()` interruption during backoff, and `Pipeline` accounting `produced == processed + dropped` under disconnect faults (depends on T021)
- [X] T023 [P] [US2] Create Pimpl `GStreamerCameraSession` public header (zero `<gst/...>` includes) in `include/edgealpr/capture/gst_camera_session.hpp` (depends on T020)
- [X] T024 [US2] Implement `GStreamerCameraSession` in `src/capture/gst_camera_session.cpp` (`libcamerasrc ! videoconvert ! videoscale ! capsfilter ! appsink`, using `CaptureConfig.camera_name`, `CaptureConfig.width`, `CaptureConfig.height`, `CaptureConfig.fps`, and `CaptureConfig.pixel_format` per `data-model.md`, `max-buffers=2, drop=true, sync=false`, `50 ms` `try_pull_sample` poll, bus error/EOS and stall-timeout fault detection returning `SessionPullStatus::kError`, ONE copy via `copy_video_planes_to_pool()`, and T1 `close()`) (depends on T011, T012, T023)
- [X] T025 [US2] Extend `src/capture/source_factory.cpp` to construct `RetryingFrameSource` wrapping `GStreamerCameraSession` with `CaptureConfig.backoff` (per `data-model.md`) when `CaptureConfig.source_type == kCamera` and `EDGEALPR_HAS_GSTREAMER=1` (or return clear startup error when `OFF`) (depends on T016, T021, T024)
- [X] T026 [P] [US2] Add default 720p@30fps Raspberry Pi 5 camera runtime configuration in `configs/camera_pi5_720p30.json`

**Checkpoint**: User Stories 1 AND 2 are both complete and independently testable

---

## Phase 5: Polish & Cross-Cutting Concerns

**Purpose**: Metrics test coverage, isolation verification, full `scripts/test.sh` verification, and Pi 5 quickstart validation

- [X] T027 [P] Extend `tests/unit/test_metrics.cpp` to verify shutdown metrics report includes `capture_errors`, `capture_retries`, start/end RSS, and `stage1_capture` capture-to-queue latency percentiles
- [X] T028 [P] Verify zero `<gst/...>` header includes outside `src/capture/gst_*.cpp` and confirm `src/io/synthetic_source.cpp` and `src/vision/` remain unmodified
- [X] T029 Run GStreamer-free builds and test suites via `./scripts/test.sh debug`, `./scripts/test.sh debug-ort`, `./scripts/test.sh asan-ubsan`, and `./scripts/test.sh tsan`, plus `aarch64-cross-ort` build verification
- [X] T030 Run GStreamer-enabled tests via `./scripts/test.sh debug-gst` and `./scripts/test.sh debug-ort-gst` (on GStreamer host) and execute `specs/003-real-video-capture/quickstart.md` validation (x86 + Pi 5 file detections and 10-minute Pi 5 camera RSS/latency soak)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately (`T002`, `T003`, `T004` parallel after/alongside `T001`).
- **Foundational (Phase 2)**: Depends on Setup (`T001`) — BLOCKS all user stories.
- **User Story 1 (Phase 3 — P1 🎯 MVP)**: Depends on Foundational (Phase 2). Delivers file-source playback + `source_factory` + `main.cpp` wiring + `tiny_test_clip.mkv` integration test.
- **User Story 2 (Phase 4 — P2)**: Depends on Foundational (Phase 2). `ICaptureSession` + `RetryingFrameSource` + `test_capture_backoff` (`T020`–`T022`) can run completely in parallel with US1; `T025` integrates with `src/capture/source_factory.cpp` after `T016`.
- **Polish (Phase 5)**: Depends on US1 and US2 completion.

### Parallel Opportunities

- **Setup**: `T002`, `T003`, and `T004` can run in parallel with `T001`.
- **Foundational**: `T005`, `T006`, `T007`, `T009`, `T011`, and `T012` touch disjoint files and can execute in parallel before `T008`, `T010`, and `T013`.
- **US1 vs. US2**: `T014` + `T018` (US1) and `T020`–`T023` + `T026` (US2) can execute in parallel once Phase 2 finishes.

---

## Parallel Example: User Story 1 & User Story 2

```bash
# Phase 2 parallel foundation tasks:
Task: "T005 [P] Implement read_process_rss_bytes() in include/edgealpr/core/process_memory.hpp and src/core/process_memory.cpp"
Task: "T006 [P] Add capture/RSS metrics in include/edgealpr/core/metrics.hpp and src/core/metrics.cpp"
Task: "T007 [P] Add SignalHandler::notify_wakeup() in include/edgealpr/io/signal_handler.hpp and src/io/signal_handler.cpp"
Task: "T009 [P] Define CaptureConfig/BackoffConfig in include/edgealpr/io/config.hpp"
Task: "T011 [P] Implement copy_video_planes_to_pool() in include/edgealpr/capture/frame_copy.hpp and src/capture/frame_copy.cpp"
Task: "T012 [P] Create internal GStreamer RAII helpers in src/capture/gst_raii.hpp"

# Phase 3 (US1) + Phase 4 (US2) parallelizable header/GStreamer-free tasks:
Task: "T014 [P] [US1] Create GStreamerFileSource header in include/edgealpr/capture/gst_file_source.hpp"
Task: "T018 [P] [US1] Add sample file-source config in configs/file_source_example.json"
Task: "T020 [P] [US2] Create ICaptureSession interface in include/edgealpr/capture/capture_session.hpp"
Task: "T021 [P] [US2] Implement RetryingFrameSource in include/edgealpr/capture/retrying_frame_source.hpp and src/capture/retrying_frame_source.cpp"
Task: "T023 [P] [US2] Create GStreamerCameraSession header in include/edgealpr/capture/gst_camera_session.hpp"
Task: "T026 [P] [US2] Add Pi 5 camera config in configs/camera_pi5_720p30.json"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 (Setup: `T001`–`T004`) and Phase 2 (Foundational: `T005`–`T013`).
2. Complete Phase 3 (User Story 1: `T014`–`T019`).
3. **STOP and VALIDATE**: Run `./scripts/test.sh debug`, `./scripts/test.sh debug-ort`, and (with GStreamer) `./scripts/test.sh debug-ort-gst`, confirming `tiny_test_clip.mkv` and real plate video produce detections on x86/Pi 5 with `produced == processed + dropped`.

### Incremental Delivery

1. Setup + Foundational → Core pipeline, RSS/fault metrics, config validation, and single-copy helper ready.
2. Add User Story 1 (`GStreamerFileSource`) → Offline real-video development, testing, and benchmarking works end to end without a camera.
3. Add User Story 2 (`RetryingFrameSource` + `GStreamerCameraSession`) → Live Pi Camera Module 3 NoIR capture + bounded backoff recovery validated by `test_capture_backoff` and 10-minute Pi 5 run.
4. Polish & Full Verification → Sanitizers, `aarch64` cross-compile, and quickstart validation complete.

---

## Notes

- `[P]` tasks operate on independent files with no unmet dependencies.
- `[US1]` / `[US2]` labels map tasks to the prioritized user stories in `spec.md`.
- `src/io/synthetic_source.cpp` and `include/edgealpr/io/synthetic_source.hpp` remain untouched; `src/vision/` and `src/backends/` remain unchanged.
- All constrained fields (`CaptureConfig.*`, `BackoffConfig.*`, `CaptureSourceStats.*`, `PipelineMetrics.*`) cite `data-model.md` as their canonical definition.

---

## Phase 6: Convergence

- [X] T031 CRITICAL: Fix all 9 `clang-tidy` errors (`modernize-avoid-c-arrays` in `src/capture/frame_copy.cpp`, `src/capture/gst_file_source.cpp`, and `src/capture/gst_camera_session.cpp`; `clang-analyzer-optin.core.EnumCastOutOfRange` for GStreamer flag bitmasks in `src/capture/gst_file_source.cpp` and `src/capture/gst_camera_session.cpp`; `bugprone-empty-catch` in `src/capture/retrying_frame_source.cpp` and `src/core/pipeline.cpp`) so `clang-tidy -p build/debug-ort-gst` passes cleanly per Constitution VIII (contradicts)
- [X] T032 Defer `GStreamerFileSource::open()` and `GST_STATE_PLAYING` transition from `src/capture/source_factory.cpp` to Thread 1 (`Pipeline::run_capture` first `produce()`), validating required GStreamer element factories (`filesrc`, `decodebin`, `videoconvert`, `videoscale`, `capsfilter`, `appsink`) at startup without constructing or starting the pipeline on the main thread per FR-015 / plan: T1 single-owner GStreamer lifecycle (contradicts)
- [X] T033 Make `GStreamerCameraSession::open()` state-change wait interruptible in `50 ms` slices checking `stop_requested` and `stop_notified`, fail and tear down to `GST_STATE_NULL` on startup timeout or stop request, and check `stop_notified_` alongside `stop_requested` after open/pull failures in `src/capture/retrying_frame_source.cpp` per FR-011 (partial)
- [X] T034 Extend `tests/integration/test_gst_file_source.cpp` to assert full non-looping EOF drain (`frames_processed == 15`, `dropped_shutdown == 0`), verify emitted JSONL plate detections in the ONNX Runtime file test, add a `max_speed` downstream saturation and mid-playback `Pipeline::stop()` test, and verify GStreamer scaling/format conversion into a different resolution and pixel format per US1/AC1 (partial)

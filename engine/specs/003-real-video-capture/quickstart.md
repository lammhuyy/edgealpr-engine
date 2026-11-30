# Quickstart & Validation Guide: Real Video Capture (File & Live Camera)

**Feature Branch**: `003-real-video-capture`  
**Date**: 2026-11-30  
**Contracts**: [capture-interfaces.md](contracts/capture-interfaces.md) | **Data Model**: [data-model.md](data-model.md)

This guide covers building and testing `edgealpr-engine` without GStreamer (default), building and testing file playback against the checked-in clip (`tests/fixtures/tiny_test_clip.mkv`) with GStreamer + ONNX Runtime, and validating live Raspberry Pi Camera Module 3 NoIR capture and fault recovery on Raspberry Pi 5.

---

## 1. Prerequisites

- **Default build (`EDGEALPR_ENABLE_GSTREAMER=OFF`)**:
  - CMake `>= 3.20`, C++17 compiler, `nlohmann-json3-dev`, GoogleTest (or FetchContent).
  - Runs all core, model-package, vision, config, frame-copy, and retry/backoff unit tests with zero GStreamer packages installed.
- **GStreamer-enabled build (`EDGEALPR_ENABLE_GSTREAMER=ON`)**:
  - `pkg-config`, `libgstreamer1.0-dev`, `libgstreamer-plugins-base1.0-dev`, `gstreamer1.0-plugins-base`, `gstreamer1.0-plugins-good` (provides Matroska/MJPEG/MP4 demuxing & decoding for `filesrc + decodebin`).
  - On Raspberry Pi 5 for live camera capture: `gstreamer1.0-libcamera` (provides `libcamerasrc`) and Camera Module 3 NoIR enabled via `libcamera`.
- **ONNX Runtime + Golden Package**:
  - `ONNXRUNTIME_ROOT` and `EDGEALPR_GOLDEN_FIXTURE_DIR` (configured automatically by `scripts/test.sh` defaults).

---

## 2. Default Build & Tests Without GStreamer (via `scripts/test.sh`)

Verify that the default build (`EDGEALPR_ENABLE_GSTREAMER=OFF`) and ONNX Runtime build still compile cleanly and pass all existing + GStreamer-free capture tests:

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
./scripts/test.sh debug
./scripts/test.sh debug-ort
```

**Expected**:
- Builds without requiring `gstreamer-1.0` headers or libraries.
- Passes all existing suites plus `test_config` (new `capture.*` validation & backoff cap checks), `test_frame_copy` (stride-aware single-copy tests), and `test_capture_backoff` (exponential backoff, `backoff_max_ms` cap, reset on recovery, fault counters, continuous `seq_no`, and immediate `notify_stop()` interruption against a fake `ICaptureSession`).

---

## 3. GStreamer Build & Checked-In Video Clip Tests (via `scripts/test.sh`)

On a host with GStreamer 1.x development libraries installed:

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
./scripts/test.sh debug-gst
./scripts/test.sh debug-ort-gst
```

**Expected**:
- `test_gst_file_source` decodes `tests/fixtures/tiny_test_clip.mkv` in both `native` and `max_speed` pacing modes, verifies `loop=false` clean `kEndOfStream` drain and `loop=true` seamless restart with continuous `seq_no` and monotonic timestamps, and verifies `SIGINT` / `notify_stop()` clean teardown with `pool_in_use == 0`.
- End-to-end file pipeline test runs `tiny_test_clip.mkv` (and/or a real plate video) through `AlprInferenceStage` (`OnnxRuntimeBackend`), verifying `produced == processed + dropped`, `pool_in_use_at_shutdown == 0`, and valid JSONL output.

---

## 4. End-to-End File Playback Runs (x86 & Raspberry Pi 5)

Run `edgealpr_engine` with `configs/file_source_example.json` pointing to a real license-plate test video and the ONNX Runtime model package:

1. **Native-rate, non-looping EOF**:
   ```bash
   ./build/release-ort-gst/edgealpr_engine --config configs/file_source_example.json
   ```
   - Emits JSONL plate detections to stdout (or configured log path).
   - Exits `0` automatically at EOF after draining queued frames (`accounting_ok: true`, `pool_in_use_at_shutdown: 0`).
2. **As-fast-as-possible benchmark & saturation**:
   - Set `"playback_mode": "max_speed"`, `"loop": true`, and stop via `--duration-sec 10` or `SIGINT`.
   - Confirm capture never blocks, queue drops increment accurately, `accounting_ok: true`, and shutdown completes cleanly within 5 seconds.

---

## 5. Raspberry Pi 5 Live Camera Validation (Camera Module 3 NoIR)

1. **10-minute stability & latency run**:
   ```bash
   ./build/release-ort-gst/edgealpr_engine --config configs/camera_pi5_720p30.json --intra-op-threads 4 --duration-sec 600
   ```
   - Uses default `1280x720` @ `30 fps` (`BGR8`), `backoff_initial_ms: 250`, `backoff_max_ms: 10000`, `backoff_multiplier: 2.0`.
   - Record shutdown metrics from `stderr`:
     - `rss_start_bytes` and `rss_end_bytes` (confirm stable memory with no unbounded RSS growth).
     - `stage1_capture` capture-to-queue `p50` / `p95` / `p99` latencies.
     - `accounting_ok: true` and `pool_in_use_at_shutdown: 0`.
2. **Camera fault & backoff interruption check**:
   - Disconnect the camera (or point `camera_name` to a missing device) while running: verify `capture_errors` and `capture_retries` increment with exponential backoff capped at `backoff_max_ms` and zero crashes.
   - Send `SIGINT` mid-backoff sleep: verify immediate clean exit (`< 1 s`, status `0`, zero hung threads).
   - Reconnect the camera mid-run: verify automatic stream recovery and continuous `seq_no`.

---

## 6. Sanitizers & Cross-Compilation

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
./scripts/test.sh asan-ubsan
./scripts/test.sh tsan
cmake --preset aarch64-cross-ort -DONNXRUNTIME_ROOT=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-aarch64
cmake --build --preset aarch64-cross-ort -j
```

*(With GStreamer installed for `x86_64` or `aarch64` sysroot, run `asan-ubsan-gst` and `aarch64-cross-ort-gst`.)*

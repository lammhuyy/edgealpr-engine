<h1 align="center">EdgeALPR</h1>

<p align="center">
  <strong>Real-time license plate recognition for resource-constrained Linux devices.</strong><br>
  A C++17 video pipeline that reads each plate once per vehicle on a Raspberry Pi 5 or an NVIDIA GPU, plus a Python toolchain that turns trained models into verified, quantized deployment packages.
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache_2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/C%2B%2B-17-00599C.svg" alt="C++17">
  <img src="https://img.shields.io/badge/Python-3.11--3.13-3776AB.svg" alt="Python 3.11-3.13">
</p>

<p align="center">
  <img src="docs/media/demo.gif" alt="EdgeALPR running on a Raspberry Pi 5" width="720">
</p>

---

## Overview

Plate recognition on an embedded camera has to keep up with a live video stream while running neural networks on hardware not built for them. Common shortcuts fail in specific ways: running OCR on every frame spends most of the CPU re-reading the same plate, hardcoding a model's preprocessing in the runtime lets a quantized model pass in Python and produce garbage on the device, and an unbounded queue turns a slow disk into a memory leak.

EdgeALPR covers the whole path from trained weights to a log file on an SSD, and measures it. It consists of two components:

- **`toolkit`** (`edgealpr-export`, Python): exports a plate detector and a plate OCR model to FP32 ONNX with parity verification, quantizes them to ARM-suitable QDQ INT8 behind an accuracy gate, and emits a checksummed model package.
- **`engine`** (`edgealpr_engine`, C++17): loads that package and runs a three-thread capture, inference, and output pipeline (with an internal asynchronous log-writer helper thread) on ARM or x86 CPU (ONNX Runtime) or an NVIDIA GPU (TensorRT).

**Project status:** experimental. The pipeline is functional and measured end-to-end on a Raspberry Pi 5 and an NVIDIA Quadro RTX 5000 workstation using the toolkit-generated golden test package and a 10-second, 3-plate test clip rather than production-trained ALPR weights (see [Limitations](#limitations)).

## Performance

| | Raspberry Pi 5 (ONNX Runtime, FP32, ARM CPU) | Workstation (TensorRT, FP16) |
|---|---|---|
| End-to-end latency, p50 / p99 | 0.598 / 1.131 ms | 0.356 / 1.327 ms |
| Sustained throughput | 170.69 fps at 1280×720 | 458.26 fps at 1280×720 |
| OCR calls per frame (gated) | 0.0300 (9 / 300) | 0.0300 (9 / 300) |
| Peak memory (RSS, `VmHWM`) | 262928 kB | 687484 kB |
| INT8 vs FP32 accuracy delta | not yet recorded | n/a |

Values above are from `ocr.gating: on` runs on [`engine/bench/bench_clip.mkv`](engine/bench/bench_clip.mkv) (300 frames, 1280×720, `max_speed` file playback, 5 s untimed warm-up excluded) with `.sdk/golden-pkg` (synthetic 16×16 detector and 8×16 OCR fixture models), so throughput reflects GStreamer decode and transfer overhead rather than full-scale neural network compute. End-to-end Raspberry Pi 5 benchmarks with `precision: "int8"` are not yet recorded (`engine/bench/bench_config.json` uses `precision: "fp32"`). Methodology, hardware and software versions, and reproduction commands are in [`docs/benchmark-report.md`](docs/benchmark-report.md).

## Architecture

The two components meet at one well-defined handshake, the **model package**.

```mermaid
flowchart LR
  subgraph Host["toolkit (Python: edgealpr-export)"]
    W["Trained weights<br/>(yolox_tiny / lprnet)"] --> E["export<br/>FP32 ONNX + parity check"]
    E --> Q["quantize<br/>ARM64 QDQ INT8 + accuracy gate"]
    Q --> P["package / validate<br/>manifest.json + SHA-256 + charset.txt"]
  end
  P -->|"contract: model-package 0.1.0"| L

  subgraph Edge["engine (C++17: edgealpr_engine)"]
    L["Package loader<br/>schema, SHA-256, charset, graph checks"]
    T1["T1 Capture (capture)<br/>GStreamer file / libcamerasrc / synthetic<br/>-> FrameBufferPool"]
    T2["T2 Inference (detector)<br/>Preprocess, IInferenceBackend<br/>(OnnxRuntimeBackend / TensorRtBackend / FakeBackend),<br/>IoU Tracker, OcrGate, ResultPool"]
    T3["T3 Output (logger)<br/>Result dispatch + pool reclamation"]
    LW["Log-writer helper (log_writer)<br/>AsyncLogWriter + RotatingFile"]
    T1 -- "Q1 BoundedSpscQueue<br/>drop-oldest" --> T2
    T2 -- "Q2 BoundedSpscQueue<br/>drop-oldest" --> T3
    T3 -- "LogRecordQueue<br/>bounded, drop-newest" --> LW
    L --> T2
  end
  LW --> LOG[("Rotating JSONL / stdout")]
```

Frames live in a fixed `FrameBufferPool` allocated at startup (copied once at capture from decoded video/camera frames) and move between threads by handle, never by copy; detection payloads use a preallocated `ResultPool`. Pipeline threads share nothing except bounded queues, and each thread (`capture`, `detector`, `logger`, and `log_writer`) pins to a configurable CPU core. Components interact only through the versioned documents in [`contracts/`](contracts/), so either side can evolve independently as long as the contract holds.

## Design notes

**The manifest owns the model's assumptions.** Input layout, color order, normalization (`mean`/`std` or `scale`), resize policy (`letterbox` or `stretch`), box format, score semantics, whether NMS is already applied (`nms_applied`), the OCR character set (`charset_file`), and the CTC blank index (`blank_token_index`) are recorded in `manifest.json` (`model-package` `0.1.0`) and nowhere in the engine's code. A mismatch in any of these is the most common cause of a model behaving differently on a device than in training, and this arrangement makes such a mismatch structurally difficult.

**Each plate is read once.** OCR is the most expensive stage per detection. A fixed-capacity greedy IoU tracker (default `64` tracks, confirming after `3` consecutive frames and expiring after `15` missed frames) assigns track IDs, and `OcrGate` runs OCR when a track is first confirmed, allowing up to `3` retries by default when confidence is below `ocr_conf` (`0.6`) and keeping the best read. Gating is a runtime switch (`ocr.gating: on | off`), so the benchmark report compares both modes on the same clip: on `bench_clip.mkv` (1280×720, 300 frames, `.sdk/golden-pkg`), gating cut OCR calls by 99.0% (from 900 to 9, or `3.0000` to `0.0300` calls/frame), reduced Stage 2 inference p50 latency from `0.087 ms` to `0.036 ms` on Raspberry Pi 5 (`pi5-fabcom`) and from `0.133 ms` to `0.050 ms` on the `x86_64` workstation (`fablab-nnlh`, ONNX Runtime), and reduced process CPU utilization from `102.34%` to `101.00%` on Pi 5 and from `111.08%` to `104.27%` on `fablab-nnlh` (overall CPU savings are modest on the golden fixture because GStreamer video decode dominates).

**Inference backends sit behind a narrow interface.** The pipeline depends only on the `IInferenceBackend` interface (`contracts/inference-backend/inference_backend.hpp`, `0.2.0`). `OnnxRuntimeBackend`, `TensorRtBackend` (optional via `ENABLE_TENSORRT=ON`, default `OFF`), and `FakeBackend` returning canned results all implement it, and each must pass the same conformance suite (`CONF-01`–`CONF-13`). `FakeBackend` made it possible to develop and test the concurrent pipeline before any model existed.

**Live video drops frames instead of blocking.** Inter-thread queues (`Q1`, `Q2` using `BoundedSpscQueue`) are bounded. When one fills, the oldest frame is discarded, its pool slot is reclaimed immediately, and a drop counter increments so capture never stalls and latency stays bounded. Frame accounting is exact at shutdown: `frames_produced == frames_processed + dropped_total` with `pool_in_use_at_shutdown == 0`.

**The hot path does not allocate or throw.** After startup, `FrameBufferPool`, `ResultPool`, the fixed-capacity tracker, and preallocated vision/ONNX Runtime/TensorRT buffers keep the capture-to-output path free of heap allocations, and errors are returned as values (`Status`/`Result` or `bool`). This is checked by the `CONF-13` `operator new` allocation trap, sanitizer builds, and Valgrind runs described below.

**A slow disk cannot slow inference.** During implementation, the engine constitution was amended (`1.0.0` to `1.0.1`) so Thread T3 owns one internal `AsyncLogWriter` helper thread (`log_writer`) fed by a bounded, drop-newest `LogRecordQueue` with size-based file rotation (`RotatingFile`, default `10 MB`). If the disk falls behind or fills, new log records are dropped and counted rather than applying back-pressure to inference or capture.

**Single-thread CUDA affinity and external TensorRT engine caching.** Because `cudaSetDevice(gpu_index)` binds per OS thread and TensorRT `.engine` plans are hardware-specific, `IFrameProcessor` gained backend-agnostic `on_thread_start()`/`on_thread_stop()` hooks so `TensorRtBackend::load()` runs on inference thread T2 before capture starts without exposing CUDA/TensorRT headers to `edgealpr_core`. Serialized `.engine` plans are written atomically (`<tmp>` -> `fsync` -> `rename`) into `backend.tensorrt_cache_dir` (never inside `model_package_path`) keyed by model SHA-256, TensorRT version, GPU name, compute capability, precision, and fixed input shape, and are automatically rebuilt if stale or corrupt.

## Results

Summary of [`docs/benchmark-report.md`](docs/benchmark-report.md) and [`engine/specs/006-tensorrt-gpu-backend/research.md`](engine/specs/006-tensorrt-gpu-backend/research.md) on [`engine/bench/bench_clip.mkv`](engine/bench/bench_clip.mkv) (10.0 s, 300 frames, 1280×720 at 30 fps MJPEG-in-Matroska, `max_speed` file playback, 5 s untimed warm-up excluded, `.sdk/golden-pkg` toy fixture models):

- **Gated vs. ungated OCR:** On both `pi5-fabcom` (Raspberry Pi 5 Model B Rev 1.0, `aarch64`, 4 cores, ONNX Runtime `1.23.2` FP32) and `fablab-nnlh` (`x86_64`, Intel Core i9-10900X, 20 cores, ONNX Runtime `1.23.2` FP32 / TensorRT `10.16.1.11`), `ocr.gating: on` reduced OCR calls from `900` (`3.0000`/frame) to `9` (`0.0300`/frame) and emitted `3` deduplicated JSONL records instead of `300`. Against `engine/bench/ground_truth.json` (`["75", "2053", "6757"]`), gated mode matched `3/3 (100.0%)` while ungated mode matched `1/3 (33.3%)` because ungated mode drops per-frame reads below `ocr_conf = 0.6` whereas gated mode retains the best non-empty read once retries exhaust.
- **INT8 vs. FP32 accuracy and model size:** Evaluation on real ALPR weights and datasets is not yet recorded. The `toolkit` implements deterministic static QDQ S8S8 per-channel quantization targeting ARM64 ONNX Runtime with cryptographic calibration/evaluation disjointness checks and configurable accuracy gates (defaults: detector `mAP@0.5` drop `<= 0.02`, OCR exact-match drop `<= 0.03`). On the synthetic `.sdk/golden-pkg` toy models, file sizes are `1098 B` (FP32) vs. `1173 B` (INT8) for `detector` and `5218 B` (FP32) vs. `2252 B` (INT8) for `ocr`, with fixture `map_50` and `plate_exact_match` both `1.0`.
- **Per-stage latency breakdown on Raspberry Pi 5** (`pi5-fabcom`, `aarch64`, 8058 MiB RAM, Debian 13, ONNX Runtime `1.23.2` FP32, `ocr.gating: on` on `bench_clip.mkv` 1280×720): Stage 1 Capture `0.549 / 0.582 / 0.778 ms`, Stage 2 Inference `0.036 / 0.091 / 0.107 ms`, Stage 3 Output `0.001 / 0.002 / 0.002 ms`, and End-to-End `0.598 / 0.713 / 1.131 ms` (p50 / p95 / p99). Sustained throughput was `170.69 fps` with `0` drops, `262928 kB` peak RSS (`VmHWM`), and per-core CPU utilization `cpu0: 95.16%`, `cpu1: 8.06%`, `cpu2: 1.64%`, `cpu3: 2.16%`.
- **TensorRT FP16/FP32 vs. ONNX Runtime CPU on workstation** (`fablab-nnlh`, `x86_64`, Intel Core i9-10900X + NVIDIA Quadro RTX 5000 Turing SM 7.5, Ubuntu 26.04.1 LTS, TensorRT `10.16.1.11`, CUDA `12.4.131` on `bench_clip.mkv` 1280×720):
  - Stage 2 inference (p50 / p95 / p99, `ocr.gating: on`): `0.050 / 0.085 / 0.099 ms` (ONNX Runtime CPU, 1 thread), `0.077 / 0.137 / 0.178 ms` (TensorRT FP16), `0.077 / 0.145 / 0.178 ms` (TensorRT FP32).
  - Stage 2 inference (p50 / p95 / p99, `ocr.gating: off`): `0.133 / 0.178 / 0.211 ms` (ONNX Runtime CPU), `0.252 / 0.332 / 0.356 ms` (TensorRT FP16), `0.252 / 0.348 / 0.373 ms` (TensorRT FP32).
  - Sustained throughput (`ocr.gating: on`): `457.04 fps` (ONNX Runtime CPU), `458.26 fps` (TensorRT FP16), and `451.62 fps` (TensorRT FP32), with 100% identical plate reads across all three (`["2053", "6757", "75"]` gated, `["75"]` ungated). On the tiny 16×16/8×16 golden fixture models, ONNX Runtime CPU has lower Stage 2 latency than TensorRT because host-to-device and device-to-host copies plus stream synchronization exceed the compute time of the toy graphs.
  - **TensorRT engine cache startup** (golden detector + OCR on `fablab-nnlh`, `release-trt-gst`): FP32 cold `2808.09 ms` -> warm cache hit `301.19 ms` (~9.3× faster); FP16 cold `8134.10 ms` -> warm cache hit `284.45 ms` (~28.6× faster).

### Verification

- **Sanitizers (`./scripts/verify.sh sanitizers`):** Passed with `0` project findings on `sandbox` (`x86_64`, `asan-ubsan-ort`, `asan-ubsan-gst`, and `tsan`) and on `pi5-fabcom` (`aarch64`, `asan-ubsan-ort` and `asan-ubsan-gst`; `tsan` skipped because GCC `libtsan` does not support `aarch64` 16 KB-page 47-bit VMA).
- **Valgrind `memcheck` (`./scripts/verify.sh valgrind` on `release-ort-gst`, [`engine/tests/fixtures/tiny_test_clip.mkv`](engine/tests/fixtures/tiny_test_clip.mkv)):** Passed with `0` unsuppressed errors and `0 B` definite or indirect leaks on both `pi5-fabcom` (10 s run, `1747` suppressed third-party findings) and `sandbox` (3 s run, `1770` suppressed third-party findings).
- **`perf stat` hot-path counters (`./scripts/verify.sh perf` on `release-ort-gst`, `bench_clip.mkv`, 5 s, `kernel.perf_event_paranoid=1`):** Passed on `pi5-fabcom` (`task-clock=1870.566 ms`, `context-switches=5409`, `cpu-migrations=3`, `page-faults=15356`, `cycles=4480913581`, `instructions=8082595177`, `IPC=1.8038`, `cache-miss%=0.6891%`, `branch-miss%=0.3822%`). Workstation `x86_64` `perf stat` is not yet recorded.
- **TensorRT conformance & unit suite (`./engine/scripts/test.sh debug-trt`):** Passed `131 / 131` tests on `fablab-nnlh` (`TensorRtBackendFp32` within `atol=1e-4, rtol=1e-3`, `TensorRtBackendFp16` within `atol=1e-2, rtol=1e-2`, zero `NaN`/`Inf`, zero project-code hot-path allocations in `CONF-13`).
- **Third-party suppressions:** Zero project-code findings were suppressed, and all archived sanitizer and Valgrind runs reported `0` project-code findings (no separate sanitizer/Valgrind defect fixes are recorded in the archived runs). Committed rules in [`engine/tests/suppressions/`](engine/tests/suppressions/) cover external shared libraries only:
  - [`lsan.supp`](engine/tests/suppressions/lsan.supp): `libglib-2.0.so` (GType/GQuark global tables), `libgobject-2.0.so` (GObject type registry), `libgstreamer-1.0.so` (plugin registry and element factory metadata), `libonnxruntime.so` (global static registries).
  - [`tsan.supp`](engine/tests/suppressions/tsan.supp): `libonnxruntime.so` (uninstrumented internal threadpool synchronization), `libgstreamer-1.0.so` and `libglib-2.0.so` (uninstrumented internal mutex/atomic/condvar operations).
  - [`valgrind.supp`](engine/tests/suppressions/valgrind.supp): `glib_gobject_type_register_once` (`pi5-fabcom`: 623, `sandbox`: 649), `gstreamer_gst_init_once` (`pi5-fabcom`: 1096, `sandbox`: 1097), `onnxruntime_global_env_init` (`pi5-fabcom`: 27, `sandbox`: 23), `glib_lib_constructor_init` (`pi5-fabcom`: 1), plus `dtv-addr-init` from Valgrind's built-in `default.supp` for glibc `ld.so` TLS allocation (`sandbox`: 1).

## Getting started

### Requirements

| Component / Platform | Status | Tested / Required Versions |
| --- | --- | --- |
| Linux `x86_64` (CPU + GStreamer) | Tested | Ubuntu 26.04.1 LTS (kernels `7.0.0-44-generic` / `7.0.0-48-generic`), GCC `15.2.0`, CMake `4.2.3` (`>= 3.20` required), GStreamer `1.28.2` (`>= 1.16` required), ONNX Runtime `1.23.2` |
| Linux `x86_64` (NVIDIA GPU / TensorRT) | Tested | NVIDIA Quadro RTX 5000 (Turing `SM_75`), NVIDIA Driver `595.112.07`, CUDA Toolkit `12.4.131` (`12.x`), TensorRT `10.16.1.11` (`10.x`) |
| Raspberry Pi 5 (`aarch64`, CPU + GStreamer) | Tested | Raspberry Pi 5 Model B Rev 1.0, Debian GNU/Linux 13 (`trixie`), kernel `6.18.60+rpt-rpi-2712`, GCC `14.2.0`, CMake not yet recorded (`>= 3.20` required), GStreamer `1.26.2`, ONNX Runtime `1.23.2`, `valgrind`, `linux-perf` |
| Raspberry Pi 5 live camera (`libcamerasrc`) | Expected to work (config & unit tests present; live 10-min soak not yet recorded) | `gstreamer1.0-libcamera`, Raspberry Pi Camera Module 3 NoIR |
| `toolkit` (Python host) | Tested | Python `>=3.11,<3.14` (tested on `3.11.18`), `torch==2.7.1`, `onnx==1.18.0`, `onnxruntime==1.22.0`, `numpy==2.2.6`, `typer==0.16.0`, `pillow==11.2.1`, `jsonschema==4.24.0`; dev: `pytest==8.4.0`, `ruff==0.12.0`, `mypy==1.15.0` |

### Build and run

1. **Provision SDKs and the golden model package:**
   ```bash
   # Installs host apt tools if missing, downloads ONNX Runtime 1.23.2 (x64 & aarch64),
   # and generates .sdk/golden-pkg if toolkit/.venv is present
   ./scripts/setup-ort-sdk.sh

   # Optional: stage TensorRT 10.16.1.11 SDK for x86_64 under .sdk/tensorrt-x64
   ./scripts/setup-trt-sdk.sh
   ```

2. **Install `toolkit` and produce/validate a model package:**
   ```bash
   cd toolkit
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e ".[dev]"

   # Option A: generate and validate the self-contained golden fixture
   edgealpr-export golden --out ../.sdk/golden-pkg --include-int8
   edgealpr-export validate ../.sdk/golden-pkg

   # Option B: export, quantize, package, and validate trained PyTorch checkpoints
   edgealpr-export export --role detector --weights <detector.pt> --out out/detector
   edgealpr-export export --role ocr --weights <ocr.pt> --out out/ocr
   edgealpr-export quantize --model out/detector/detector.onnx --calib-dir <det_calib> --eval-dir <det_eval> --out out/detector_int8
   edgealpr-export quantize --model out/ocr/ocr.onnx --calib-dir <ocr_calib> --eval-dir <ocr_eval> --out out/ocr_int8
   edgealpr-export package \
     --name edgealpr-plates --version 1.0.0 \
     --detector-fp32 out/detector/detector.onnx \
     --detector-int8 out/detector_int8/detector.int8.onnx \
     --detector-report out/detector_int8/accuracy-report.json \
     --ocr-fp32 out/ocr/ocr.onnx \
     --ocr-int8 out/ocr_int8/ocr.int8.onnx \
     --ocr-report out/ocr_int8/accuracy-report.json \
     --out out/model_pkg
   edgealpr-export validate out/model_pkg
   cd ..
   ```

3. **Build `engine` and run unit, conformance, and integration tests:**
   ```bash
   # Toolkit checks
   ./toolkit/.venv/bin/ruff check toolkit/src toolkit/tests
   ./toolkit/.venv/bin/mypy --strict toolkit/src
   ./toolkit/.venv/bin/pytest toolkit/tests

   # Engine tests (configure + build + ctest via engine/scripts/test.sh)
   ./engine/scripts/test.sh debug-ort         # CPU ONNX Runtime + FakeBackend
   ./engine/scripts/test.sh release-ort-gst   # Release + ONNX Runtime + GStreamer
   ./engine/scripts/test.sh debug-trt         # Optional: CUDA 12.x + TensorRT 10.x

   # Cross-compile for Raspberry Pi 5 (aarch64) from x86_64
   cmake -S engine --preset aarch64-cross-ort -DONNXRUNTIME_ROOT="$PWD/.sdk/onnxruntime-aarch64" -Dnlohmann_json_DIR=/usr/share/cmake/nlohmann_json
   cmake --build --preset aarch64-cross-ort -j
   ```

4. **Run on a video file:**
   ```bash
   # ONNX Runtime CPU
   LD_LIBRARY_PATH="$PWD/.sdk/onnxruntime-x64/lib" \
     ./engine/build/release-ort-gst/edgealpr_engine \
     --config engine/bench/bench_config.json --intra-op-threads 1

   # TensorRT FP16 (requires release-trt-gst build and CUDA 12.x + TensorRT 10.x libs)
   LD_LIBRARY_PATH="$PWD/.sdk/tensorrt-x64/lib" \
     ./engine/build/release-trt-gst/edgealpr_engine \
     --config engine/configs/tensorrt_fp16_bench.json
   ```

5. **Run on the Raspberry Pi 5 camera (after installing `gstreamer1.0-libcamera` and setting `model_package_path` in config):**
   ```bash
   LD_LIBRARY_PATH="$PWD/.sdk/onnxruntime-aarch64/lib" \
     ./engine/build/release-ort-gst/edgealpr_engine \
     --config engine/configs/camera_pi5_720p30.json --intra-op-threads 4
   ```

6. **Run the benchmark, verification suite, and report renderer:**
   ```bash
   # On Raspberry Pi 5, install prerequisites first:
   # sudo apt-get install -y valgrind linux-perf && sudo sysctl -w kernel.perf_event_paranoid=1

   ./scripts/bench.sh --config engine/bench/bench_config.json --video engine/bench/bench_clip.mkv --ground-truth engine/bench/ground_truth.json --warmup-sec 5 --out-dir engine/bench/results
   ./scripts/verify.sh sanitizers --out-dir engine/bench/results
   ./scripts/verify.sh valgrind --duration-sec 3 --out-dir engine/bench/results
   ./scripts/verify.sh perf --video engine/bench/bench_clip.mkv --duration-sec 5 --out-dir engine/bench/results
   python3 ./scripts/render_report.py --results-dir engine/bench/results --suppressions-dir engine/tests/suppressions --output docs/benchmark-report.md
   ```

### Configuration

Runtime configs are validated at startup against [`contracts/external-outputs/runtime_config.schema.json`](contracts/external-outputs/runtime_config.schema.json) (`0.4.0`):

- `capture` (or legacy `camera`): `source` (`"synthetic" | "file" | "camera"`), geometry/rate/format (`width`, `height`, `fps`, `pixel_format`), `buffer_pool_size` (`2`–`256`), file options (`file_path`, `playback_mode: "native" | "max_speed"`, `loop`), and camera backoff options (`camera_name`, `backoff_initial_ms`, `backoff_max_ms`, `backoff_multiplier`).
- `backend`: `type` (`"onnxruntime" | "tensorrt" | "fake"`), `precision` (`"fp32" | "fp16" | "int8"`; TensorRT accepts `"fp32"` or `"fp16"` only), optional `gpu_index` (default `0`), and optional `tensorrt_cache_dir` (must reside outside `model_package_path`).
- `thread_cpu_pinning`: CPU core IDs for `capture`, `detector`, `logger`, and `log_writer`.
- `thresholds`, `tracker`, and `ocr`: `detector_conf`, `detector_nms_iou`, `ocr_conf`, `tracker` limits (`max_tracks`, `min_confirm_frames`, `max_missed_frames`, `iou_threshold`), and `ocr.gating` (`"on" | "off"`) / `ocr.max_retries`.
- `model_package_path`, `logging` (`path`, `max_file_size_mb`, `max_rotated_files`, `queue_capacity`), and `rtsp` (`enabled: false`).

Example from [`engine/bench/bench_config.json`](engine/bench/bench_config.json):

```json
{
  "contract_version": "0.3.0",
  "capture": {
    "source": "file",
    "file_path": "engine/bench/bench_clip.mkv",
    "playback_mode": "max_speed",
    "loop": false,
    "width": 1280,
    "height": 720,
    "fps": 30.0,
    "pixel_format": "BGR8",
    "buffer_pool_size": 80
  },
  "backend": { "type": "onnxruntime", "precision": "fp32" },
  "thread_cpu_pinning": { "capture": 0, "detector": 1, "logger": 2, "log_writer": 3 },
  "thresholds": { "detector_conf": 0.35, "detector_nms_iou": 0.45, "ocr_conf": 0.6, "min_confirm_frames": 3 },
  "ocr": { "gating": "on", "max_retries": 3 },
  "tracker": { "max_tracks": 64, "min_confirm_frames": 3, "max_missed_frames": 15, "iou_threshold": 0.3 },
  "model_package_path": ".sdk/golden-pkg",
  "logging": { "path": "/tmp/edgealpr_bench_plates.jsonl", "max_file_size_mb": 10, "max_rotated_files": 3, "queue_capacity": 64 },
  "rtsp": { "enabled": false }
}
```

### Output format

With `ocr.gating: "on"`, `AsyncLogWriter` emits one compact UTF-8 JSON line per confirmed track (and per frame in `"off"` mode), rotated by size and validated against [`contracts/external-outputs/log_record.schema.json`](contracts/external-outputs/log_record.schema.json):

```json
{"wall_ts_utc":"2026-12-09T02:56:19.123456Z","track_id":1,"plate_text":"2053","confidence":0.9412,"bbox":{"x1":412.5,"y1":318.0,"x2":540.25,"y2":356.75},"model_package_version":"0.1.0","backend_name":"onnxruntime"}
```

## Repository layout

```text
edgealpr-engine/
├── contracts/   Versioned interface agreements (model-package, inference-backend,
│                pipeline-messages, external-outputs) and CHANGELOG.md
├── toolkit/     Python (edgealpr-export): ONNX export, INT8 quantization, packaging, validation
├── engine/      C++17 (edgealpr_engine): capture, backends, tracker, OCR gate, logging, bench/
├── docs/        Benchmark report (benchmark-report.md)
├── scripts/     SDK setup, dual-mode benchmark, verification, and report renderer
└── LICENSE      Apache License 2.0
```

`toolkit/` and `engine/` are developed as separate spec-driven projects, each with its own written constitution of testable engineering rules (`.specify/memory/constitution.md`) and its own specs under `specs/`.

## Limitations

- Accuracy figures (`3/3` gated, `1/3` ungated) come from [`engine/bench/bench_clip.mkv`](engine/bench/bench_clip.mkv)—a 10.0 s, 300-frame, 1280×720 test clip containing 3 numeric plates (`"75"`, `"2053"`, `"6757"`) evaluated with the synthetic `.sdk/golden-pkg` toy models (16×16 detector, 8×16 OCR)—and do not represent general ALPR performance.
- Production-trained detector/OCR weights and public or custom ALPR training/evaluation datasets are not included in the repository; training/evaluation dataset sizes, licenses, plate regions/formats, and real-model INT8 vs. FP32 accuracy deltas are not yet recorded.
- Environmental and imaging conditions such as night illumination, rain, motion blur, glare, occlusion, and steep camera angles have not been evaluated.
- End-to-end Raspberry Pi 5 benchmarks were recorded with `precision: "fp32"` on file playback (`bench_clip.mkv`); Raspberry Pi 5 INT8 end-to-end benchmarks and a 10-minute live Camera Module 3 NoIR soak run are not yet recorded.
- Several checks were verified on a single platform only: TensorRT (`fp32`/`fp16`) conformance and benchmarks on `x86_64` (Quadro RTX 5000); TSan on `x86_64` (skipped on Pi 5 due to GCC `libtsan` 16 KB-page 47-bit VMA limits); and `perf stat` archived on Raspberry Pi 5 only.

## Roadmap

Deliberately out of scope for now, in rough priority order:

- **Annotated RTSP streaming.** Deferred because the Pi 5 has no hardware H.264 encoder, so software encoding would compete with inference for CPU.
- **Zero-copy capture via DMABuf.** Deferred to remove the single CPU copy from GStreamer/camera buffers into `FrameBufferPool`.
- **GPU preprocessing.** Deferred to eliminate host-to-device copy overhead on the TensorRT workstation backend (`006-tensorrt-gpu-backend` keeps preprocessing on CPU).
- **Real-model INT8 evaluation and Pi 5 INT8 benchmarking.** Deferred until trained detector/OCR weights and labeled datasets are integrated.
- **TensorRT GPU INT8 and dynamic batching.** Explicitly excluded in `006-tensorrt-gpu-backend` in favor of single-frame static profiles (`fp32`/`fp16`).
- **Cross-track re-identification and multi-camera support.** Excluded from `004-alpr-tracking-ocr-logging` to keep tracker memory and latency bounded.
- **Automated CI workflows.** Excluded from `005-verification-benchmark-report`; tests and verification currently run locally via scripts.

## Acknowledgements

- **Model architectures (`toolkit/`):** Pure-PyTorch `yolox_tiny` detector (YOLOX-style architecture, Apache-2.0) and `lprnet` OCR (LPRNet-style architecture, Apache-2.0) definitions; no pretrained weights or datasets are bundled.
- **C++ / system libraries (`engine/`):** ONNX Runtime (MIT), NVIDIA TensorRT and CUDA Toolkit (NVIDIA Software License / EULA), GStreamer and `libcamera` (LGPL-2.1-or-later), `nlohmann/json` (MIT), GoogleTest (BSD-3-Clause).
- **Python libraries (`toolkit/`):** PyTorch (BSD-3-Clause), ONNX (Apache-2.0), ONNX Runtime (MIT), NumPy (BSD-3-Clause), Pillow (MIT-CMU), Typer (MIT), `jsonschema` (MIT), `pytest` / Ruff / `mypy` (MIT).

## License

Licensed under the Apache License, Version 2.0 ([`LICENSE`](LICENSE)). No third-party model weights or license-plate datasets are distributed in this repository; optional runtime dependencies carry their own licenses, including the NVIDIA EULA for CUDA/TensorRT SDKs and LGPL-2.1-or-later for system GStreamer/`libcamera` libraries.

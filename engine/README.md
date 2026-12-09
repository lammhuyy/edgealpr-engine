# EdgeALPR Engine

C++17 real-time license-plate recognition inference engine targeting Linux `x86_64` development workstations and Linux `aarch64` (Raspberry Pi 5) using ONNX Runtime on CPU, with a first-class `FakeBackend` for offline pipeline testing.

## Architecture & Module Layout

| Module | Path | Responsibility |
| --- | --- | --- |
| `edgealpr_core` | `include/edgealpr/core/`, `src/core/` | Lock-free `BoundedSpscQueue`, preallocated `FrameBufferPool` & `ResultPool`, three-thread `Pipeline` (`T1 capture -> Q1 -> T2 inference -> Q2 -> T3 output`), CPU core pinning, latency histograms & shutdown accounting (zero JSON/ORT headers). |
| `edgealpr_model_package` | `include/edgealpr/model_package/`, `src/model_package/` | Contract A (`model-package` `0.1.0`) strict `manifest.json` parser, standalone FIPS 180-4 SHA-256 verification of every packaged model, path-containment checks, and UTF-8 OCR `charset_file` validation. |
| `edgealpr_vision` | `include/edgealpr/vision/`, `src/vision/` | Manifest-driven zero-allocation `Preprocessor` (`letterbox`/`stretch`, `RGB`/`BGR`, `NCHW`/`NHWC`, `mean/std` & `scale`), `DetectorPostprocessor` (score semantics, host greedy NMS when `!nms_applied`, inverse transform), `OcrPostprocessor` (`ctc_greedy`), and `AlprInferenceStage`. |
| `edgealpr_backends` | `include/edgealpr/backends/fake_backend.hpp`, `src/backends/` | Contract B (`inference-backend` `0.1.0`) `FakeBackend` for deterministic canned sequences and fault injection. |
| `edgealpr_backend_onnxruntime` | `include/edgealpr/backends/onnxruntime_backend.hpp`, `src/backends/onnxruntime/` | Optional (`EDGEALPR_ENABLE_ONNXRUNTIME=ON`) Pimpl `OnnxRuntimeBackend` with startup ONNX graph I/O inspection, preallocated 64-byte-aligned I/O buffers, pre-bound `Ort::IoBinding` slots, and configurable CPU `intra_op_threads`. |
| `edgealpr_backend_tensorrt` | `include/edgealpr/backends/tensorrt_backend.hpp`, `src/backends/tensorrt/` | Optional (`ENABLE_TENSORRT=ON`, default `OFF`) Pimpl `TensorRtBackend` for Turing SM 7.5+ (`CMAKE_CUDA_ARCHITECTURES=75`) supporting FP32 and FP16, `backend.gpu_index` selection on T2, single static optimization profile, pinned/device preallocation, and keyed atomic local `.engine` cache. |
| `edgealpr_io` | `include/edgealpr/io/`, `src/io/` | Contract D (`0.1.0`) `RuntimeConfig` loader, synthetic frame source, JSONL writer, and `SIGINT` handler. |
| `edgealpr_engine` | `src/main.cpp` | CLI entry point wiring startup validation, selected backend, and 3-thread pipeline. |

---

## 1. Quick Setup (SDKs, Cross-Compiler, QEMU, & Golden Fixture)

From the repository root, run [../scripts/setup-ort-sdk.sh](../scripts/setup-ort-sdk.sh) to install any missing host packages (`curl`, `tar`, `cmake`, `python3`, `g++-aarch64-linux-gnu`, `qemu-user`, `nlohmann-json3-dev`, `libgtest-dev`), download the Microsoft ONNX Runtime C++ SDKs for `x64` and `aarch64` under `.sdk/` (gitignored), and generate the Contract A golden test fixture:

```bash
cd /home/fablabnnlh/edgealpr-engine
./scripts/setup-ort-sdk.sh
```

This creates:
- `.sdk/onnxruntime-x64` — `x86_64` ONNX Runtime C++ SDK
- `.sdk/onnxruntime-aarch64` — `aarch64` (ARM64) ONNX Runtime C++ SDK
- `.sdk/golden-pkg` — golden test package (`manifest.json`, FP32/INT8 ONNX models, `charset.txt`, `golden/suite.json`, and `.npy` tensors)

---

## 2. Native `x86_64` Builds & Tests

All commands below run from `engine/`.

### A. Core + `FakeBackend` Only (ONNX Runtime Disabled)

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset debug
cmake --build --preset debug -j
ctest --preset debug --output-on-failure
```

### B. `x86_64` with ONNX Runtime Enabled (`debug-ort`)

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset debug-ort \
  -DONNXRUNTIME_ROOT=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64 \
  -DEDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg
cmake --build --preset debug-ort -j

LD_LIBRARY_PATH=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64/lib \
EDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg \
  ctest --preset debug-ort --output-on-failure
```

*(If switching `ONNXRUNTIME_ROOT` on an existing build directory, pass `-U ONNXRUNTIME_INCLUDE_DIR -U ONNXRUNTIME_LIBRARY` to `cmake --preset`.)*

### B2. `x86_64` with TensorRT GPU Enabled (`debug-trt` / `release-trt-gst`)

Requires CUDA Toolkit 12.x (`nvcc` / `CUDAToolkit`) and TensorRT 10.x (e.g. `.sdk/tensorrt-x64` or system install). `ENABLE_TENSORRT` defaults to `OFF` so all CPU-only builds/tests succeed with no GPU toolkit installed.

```bash
cd /home/fablabnnlh/edgealpr-engine
./engine/scripts/test.sh debug-trt
```

- Runtime config selects `backend.type: "tensorrt"` (rejected loudly at startup when compiled with `ENABLE_TENSORRT=OFF`), `backend.precision: "fp32"` (default) or `"fp16"` (`bf16`, `fp8`, and `int8` are rejected), `backend.gpu_index` (default `0`), and `backend.tensorrt_cache_dir` (must reside outside `model_package_path`).
- Conformance suite checks TensorRT FP32 against golden tolerance (`atol = 1e-4, rtol = 1e-3`) and TensorRT FP16 against the documented Turing SM 7.5 tolerance (`atol = 1e-2, rtol = 1e-2`).

### C. Sanitizers & Valgrind

```bash
# ASan + UBSan (with ONNX Runtime)
cmake --preset asan-ubsan-ort \
  -DONNXRUNTIME_ROOT=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64 \
  -DEDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg
cmake --build --preset asan-ubsan-ort -j
LD_LIBRARY_PATH=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64/lib \
EDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg \
  ctest --preset asan-ubsan-ort --output-on-failure

# TSan (core + FakeBackend)
cmake --preset tsan
cmake --build --preset tsan -j
ctest --preset tsan --output-on-failure

# Release + Valgrind memcheck
cmake --preset release-ort \
  -DONNXRUNTIME_ROOT=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64 \
  -DEDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg
cmake --build --preset release-ort -j
LD_LIBRARY_PATH=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64/lib \
EDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg \
  valgrind --leak-check=full --error-exitcode=1 \
  ./build/release-ort/tests/test_inference_backend_conformance
```

---

## 3. Cross-Compiling for Raspberry Pi 5 (`aarch64`)

### A. Without ONNX Runtime (`aarch64-cross`)

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset aarch64-cross -Dnlohmann_json_DIR=/usr/share/cmake/nlohmann_json
cmake --build --preset aarch64-cross -j
```

### B. With ONNX Runtime (`aarch64-cross-ort`, engine + tests)

To cross-compile `edgealpr_engine` only:

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset aarch64-cross-ort \
  -DONNXRUNTIME_ROOT=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-aarch64 \
  -Dnlohmann_json_DIR=/usr/share/cmake/nlohmann_json
cmake --build --preset aarch64-cross-ort -j
```

To also cross-compile the GoogleTest suites (offline via `/usr/src/googletest`) and run them via `qemu-aarch64`:

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset aarch64-cross-ort \
  -DONNXRUNTIME_ROOT=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-aarch64 \
  -Dnlohmann_json_DIR=/usr/share/cmake/nlohmann_json \
  -DEDGEALPR_BUILD_TESTS=ON \
  -DFETCHCONTENT_SOURCE_DIR_GOOGLETEST=/usr/src/googletest \
  -DEDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg \
  -DCMAKE_CROSSCOMPILING_EMULATOR="/usr/bin/qemu-aarch64;-L;/usr/aarch64-linux-gnu;-E;LD_LIBRARY_PATH=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-aarch64/lib"
cmake --build --preset aarch64-cross-ort -j
```

---

## 4. Running `aarch64` Binaries & Tests Under `qemu-aarch64`

Run the entire cross-compiled test suite (including CLI subprocess checks via `QEMU_LD_PREFIX`):

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
QEMU_LD_PREFIX=/usr/aarch64-linux-gnu \
LD_LIBRARY_PATH=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-aarch64/lib \
EDGEALPR_GOLDEN_FIXTURE_DIR=/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg \
  ctest --test-dir build/aarch64-cross-ort --output-on-failure
```

Run an individual `aarch64` binary directly with `qemu-aarch64`:

```bash
LD_LIBRARY_PATH=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-aarch64/lib \
  /usr/bin/qemu-aarch64 -L /usr/aarch64-linux-gnu \
  ./build/aarch64-cross-ort/edgealpr_engine --help
```

---

## 5. Running `edgealpr_engine`

### CLI Options

```text
edgealpr_engine --config <path/to/config.json> [--intra-op-threads <N>] [--duration-sec <seconds>] [--fake-latency-ms <ms>] [--benchmark-out <path.json>] [--metrics-json <path.json>] [--help]
```

- `--config <path>`: Required Contract D runtime JSON config (see `configs/skeleton_30fps.json` and `configs/onnxruntime_golden_example.json`).
- `--intra-op-threads <N>`: Positive integer CPU thread count for ONNX Runtime (`>= 1`, default `1`).
- `--duration-sec <N>`: Optional positive integer run duration before clean shutdown (otherwise runs until `SIGINT` or file EOS).
- `--fake-latency-ms <N>`: Optional simulated per-frame latency in milliseconds when `backend.type == "fake"`.
- `--benchmark-out <path.json>`: Optional summary benchmark JSON output.
- `--metrics-json <path.json>`: Optional full shutdown `PipelineMetrics` JSON output serialized via `nlohmann/json` after `pipeline->stop()`.

### Exit Codes

- `0`: Clean execution and graceful shutdown with `produced == processed + dropped_total` and `in_use_at_shutdown == 0`.
- `1`: CLI argument error or malformed/invalid `runtime_config.json`.
- `2`: Startup failure (unsupported `contract_version` major, missing file, SHA-256 mismatch, invalid OCR charset/blank index, ONNX graph I/O mismatch, CPU pinning failure, or sink/pipeline error).

### Native Example Run (`x86_64`)

Ensure `model_package_path` in your config points to a valid model package (for example `/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg`), then run:

```bash
LD_LIBRARY_PATH=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64/lib \
  ./build/debug-ort/edgealpr_engine \
  --config configs/onnxruntime_golden_example.json \
  --intra-op-threads 2 \
  --duration-sec 3
```

---

## 6. Deploying / Building Natively on Raspberry Pi 5 (`aarch64`)

You can either copy the cross-compiled binary + `.sdk/onnxruntime-aarch64/lib/*.so*` + model package directory to the Pi 5 and run:

```bash
LD_LIBRARY_PATH=/path/to/onnxruntime-aarch64/lib \
  ./edgealpr_engine --config /path/to/config.json --intra-op-threads 4 --duration-sec 5
```

Or build and test directly on the Raspberry Pi 5 (native `aarch64`) using the `debug-ort` or `release-ort-gst` preset (`./engine/scripts/test.sh release-ort-gst` automatically selects `.sdk/onnxruntime-aarch64` on `aarch64`).

---

## 7. Verification & Benchmarking

Run from the monorepo root (`/home/fablabnnlh/edgealpr-engine`):

- **Raspberry Pi 5 Prerequisites**:
  ```bash
  sudo apt-get update && sudo apt-get install -y \
    cmake g++ pkg-config python3 valgrind linux-perf \
    libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
    gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav
  sudo sysctl -w kernel.perf_event_paranoid=1
  ```
- **Dual-Mode Benchmark (`ocr.gating: on` vs `off`, warm-up excluded)**:
  ```bash
  ./scripts/bench.sh --config engine/bench/bench_config.json --video engine/bench/bench_clip.mkv --ground-truth engine/bench/ground_truth.json --warmup-sec 5 --out-dir engine/bench/results
  ```
- **Verification Runs** (`sanitizers` delegates strictly to `engine/scripts/test.sh`; third-party suppressions in [tests/suppressions/](tests/suppressions/)):
  ```bash
  ./scripts/verify.sh sanitizers --out-dir engine/bench/results
  ./scripts/verify.sh valgrind --duration-sec 3 --out-dir engine/bench/results
  ./scripts/verify.sh perf --duration-sec 5 --out-dir engine/bench/results
  ```
- **Report Regeneration** (no engine rebuilds, `stdlib`-only Python 3):
  ```bash
  python3 ./scripts/render_report.py --results-dir engine/bench/results --suppressions-dir engine/tests/suppressions --output docs/benchmark-report.md
  ```

# Quickstart & Validation Guide: TensorRT GPU Inference Backend

**Feature**: `006-tensorrt-gpu-backend` | **Date**: 2026-12-09 | **Plan**: [plan.md](plan.md)

## Prerequisites on `fablab-nnlh` Workstation

1. **Resolve NVML Driver/Kernel Mismatch**:
   Currently `fablab-nnlh` runs kernel module `595.99.02` with userspace `nvidia-driver-595-open` `595.112.07`. Reboot the workstation before running GPU builds/tests and verify both Quadro RTX 5000 GPUs (Compute Capability `7.5`) report cleanly:
   ```bash
   nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv
   ```
   Expected output: two `Quadro RTX 5000` rows with `compute_cap = 7.5` and `driver_version = 595.112.07`.

2. **Install CUDA 12.x Toolkit & TensorRT 10.x SDK (for `ENABLE_TENSORRT=ON` only)**:
   - Install CUDA 12.x (`nvcc` / `CUDAToolkit`) and TensorRT 10.x for CUDA 12 Linux `x86_64` (either system packages providing `NvInfer.h`/`NvOnnxParser.h`/`libnvinfer`/`libnvonnxparser`, or unpacked into `.sdk/tensorrt-x64` / exported via `TENSORRT_ROOT`).
   - Record exact versions (`nvcc --version` and `NV_TENSORRT_MAJOR.MINOR.PATCH`) in the verification log.

---

## Scenario 1: Option OFF Build & Startup Gate (No CUDA/TensorRT Required)

1. Run the standard test suite with TensorRT disabled (`ENABLE_TENSORRT=OFF`, default):
   ```bash
   cd /home/fablabnnlh/edgealpr-engine
   ./engine/scripts/test.sh debug-ort
   ```
   **Expected**: All unit, conformance (`FakeBackend` + `OnnxRuntimeBackend`), and integration tests build warning-free (`-Wall -Wextra -Werror -Wpedantic`) and pass 100%.

2. Verify `backend.type: "tensorrt"` is rejected cleanly when built with `ENABLE_TENSORRT=OFF`:
   ```bash
   ./engine/build/debug-ort/edgealpr_engine --config /path/to/tensorrt_config.json
   ```
   **Expected**: Non-zero exit code with stderr containing `"TensorRT support was not compiled in"`.

---

## Scenario 2: Option ON Build & Shared Conformance Suite (`debug-trt`)

1. Build and run unit + conformance + integration tests with `ENABLE_TENSORRT=ON` and `CMAKE_CUDA_ARCHITECTURES=75`:
   ```bash
   cd /home/fablabnnlh/edgealpr-engine
   ./engine/scripts/test.sh debug-trt
   ```
   **Expected**:
   - `test_config` passes (`backend.type: "tensorrt"`, `backend.gpu_index` default `0`, `fp32`/`fp16` accepted, `bf16`/`fp8`/`int8` rejected).
   - `test_tensorrt_backend` passes (valid/invalid `gpu_index`, cold cache miss -> warm cache hit, corrupt/stale cache self-healing rebuild, cache-inside-package rejection).
   - `test_inference_backend_conformance` passes `CONF-01`–`CONF-13` for `FakeBackend`, `TensorRtBackendFp32` (golden FP32 tolerance `atol=1e-4, rtol=1e-3`), and `TensorRtBackendFp16` (documented Turing FP16 tolerance `atol=1e-2, rtol=1e-2`), with zero `NaN`/`Inf` and zero project-code hot-path allocations.

---

## Scenario 3: Engine Cache Hit Timing & Model Package Isolation

1. Start `edgealpr_engine` twice against `engine/configs/tensorrt_fp32_bench.json` with a clean `backend.tensorrt_cache_dir`:
   - **Run 1 (Cold)**: Builds detector & OCR engines from `.sdk/golden-pkg/*.onnx` and writes `.engine` cache files into `backend.tensorrt_cache_dir`. Record startup time `T_cold`.
   - **Run 2 (Warm)**: Reuses cached `.engine` files without ONNX-to-TRT engine build. Record startup time `T_warm` (`T_warm < T_cold`).
2. Confirm zero `.engine` or `.plan` files exist inside `.sdk/golden-pkg/`.
3. Flip bytes in a cached `.engine` file and re-run: confirm the backend logs a warning, discards the corrupt file, rebuilds from the validated ONNX file, and succeeds.

---

## Scenario 4: End-to-End Plate Read Parity on `bench_clip.mkv`

1. Build the optimized workstation benchmark binary (`release-trt-gst`):
   ```bash
   cd /home/fablabnnlh/edgealpr-engine/engine
   cmake --preset release-trt-gst -DONNXRUNTIME_ROOT=/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64
   cmake --build --preset release-trt-gst -j
   ```
2. Run `edgealpr_engine` on `engine/bench/bench_clip.mkv` using:
   - ONNX Runtime CPU (`engine/bench/bench_config.json`)
   - TensorRT FP32 (`engine/configs/tensorrt_fp32_bench.json`)
   - TensorRT FP16 (`engine/configs/tensorrt_fp16_bench.json`)
3. Compare emitted JSONL `plate_text` sets against `engine/bench/ground_truth.json` and between ONNX Runtime and TensorRT FP32/FP16; document any differences.

---

## Scenario 5: Cross-Backend Comparison JSONs & Report Regeneration

1. Collect comparison benchmark JSONs into `engine/bench/results/` using `scripts/bench.sh` on `fablab-nnlh`:
   ```bash
   cd /home/fablabnnlh/edgealpr-engine
   ENGINE_BIN=engine/build/release-trt-gst/edgealpr_engine
   ./scripts/bench.sh --engine-bin "$ENGINE_BIN" --config engine/bench/bench_config.json --backend onnxruntime --warmup-sec 5 --intra-op-threads 1
   ./scripts/bench.sh --engine-bin "$ENGINE_BIN" --config engine/configs/tensorrt_fp32_bench.json --backend tensorrt-fp32 --warmup-sec 5
   ./scripts/bench.sh --engine-bin "$ENGINE_BIN" --config engine/configs/tensorrt_fp16_bench.json --backend tensorrt-fp16 --warmup-sec 5
   ```
2. Regenerate the Markdown benchmark report **without modifying `scripts/render_report.py`**:
   ```bash
   python3 scripts/render_report.py
   ```
   **Expected**: `docs/benchmark-report.md` renders sections for `(fablab-nnlh, onnxruntime)`, `(fablab-nnlh, tensorrt-fp32)`, and `(fablab-nnlh, tensorrt-fp16)` side by side with gated (`on`) and ungated (`off`) metrics.

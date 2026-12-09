# Implementation Plan: TensorRT GPU Inference Backend

**Branch**: `main` (feature `006-tensorrt-gpu-backend`) | **Date**: `2026-12-09` | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/006-tensorrt-gpu-backend/spec.md`

## Summary

Extend `edgealpr-engine` with a TensorRT 10.x (`NvInfer` / `NvOnnxParser`) C++ GPU backend implementing `edgealpr::inference::IInferenceBackend` under `engine/src/backends/tensorrt/` behind CMake option `ENABLE_TENSORRT` (default `OFF`, synchronized with `EDGEALPR_ENABLE_TENSORRT`), paired with preset `debug-trt` alongside `debug-ort` and `CMAKE_CUDA_ARCHITECTURES=75` for the workstation's Turing (`TU104GL [Quadro RTX 5000]`, Compute Capability `7.5`) GPUs. Runtime configuration (`contracts/external-outputs/runtime_config.schema.json` + `edgealpr::io::config`) accepts `backend.type: "tensorrt"` only when compiled with `ENABLE_TENSORRT=ON` (otherwise failing startup with `"TensorRT support was not compiled in"`), selects the GPU via `backend.gpu_index` (default `0`), accepts `fp32` (default) or `fp16` via config, and rejects `bf16`, `fp8`, and `int8` for TensorRT.

All model-package validation (contract version, manifest schema, SHA-256 checksums, charset, and ONNX graph I/O names/shapes/dtypes) completes before any engine build. To guarantee strict single-thread affinity (`load()` and `infer()` on T2 inference thread) without altering pipeline dataflow, tracker, OCR gating, or logging, `core::IFrameProcessor` adds two backend-agnostic no-op lifecycle hooks (`on_thread_start` / `on_thread_stop`), so `TensorRtBackend::load()` calls `cudaSetDevice(backend.gpu_index)` on T2 before any CUDA or TensorRT allocation. On cache miss, the TensorRT ONNX parser builds an engine with one static optimization profile (`min = opt = max` fixed to the configured input size), enables `BuilderFlag::kFP16` only when `precision == fp16`, and writes the serialized plan atomically (`<tmp>` -> `fsync` -> `rename`) into `backend.tensorrt_cache_dir` (never inside the model package) under an integrity-checked key (`model sha256 + TensorRT version + GPU name + compute capability + precision + fixed shape`). `load()` preallocates pinned host I/O buffers (`cudaMallocHost`), device I/O buffers (`cudaMalloc`), and one owned `cudaStream_t`; `infer()` performs zero allocations, zero reshapes, zero exceptions, and synchronizes the stream before returning `TensorViewSet`.

The existing parameterized conformance suite (`tests/conformance/test_inference_backend_conformance.cpp`) is reused for `TensorRtBackend` in FP32 (existing golden tolerance `atol=1e-4, rtol=1e-3`) and FP16 (documented Turing tolerance `atol=1e-2, rtol=1e-2`), and workstation comparison benchmarks for `onnxruntime`, `tensorrt-fp32`, and `tensorrt-fp16` emit standard `benchmark_run` `1.0.0` JSON files consumed by `scripts/render_report.py` without code changes.

**Brief Research Result (GPU/Driver/TensorRT Compatibility)**:
- Verified workstation hardware (`fablab-nnlh`): 2× `NVIDIA TU104GL [Quadro RTX 5000]` (Turing, Compute Capability `7.5`).
- Verified TensorRT 10.x support matrix: TensorRT 10.x (latest CUDA 12.x GA releases `10.15.x` / `10.16.x`, recording exact `NV_TENSORRT_MAJOR.MINOR.PATCH` at build/runtime) officially supports Compute Capability `>= 7.5` (Turing SM 7.5 fully supported for FP32 and FP16 Tensor Cores) and requires NVIDIA Linux driver `>= r535` with CUDA 12.x.
- Installed workstation driver: `nvidia-driver-595-open` (`595.112.07`), which satisfies the driver requirement (`595 >= 535`). However, `fablab-nnlh` currently runs kernel module `595.99.02` against `595.112` NVML userspace (`nvidia-smi` fails with `Driver/library version mismatch`) and lacks `nvcc`/TensorRT packages (`nvidia-cuda-toolkit 12.4.131` is available in apt; TensorRT 10.x for CUDA 12 must be installed or staged under `.sdk/tensorrt-x64`). Rebooting the workstation and installing CUDA 12.x + TensorRT 10.x are prerequisites for executing `debug-trt` and GPU benchmarks ([research.md §R1](research.md#r1--tensorrt-10x-cuda-12x-turing-sm-75-and-installed-driver-compatibility)).

## Technical Context

**Language/Version**: C++17 (`-std=c++17`, `-Wall -Wextra -Werror -Wpedantic`)

**Primary Dependencies**:
- **TensorRT C++ API (`10.x`)** (`NvInfer.h`, `NvOnnxParser.h`, `libnvinfer`, `libnvonnxparser`; latest TensorRT 10.x GA release for CUDA 12.x, exact `NV_TENSORRT_MAJOR.MINOR.PATCH` recorded at build/runtime; gated behind `ENABLE_TENSORRT=ON`, default `OFF`)
- **CUDA Toolkit Runtime (`12.x`)** (`CUDAToolkit`, `CUDA::cudart`, `cuda_runtime_api.h`, with `CMAKE_CUDA_ARCHITECTURES=75`; matching installed CUDA 12.x toolkit)
- **Existing CPU Dependencies**: `ONNXRuntime::ONNXRuntime` (`1.23.2`, optional via `EDGEALPR_ENABLE_ONNXRUNTIME`), `nlohmann_json` (`3.11.3`), standalone FIPS 180-4 SHA-256 (`src/model_package/sha256.cpp`), GStreamer 1.x (optional via `EDGEALPR_ENABLE_GSTREAMER`), GoogleTest `1.14.0`
- **Contracts**: `inference-backend` (`0.1.0` -> `0.2.0` additive `Precision::kFp16`), `model-package` (`0.1.0`), `pipeline-messages` (`0.1.0`), `external-outputs` (`0.3.0` -> `0.4.0` additive `backend.gpu_index` and `fp16` precision)

**Storage**: Local TensorRT serialized `.engine` cache files in configured `backend.tensorrt_cache_dir` (default `$XDG_CACHE_HOME/edgealpr/tensorrt` or `$HOME/.cache/edgealpr/tensorrt`), written atomically via temp file + `fsync` + `rename`, strictly outside `model_package_path`.

**Testing**: GoogleTest + CTest via `./engine/scripts/test.sh <preset>` (`debug-ort` with `ENABLE_TENSORRT=OFF` and `debug-trt` with `ENABLE_TENSORRT=ON`): `test_config`, `test_tensorrt_backend` (device selection, cache hit/miss, corrupt/stale rebuild, isolation), `test_inference_backend_conformance` (`CONF-01`–`CONF-13` for FP32 and FP16 with golden `.npy` tolerances and `operator new` hot-path trap), and `test_tensorrt_startup_and_pipeline`.

**Target Platform**: Linux `x86_64` workstation (`Ubuntu 26.04.1 LTS`, `g++ 15.2.0`, `CMake 4.2.3`, NVIDIA Quadro RTX 5000 Turing `SM_75`) with `ENABLE_TENSORRT=ON`; CPU-only `x86_64` and `aarch64` (Raspberry Pi 5) builds remain clean with `ENABLE_TENSORRT=OFF`.

**Project Type**: Native C++17 static libraries (`edgealpr_core`, `edgealpr_model_package`, `edgealpr_vision`, `edgealpr_tracker`, `edgealpr_backends`, optional `edgealpr_backend_onnxruntime`, optional `edgealpr_backend_tensorrt`, `edgealpr_io`, `edgealpr_capture`) + CLI executable (`edgealpr_engine`).

**Performance Goals**: Zero host/device allocations, zero tensor reshapes, and zero exceptions in `TensorRtBackend::infer()`; pinned host + device transfers synchronized on one owned CUDA stream per `infer()`; measurable warm-cache startup reduction over cold ONNX-to-TRT engine build; recorded comparison metrics for TensorRT FP32, TensorRT FP16, and ONNX Runtime CPU on `engine/bench/bench_clip.mkv`.

**Constraints**: TensorRT/CUDA headers strictly isolated inside `engine/src/backends/tensorrt/`; single-thread affinity (`load()` and `infer()` both on T2); `pipeline` core, `tracker`, `ocr_gate`, `async_log_writer`, and `render_report.py` behavior unchanged; no BF16/FP8/INT8/multi-GPU/dynamic batching/custom plugins/Jetson TRT/in-package engines.

**Scale/Scope**: One new backend module (`src/backends/tensorrt/`), CMake TensorRT finder & `debug-trt` / `release-trt-gst` presets, config & main wiring, conformance suite integration, unit/integration tests, and workstation comparison benchmark runs.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-check after Phase 1 design.*

**Violations Only**: **None** — zero constitutional violations pre-design and post-design across Principles I–X (`Precision::kFp16` and `backend.gpu_index` are backward-compatible `0.x` minor contract additions, and `core::IFrameProcessor::on_thread_start()`/`on_thread_stop()` are backend-agnostic lifecycle hooks preserving Principles III and IV without modifying pipeline logic).

## Project Structure

### Documentation (this feature)

```text
engine/specs/006-tensorrt-gpu-backend/
├── spec.md                              # Feature specification (validated)
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 research & compatibility findings (R1–R7)
├── data-model.md                        # Phase 1 entities, cache envelope, state machine
├── quickstart.md                        # Phase 1 workstation prerequisites & validation runbook
├── checklists/
│   └── requirements.md                  # Spec quality checklist
└── contracts/
    └── module-interfaces.md             # Phase 1 C++, config, cache, CMake, and test contracts
```

### Source Code (repository root `/home/fablabnnlh/edgealpr-engine`)

```text
contracts/
├── CHANGELOG.md                                         # MODIFY: record 0.2.0 inference-backend & 0.4.0 external-outputs
├── inference-backend/inference_backend.hpp              # MODIFY: add Precision::kFp16
└── external-outputs/runtime_config.schema.json          # MODIFY: add backend.gpu_index (default 0) & fp16 precision

engine/
├── CMakeLists.txt                                       # MODIFY: ENABLE_TENSORRT (default OFF), CMAKE_CUDA_ARCHITECTURES=75, edgealpr_backend_tensorrt
├── CMakePresets.json                                    # MODIFY: add debug-trt (configure/build/test) & release-trt-gst presets
├── cmake/
│   └── FindTensorRT.cmake                               # ADD: locate NvInfer.h, NvOnnxParser.h, libnvinfer, libnvonnxparser
├── configs/
│   ├── tensorrt_fp32_bench.json                         # ADD: workstation TensorRT FP32 config for bench_clip.mkv
│   └── tensorrt_fp16_bench.json                         # ADD: workstation TensorRT FP16 config for bench_clip.mkv
├── include/edgealpr/
│   ├── backends/
│   │   └── tensorrt_backend.hpp                         # ADD: Pimpl IInferenceBackend header (zero CUDA/TRT headers)
│   ├── core/
│   │   └── pipeline.hpp                                 # MODIFY: add no-op on_thread_start/on_thread_stop hooks on IFrameProcessor
│   └── io/
│       └── config.hpp                                   # MODIFY: add BackendConfig::gpu_index (default 0)
├── scripts/
│   └── test.sh                                          # MODIFY: forward TENSORRT_ROOT & LD_LIBRARY_PATH for *trt* presets
├── src/
│   ├── backends/tensorrt/                               # ADD: TensorRT & CUDA headers appear ONLY in this directory
│   │   ├── tensorrt_backend.cpp                         # ADD: CUDA device select, ONNX parse/validate, single profile, pinned+device buffers, stream sync
│   │   ├── trt_engine_cache.hpp                         # ADD: cache key, 88-byte integrity envelope, atomic write declarations
│   │   ├── trt_engine_cache.cpp                         # ADD: sha256+TRTver+GPUname+CC key, verification, atomic tmp+fsync+rename
│   │   └── trt_logger.hpp                               # ADD: nvinfer1::ILogger adapter forwarding warnings/errors
│   ├── core/
│   │   └── pipeline.cpp                                 # MODIFY: invoke IFrameProcessor::on_thread_start/stop on T2 handshake
│   ├── io/
│   │   └── config.cpp                                   # MODIFY: gate "tensorrt" on EDGEALPR_HAS_TENSORRT, parse gpu_index & fp16, reject bf16/fp8/int8
│   └── main.cpp                                         # MODIFY: wire "tensorrt" via T2 deferred-load adapter + gated_mode logging parity
└── tests/
    ├── CMakeLists.txt                                   # MODIFY: wire test_tensorrt_backend, conformance TRT defs, test_tensorrt_startup_and_pipeline
    ├── conformance/
    │   ├── npy_reader.hpp                               # MODIFY: add optional fp16_tolerance to GoldenSuite
    │   ├── npy_reader.cpp                               # MODIFY: parse optional tolerances.fp16 from golden/suite.json
    │   └── test_inference_backend_conformance.cpp       # MODIFY: register TensorRtBackend (FP32 & FP16) in shared suite with per-precision tolerance
    ├── integration/
    │   └── test_tensorrt_startup_and_pipeline.cpp       # ADD: end-to-end cache hit/miss timing, plate parity, invalid GPU index tests
    └── unit/
        ├── test_config.cpp                              # MODIFY: test ENABLE_TENSORRT ON/OFF gating, gpu_index, fp16/bf16/fp8/int8 checks
        └── test_tensorrt_backend.cpp                    # ADD: unit tests for cache key, corruption/staleness rebuild, package isolation, bad device

scripts/
└── bench.sh                                             # MODIFY: locate release-trt-gst binary & pass TENSORRT_ROOT lib path cleanly

# Explicitly UNCHANGED modules:
# - engine/src/tracker/* (plate tracker)
# - engine/src/vision/* (preprocessor, detector/OCR postprocess, ocr_gate, alpr_inference_stage)
# - engine/src/io/log_writer/* and engine/src/io/jsonl_writer.cpp (logging)
# - scripts/render_report.py (benchmark Markdown report generator)
```

**Structure Decision**: Single native C++17 monorepo engine layout extended cleanly with `engine/src/backends/tensorrt/` and Pimpl public header `engine/include/edgealpr/backends/tensorrt_backend.hpp`, matching `onnxruntime/`'s exact target isolation pattern.

## Complexity Tracking

None — zero constitution violations.

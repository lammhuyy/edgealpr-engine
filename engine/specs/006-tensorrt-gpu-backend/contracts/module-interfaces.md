# Phase 1 Module & Interface Contracts: TensorRT GPU Inference Backend

**Feature**: `006-tensorrt-gpu-backend` | **Date**: 2026-12-09 | **Plan**: [plan.md](plan.md)

## 1. Contract B — `inference-backend` (`0.1.0` -> `0.2.0` Minor Additive Update)

- **File**: `contracts/inference-backend/inference_backend.hpp`
- **Additive Changes**:
  - Extend `enum class Precision : std::uint8_t` with `kFp16`:
    - `kFp32 = 0`
    - `kInt8 = 1`
    - `kFp16 = 2`
  - Preserve `kContractVersion`, `Shape`, `TensorSpec`, `ModelSpec` (including existing `cache_dir`), `TensorView`, `TensorViewSet`, `BackendInfo`, and `IInferenceBackend` binary/source compatibility unchanged.
- **TensorRT `BackendInfo` Contract**:
  - `backend_name`: `"tensorrt"`
  - `precision`: `Precision::kFp32` or `Precision::kFp16`
  - `device`: `"cuda:<gpu_index>"` (e.g., `"cuda:0"` or `"cuda:1"`)
- **Shape Contract (`input_shape()`, `output_shapes()`)**:
  - Returns concrete fixed shapes after `load()` (with any dynamic `-1` axis resolved to `fixed_dynamic_batch`).

## 2. Public Backend Header (`engine/include/edgealpr/backends/tensorrt_backend.hpp`)

- **Isolation Rule**: Must include only standard C++17 headers (`<cstddef>`, `<cstdint>`, `<memory>`, `<string>`, `<vector>`) and `"inference_backend.hpp"`. Zero CUDA (`<cuda_runtime_api.h>`) or TensorRT (`<NvInfer.h>`, `<NvOnnxParser.h>`) headers may appear outside `engine/src/backends/tensorrt/`.
- **Public API**:
  - `struct TensorRtBackendConfig`:
    - `int gpu_index = 0;`
    - `std::string cache_dir{};`
    - `std::int64_t fixed_dynamic_batch = 1;`
    - `std::size_t workspace_pool_bytes = 256u * 1024u * 1024u;`
  - `class TensorRtBackend final : public inference::IInferenceBackend` (Pimpl `std::unique_ptr<Impl>`):
    - `explicit TensorRtBackend(TensorRtBackendConfig config = {});`
    - `~TensorRtBackend() override;` (and non-copyable, movable)
    - `inference::Status load(const inference::ModelSpec& spec) override;`
    - `inference::Result<inference::TensorViewSet> infer(const inference::TensorView& input) override;`
    - `inference::BackendInfo info() const override;`
    - `inference::Shape input_shape() const noexcept override;`
    - `std::vector<inference::Shape> output_shapes() const override;`
    - Diagnostic non-hot-path inspection helpers (for startup logging and cache unit/integration tests):
      - `[[nodiscard]] bool loaded_from_cache() const noexcept;`
      - `[[nodiscard]] double last_load_ms() const noexcept;`
      - `[[nodiscard]] std::string resolved_cache_path() const;`

## 3. Contract D — `external-outputs` (`0.3.0` -> `0.4.0` Minor Additive Update)

- **Files**: `contracts/external-outputs/runtime_config.schema.json`, `contracts/CHANGELOG.md`, `engine/include/edgealpr/io/config.hpp`, `engine/src/io/config.cpp`
- **`backend` Object Properties**:
  - `type`: `"onnxruntime" | "tensorrt" | "fake"`
    - Compile-time gate: `config.cpp` accepts `"tensorrt"` **only** when compiled with `EDGEALPR_HAS_TENSORRT=1` (`ENABLE_TENSORRT=ON`). Otherwise `load_runtime_config_from_string` / `load_runtime_config_from_file` returns `ok = false` with message `"Unsupported backend.type 'tensorrt': TensorRT support was not compiled in"`.
  - `precision`: `"fp32" | "fp16" | "int8"`
    - `"bf16"` and `"fp8"` remain invalid and rejected loudly.
    - `"tensorrt"` accepts `"fp32"` (default) and `"fp16"`, and rejects `"int8"` with diagnostic naming `"fp32"` and `"fp16"` as the only supported TensorRT precisions.
    - `"onnxruntime"` and `"fake"` accept `"fp32"` and `"int8"`, and reject `"fp16"`.
  - `gpu_index`: integer `>= 0` (default `0`). Optional legacy `device_id` remains accepted as fallback alias when `gpu_index` is absent; conflicting values fail loudly.
  - `tensorrt_cache_dir`: optional non-empty string. When both `tensorrt_cache_dir` and `model_package_path` are present, `config.cpp` or `TensorRtBackend::load()` rejects `tensorrt_cache_dir` if it resolves inside `model_package_path`.

## 4. Core Stage Lifecycle Hook (`engine/include/edgealpr/core/pipeline.hpp`)

- **Backend-Agnostic Addition to `core::IFrameProcessor`**:
  - `virtual bool on_thread_start(std::string* error_out) { (void)error_out; return true; }`
  - `virtual void on_thread_stop() noexcept {}`
- **Pipeline Contract (`src/core/pipeline.cpp`)**:
  - In `Pipeline::start()`, `t2_inference` executes thread pinning **and** `processor_->on_thread_start(&init_err)` before signaling `p2` and before `Pipeline::start()` releases/starts `t1_capture` (or throws `std::runtime_error` after joining all threads if `on_thread_start` returns `false`).
  - `Pipeline::run_inference()` calls `processor_->on_thread_stop()` before exiting `T2` so GPU resources allocated on `T2` are torn down on `T2`.
  - `Pipeline`, `AlprInferenceStage`, `Tracker`, `OcrGate`, and `AsyncLogWriter` undergo zero algorithmic or dataflow changes.

## 5. Engine Cache & Build/Test Contracts

- **Engine Cache Contract (`src/backends/tensorrt/trt_engine_cache.*`)**:
  - Key fields: `model_sha256`, `trt_version` (`NV_TENSORRT_MAJOR.MINOR.PATCH` + runtime library version), sanitized `gpu_name`, `compute_capability` (`major.minor`), `precision` (`fp32`|`fp16`), and `fixed_input_shape`.
  - File format: 88-byte little-endian header (`magic="EALPRTRT"`, `format_version=1`, `reserved=0`, `key_sha256[32]`, `payload_sha256[32]`, `payload_size(uint64)`) + serialized `IHostMemory` plan bytes.
  - Persistence: written exclusively outside `model_package_path` via `<target>.tmp.<pid>.<tid>` -> flush + `fsync` -> atomic `rename`.
  - Invalidation: any mismatch in magic, version, `key_sha256`, `file_size`, `payload_sha256`, deserialization, or engine I/O tensor signatures triggers a diagnostic log and clean rebuild from ONNX.
- **CMake & Preset Contract**:
  - `option(ENABLE_TENSORRT "Enable TensorRT backend" OFF)` (synced with `EDGEALPR_ENABLE_TENSORRT`).
  - When `ON`: `set(CMAKE_CUDA_ARCHITECTURES 75)` (default if unset), `find_package(CUDAToolkit REQUIRED)`, `find_package(TensorRT REQUIRED)` via `cmake/FindTensorRT.cmake` (`TensorRT::TensorRT` + `CUDA::cudart` linked `PRIVATE` on `edgealpr_backend_tensorrt`).
  - Presets in `engine/CMakePresets.json`: `debug-trt` (configure/build/test, inheriting `debug`, `ENABLE_TENSORRT=ON`, `CMAKE_CUDA_ARCHITECTURES=75`) and `release-trt-gst` (configure/build, inheriting `release-ort-gst`, `ENABLE_TENSORRT=ON`, `CMAKE_CUDA_ARCHITECTURES=75`).
  - Test runner: `./engine/scripts/test.sh <preset>` works identically for `debug-ort` (Option OFF) and `debug-trt` (Option ON).
- **Conformance & Benchmark Contracts**:
  - `test_inference_backend_conformance` runs `CONF-01`–`CONF-13` against `FakeBackend`, `OnnxRuntimeBackend` (when enabled), `TensorRtBackendFp32` (when enabled), and `TensorRtBackendFp16` (when enabled).
  - FP32 tolerance: existing `suite.fp32_tolerance` (`atol = 1e-4, rtol = 1e-3`).
  - FP16 tolerance: optional `suite.fp16_tolerance` read from `golden/suite.json` (`tolerances.fp16`), defaulting to documented Turing SM 7.5 tolerance `{atol = 1e-2, rtol = 1e-2}`.
  - Benchmark JSON files (`engine/bench/results/bench_<host>_<backend>_gating-{on,off}.json`): exact `benchmark_run` `1.0.0` schema consumed unchanged by `scripts/render_report.py`.

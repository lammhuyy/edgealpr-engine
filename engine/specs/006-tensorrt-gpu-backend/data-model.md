# Phase 1 Data Model: TensorRT GPU Inference Backend

**Feature**: `006-tensorrt-gpu-backend` | **Date**: 2026-12-09 | **Plan**: [plan.md](plan.md)

## 1. Contract B Precision & Model Specification (`inference_backend.hpp`)

- **`inference::Precision`** (additive minor extension to Contract B `0.1.0` -> `0.2.0`):
  - `kFp32 = 0` — IEEE-754 single precision (default for ONNX Runtime and TensorRT).
  - `kInt8 = 1` — 8-bit integer quantized ONNX models (supported by ONNX Runtime; **rejected** by TensorRT backend since GPU INT8 is out of scope).
  - `kFp16 = 2` — IEEE-754 half-precision kernel execution on Turing Tensor Cores (supported by TensorRT backend; built from validated FP32 ONNX graph with `BuilderFlag::kFP16`).
  - `bf16` and `fp8` are **not** represented in `Precision` and are rejected during config parsing/validation.
- **`inference::ModelSpec`**:
  - `model_path` (validated regular `.onnx` file inside model package)
  - `expected_sha256` (64-char lowercase hex SHA-256 of `model_path`)
  - `precision` (`Precision::kFp32` or `Precision::kFp16` for TensorRT)
  - `input` (`TensorSpec`: name, rank, dims with `-1` on dynamic axis `0`, dtype)
  - `outputs` (`std::vector<TensorSpec>`, 1..`kMaxOutputTensors`)
  - `cache_dir` (optional override for local TensorRT engine cache directory; never inside the model package directory)

## 2. Runtime Configuration Entities (`edgealpr::io::BackendConfig`)

| Field | Type | Default | Validation Rules |
| --- | --- | --- | --- |
| `type` | `std::string` | required | Allowed enum: `"onnxruntime"`, `"tensorrt"`, `"fake"`. When `EDGEALPR_HAS_TENSORRT` is not defined (`ENABLE_TENSORRT=OFF`), `"tensorrt"` MUST fail startup immediately with `"Unsupported backend.type 'tensorrt': TensorRT support was not compiled in"`. |
| `precision` | `inference::Precision` | required (`fp32`) | JSON allowed strings: `"fp32"`, `"fp16"`, `"int8"`. `"bf16"` / `"fp8"` / unknown values fail immediately. Matrix check: `"tensorrt"` accepts only `"fp32"` or `"fp16"` (rejects `"int8"`); `"onnxruntime"` and `"fake"` accept `"fp32"` or `"int8"` (reject `"fp16"` unless supported). |
| `gpu_index` | `std::uint32_t` | `0` | Canonical field in `backend.gpu_index` (non-negative integer). Legacy `backend.device_id` accepted as an alias when `gpu_index` is omitted; specifying both with differing values fails loudly. Validated via `cudaGetDeviceCount()` during `load()` on the inference thread. |
| `tensorrt_cache_dir` | `std::optional<std::string>` | `std::nullopt` | Non-empty string if present. Falls back to `$XDG_CACHE_HOME/edgealpr/tensorrt` or `$HOME/.cache/edgealpr/tensorrt` (or `$TMPDIR/edgealpr/tensorrt` if neither env var is set). Rejected if lexically/canonically inside `model_package_path`. |

## 3. TensorRT Backend Configuration & Lifecycle (`edgealpr::backends`)

### `TensorRtBackendConfig`

| Field | Type | Default | Purpose |
| --- | --- | --- | --- |
| `gpu_index` | `int` | `0` | Zero-based CUDA device index passed to `cudaSetDevice()`. Must be `>= 0` and `< device_count`. |
| `cache_dir` | `std::string` | `""` | Explicit local engine cache directory; overrides `ModelSpec::cache_dir` when non-empty; falls back to user cache dir if both empty. |
| `fixed_dynamic_batch` | `std::int64_t` | `1` | Concrete positive batch size used to fix any `-1` batch dimension declared in `ModelSpec` (`1` for pipeline single-frame/crop execution; set to `.npy` batch size such as `2` in golden conformance). |
| `workspace_pool_bytes` | `std::size_t` | `256 MiB` | `nvinfer1::MemoryPoolType::kWORKSPACE` cap configured on `IBuilderConfig` during cold engine builds. |

### `TensorRtBackend` State Machine

```text
[Unloaded]
   │  load(spec) [called on T2 inference thread]
   ▼
[ValidatingSpecAndPackage]
   ├──(missing/non-regular file, empty/mismatch sha256, precision!=fp32|fp16, bad shape, cache inside pkg)──▶ [Unloaded] (Status error)
   ▼
[SelectingCudaDevice]
   ├──(gpu_index < 0 || gpu_index >= cudaGetDeviceCount() || cudaSetDevice error)──▶ [Unloaded] (kInvalidArgument / kBackendError)
   ▼
[ComputingCacheKeyAndCheckingCache]
   ├──(cache hit && header/sha256/deserialization/I-O metadata valid)──▶ [PreallocatingBuffersAndWarmup]
   │
   └──(cache miss OR stale key OR corrupt header/payload OR deserialize failure)
         ▼
   [ParsingAndValidatingOnnx]
         ├──(ONNX parse failure OR graph name/rank/shape/dtype != ModelSpec)──▶ [Unloaded] (kShapeMismatch / kDTypeMismatch / kBackendError)
         ▼
   [BuildingEngineAndWritingCache] (single profile min=opt=max; kFP16 iff precision==kFp16; atomic tmp+fsync+rename)
         ├──(build or cache-write I/O failure)──▶ [Unloaded] (kBackendError)
         ▼
[PreallocatingBuffersAndWarmup] (pinned host I/O + device I/O + 1 cudaStream_t + setTensorAddress + 1 warmup enqueueV3)
   ├──(CUDA/TRT allocation or warmup failure)──▶ [Unloaded] (kBackendError)
   ▼
[Ready] ──▶ infer(input) [zero alloc, zero reshape, no-throw, H2D -> enqueueV3 -> D2H -> cudaStreamSynchronize]
   │
   └──(~TensorRtBackend() / reset_state())──▶ [Destroyed] (RAII releases context, engine, runtime, stream, device/host buffers)
```

## 4. Engine Cache Key & Binary Envelope (`src/backends/tensorrt/trt_engine_cache.*`)

### `EngineCacheKeyInputs`

| Field | Source | Example |
| --- | --- | --- |
| `model_sha256` | Validated `ModelSpec::expected_sha256` (verified via `sha256_file`) | `7df5423d02d07f31...` |
| `trt_version` | `NV_TENSORRT_MAJOR.NV_TENSORRT_MINOR.NV_TENSORRT_PATCH` + runtime `getInferLibVersion()` | `10.15.1.29` |
| `gpu_name` | `cudaDeviceProp::name` sanitized for path/key safety | `Quadro_RTX_5000` |
| `compute_capability` | `cudaDeviceProp::major` + `.` + `cudaDeviceProp::minor` | `7.5` |
| `precision` | `fp32` or `fp16` | `fp16` |
| `fixed_input_shape` | Concrete fixed input tensor descriptor (name, dtype, concrete dims) | `images:float32:1x3x16x16` |

- **Canonical Key String**:
  `v1|sha256=<model_sha256>|trt=<trt_version>|gpu=<gpu_name>|cc=<compute_capability>|prec=<precision>|in=<fixed_input_shape>`
- **Key Hash (`key_sha256`)**: 32-byte raw SHA-256 digest of the canonical key string.
- **Cache Filename**: `<model_sha256[0..15]>_<key_sha256_hex[0..15]>.engine`

### `EngineCacheHeader` (88 Bytes, Little-Endian)

| Offset | Size | Field | Validation Rule |
| --- | --- | --- | --- |
| `0` | 8 | `magic` | Exact ASCII `"EALPRTRT"` |
| `8` | 4 | `format_version` | Must equal `1` |
| `12` | 4 | `reserved` | Must equal `0` |
| `16` | 32 | `key_sha256` | Must match computed `key_sha256` byte-for-byte |
| `48` | 32 | `payload_sha256` | Must match `sha256_bytes(payload)` byte-for-byte |
| `80` | 8 | `payload_size` | Must be `> 0` and equal `file_size - 88` *(88 bytes total header)* |

*(Note: 8 + 4 + 4 + 32 + 32 + 8 = 88 bytes total binary header immediately followed by `payload_size` serialized TensorRT plan bytes.)*

## 5. Preallocated GPU & Host Buffer Set (`TensorRtBackend::Impl`)

- **Owned CUDA Stream**: `cudaStream_t` wrapped in RAII `CudaStreamDeleter`, created once in `load()`, destroyed in `reset_state()`.
- **Input Buffer Pair**:
  - `pinned_host_input` (`cudaMallocHost` of `fixed_input_bytes`)
  - `device_input` (`cudaMalloc` of `fixed_input_bytes`)
- **Output Buffer Array** (1..`kMaxOutputTensors`):
  - `pinned_host_outputs[i]` (`cudaMallocHost` of `fixed_output_bytes[i]`)
  - `device_outputs[i]` (`cudaMalloc` of `fixed_output_bytes[i]`)
  - `cached_views.tensors[i]` pointing to `pinned_host_outputs[i]`, exact `fixed_output_bytes[i]`, concrete `Shape`, `DataType`, and tensor name.
- **Lifetime Invariant**: `TensorViewSet` returned by `infer()` points exclusively to `pinned_host_outputs[i]`, which remain untouched until the next `infer()` call or `TensorRtBackend` destruction because `cudaStreamSynchronize(stream)` completes before `infer()` returns.

## 6. Conformance Tolerance & Benchmark Comparison Entities

- **`edgealpr::testing::GoldenSuite`** (`tests/conformance/npy_reader.hpp`):
  - `fp32_tolerance`: `{atol: 1e-4, rtol: 1e-3}` (from `golden/suite.json`)
  - `fp16_tolerance`: `std::optional<GoldenTolerance>` parsed from `suite.json` `"tolerances"."fp16"`; defaults to documented Turing SM 7.5 tolerance `{atol: 1e-2, rtol: 1e-2}` when absent.
  - `int8_tolerance`: optional `{atol: 1e-2, rtol: 5e-2}` (used by ONNX Runtime only).
- **Benchmark Comparison JSONs** (`engine/bench/results/bench_<host>_<backend>_gating-{on,off}.json`):
  - Existing `benchmark_run` `1.0.0` schema (`host_name`, `cpu_arch`, `backend`, `gating_mode`, `hardware`, `software`, `clip`, `warmup`, `metrics`).
  - Workstation comparison `backend` tags: `"onnxruntime"`, `"tensorrt-fp32"`, `"tensorrt-fp16"`.

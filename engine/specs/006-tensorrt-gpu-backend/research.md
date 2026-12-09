# Phase 0 Research: TensorRT GPU Inference Backend

**Feature**: `006-tensorrt-gpu-backend` | **Date**: 2026-12-09 | **Spec**: [spec.md](spec.md)

## Observed Workstation Environment (`fablab-nnlh`)

- **OS / Kernel / Toolchain**: Ubuntu 26.04.1 LTS (`resolute`), `x86_64`, running kernel `7.0.0-44-generic` (with `7.0.0-48-generic` installed), `g++ 15.2.0` (`Ubuntu 15.2.0-16ubuntu1`), `CMake 4.2.3`.
- **GPU Hardware (`lspci`)**: 2× `NVIDIA Corporation TU104GL [Quadro RTX 5000] (rev a1)`, Turing architecture, Compute Capability `7.5` (`SM_75`), FP16 Tensor Cores, no hardware BF16 or FP8 units.
- **NVIDIA Driver State**: Kernel module loaded is `595.99.02` (`NVIDIA UNIX Open Kernel Module`), while userspace driver packages are `nvidia-driver-595-open` `595.112.07-0ubuntu0.26.04.1`. Because the host has not yet rebooted into the updated driver/kernel, `nvidia-smi` currently reports `Failed to initialize NVML: Driver/library version mismatch (NVML library version: 595.112)`. Rebooting aligns kernel module and userspace NVML at `595.112.07`.
- **CUDA Toolkit & TensorRT SDK State**: Not currently installed on the host (`nvcc` absent, `/usr/local/cuda*` absent, `libnvinfer-dev` absent; Ubuntu `resolute/multiverse` offers `nvidia-cuda-toolkit 12.4.131~12.4.1-8`). Installing CUDA 12.x (`12.4`–`12.9`) and a TensorRT 10.x CUDA 12 Linux `x86_64` SDK (system package or unpacked into `.sdk/tensorrt-x64`) is an operational prerequisite before running the `debug-trt` build and conformance suite.

---

## R1 — TensorRT 10.x, CUDA 12.x, Turing (SM 7.5), and Installed Driver Compatibility

- **Decision**: Target the **TensorRT 10.x C++ API** (latest TensorRT 10.x GA release built for CUDA 12.x, e.g., `10.15.x` / `10.16.x`, recording the exact `NV_TENSORRT_MAJOR.MINOR.PATCH` header/runtime version in build logs and cache keys) paired with **CUDA 12.x** matching the installed toolkit and `CMAKE_CUDA_ARCHITECTURES=75`.
- **Rationale**:
  - NVIDIA TensorRT 10.x officially supports **Compute Capability 7.5 and later** (Volta `7.0` and older were deprecated/dropped in 10.x, while Turing `7.5` remains a first-class supported baseline across 10.0 through 10.16 for FP32 and FP16 Tensor Core acceleration).
  - TensorRT 10.x builds for CUDA 12.x require NVIDIA Linux driver **r535 or newer**. The workstation's installed driver branch (`595.x` — `595.112.07` once rebooted) exceeds the minimum r535 requirement and supports both `TU104GL [Quadro RTX 5000]` GPUs.
  - Because `TU104GL` (Turing `SM_75`) lacks native BF16 and FP8 tensor-core instructions, offering only `fp32` (default) and `fp16` (via runtime config) matches the hardware capabilities directly; `bf16`, `fp8`, and `int8` are rejected at startup.
- **Alternatives Considered**:
  - *TensorRT 8.6*: Rejected because `enqueueV2`, implicit-batch APIs, and `maxWorkspaceSize` are deprecated/removed in TensorRT 10.x.
  - *TensorRT-RTX*: Rejected because portable-by-default configurations omit Turing SM 7.5 optimizations unless specially flagged, whereas standard TensorRT 10.x supports Turing natively.
  - *TensorRT 11.x*: Rejected because the specification explicitly targets TensorRT 10.x and 11.x removes additional 10.x transitional APIs.

---

## R2 — CMake Option (`ENABLE_TENSORRT`), `FindTensorRT.cmake`, and Presets (`debug-trt`)

- **Decision**:
  - Provide CMake option `ENABLE_TENSORRT` (default `OFF`) and synchronize it cleanly with `EDGEALPR_ENABLE_TENSORRT` (`EDGEALPR_ENABLE_TENSORRT` defaults to `${ENABLE_TENSORRT}` or vice versa so `-DENABLE_TENSORRT=ON` and `-DEDGEALPR_ENABLE_TENSORRT=ON` both work identically, with `OFF` as default).
  - Set `CMAKE_CUDA_ARCHITECTURES=75` whenever `ENABLE_TENSORRT` is `ON` (and in `debug-trt` / `release-trt-gst` presets).
  - Use `find_package(CUDAToolkit REQUIRED)` (no `enable_language(CUDA)` needed since all host-side backend code is `.cpp` calling CUDA Runtime `cudart` + TensorRT `NvInfer`/`NvOnnxParser` C++ APIs) and a dedicated `engine/cmake/FindTensorRT.cmake` locating `NvInfer.h`, `NvOnnxParser.h`, `nvinfer`, and `nvonnxparser` from `TENSORRT_ROOT` (cache or env, defaulting to `.sdk/tensorrt-x64` if present) or system paths, exporting `TensorRT::TensorRT` with `INTERFACE_INCLUDE_DIRECTORIES` marked `SYSTEM`.
  - Keep `TensorRT::TensorRT` and `CUDA::cudart` strictly `PRIVATE` inside target `edgealpr_backend_tensorrt` (built only when `ENABLE_TENSORRT` is `ON`) and expose `EDGEALPR_HAS_TENSORRT=1` only to `edgealpr_io` (for config-loader build-flag gating), `edgealpr_engine`, `test_config`, `test_inference_backend_conformance`, `test_tensorrt_backend`, and `test_tensorrt_startup_and_pipeline`.
  - Add `debug-trt` configure/build/test presets (inheriting `debug`, setting `ENABLE_TENSORRT=ON`, `EDGEALPR_ENABLE_TENSORRT=ON`, `CMAKE_CUDA_ARCHITECTURES=75`) alongside `debug-ort`, plus `release-trt-gst` (`EDGEALPR_ENABLE_ONNXRUNTIME=ON`, `ENABLE_TENSORRT=ON`, `EDGEALPR_ENABLE_GSTREAMER=ON`, `CMAKE_CUDA_ARCHITECTURES=75`) for full file-clip workstation benchmarks.
  - Extend `engine/scripts/test.sh` to accept any preset (already takes `${1:-debug-ort}`), forwarding `TENSORRT_ROOT` and adding `${TENSORRT_ROOT}/lib` (and CUDA toolkit `lib64` if present) to `LD_LIBRARY_PATH` only when present, leaving `ENABLE_TENSORRT=OFF` runs completely unaffected on hosts with no CUDA/TensorRT installed.
- **Rationale**: Mirrors `cmake/FindONNXRuntime.cmake` and `debug-ort` conventions, keeps `-Wall -Wextra -Werror -Wpedantic` clean by treating third-party TensorRT/CUDA headers as system includes, and guarantees zero CUDA/TensorRT toolchain requirements when `ENABLE_TENSORRT=OFF`.
- **Alternatives Considered**:
  - *Enabling `CUDA` language unconditionally in `project()`*: Rejected because it breaks builds on CPU-only machines and Raspberry Pi 5 where `nvcc` is absent.
  - *Compiling `src/backends/tensorrt/` stubs when `OFF`*: Rejected; better to skip building `edgealpr_backend_tensorrt` altogether when `OFF` and gate `backend.type == "tensorrt"` in `edgealpr_io` (`config.cpp`) via `EDGEALPR_HAS_TENSORRT`.

---

## R3 — Single-Thread Affinity (`load()` and `infer()` on Inference Thread T2) Without Changing Pipeline Logic

- **Decision**:
  - Leave `src/tracker/`, `src/vision/`, `src/io/log_writer/`, `src/io/jsonl_writer.cpp`, and `Pipeline`'s capture/inference/output queue & pool mechanics completely unchanged.
  - Add two minimal backend-agnostic no-op virtual lifecycle hooks to `edgealpr::core::IFrameProcessor` (`include/edgealpr/core/pipeline.hpp`):
    - `virtual bool on_thread_start(std::string* error_out) { (void)error_out; return true; }`
    - `virtual void on_thread_stop() noexcept {}`
  - In `Pipeline::run_inference()` (`src/core/pipeline.cpp`), invoke `processor_->on_thread_start(&t2_err)` right after T2 thread pinning succeeds, report any failure through the `Pipeline::start()` startup handshake promise BEFORE `Pipeline::start()` spawns/releases T1 capture (so startup still fails loudly before processing any frames), and invoke `processor_->on_thread_stop()` on T2 before T2 exits.
  - In `src/main.cpp`, when `cfg.backend.type == "tensorrt"`, construct a lightweight local `DeferredTensorRtStage` (`IFrameProcessor` adapter) that performs package loading/validation on `main` (fail-fast before thread launch), then inside `on_thread_start()` (on pinned thread T2) creates the detector and OCR `TensorRtBackend` instances, calls `load()` on both (which calls `cudaSetDevice(backend.gpu_index)` on T2 before any CUDA/TRT allocation), and initializes `AlprInferenceStage`. In `on_thread_stop()`, it resets `AlprInferenceStage` (destroying CUDA streams/buffers/contexts on T2).
  - Update `main.cpp` `lw_cfg.gated_mode` condition from `(cfg.backend.type == "onnxruntime") && cfg.ocr.gating_enabled` to `(cfg.backend.type == "onnxruntime" || cfg.backend.type == "tensorrt") && cfg.ocr.gating_enabled` so TensorRT emits identical finalized-track JSONL plate logs as ONNX Runtime.
- **Rationale**:
  - `cudaSetDevice(device)` sets the CUDA device per host OS thread. On a multi-GPU workstation (2× RTX 5000 here), calling `load()` on the main thread and `infer()` on T2 would violate CUDA thread-device affinity and the strict requirement that `load()` and `infer()` run on the same single inference thread (`T2`).
  - Moving `load()` onto T2 inside `Pipeline::start()`'s synchronous startup handshake preserves fail-loud startup semantics (Constitution VI) without starting frame capture during a cold engine build and without introducing any vendor headers or TensorRT knowledge into `edgealpr_core`.
- **Alternatives Considered**:
  - *Calling `cudaSetDevice()` on every `infer()` call*: Rejected because it adds unnecessary driver runtime overhead on the hot path and violates the explicit requirement that `load()` and `infer()` run on the same inference thread.
  - *Lazy-loading inside the first `process()` call*: Rejected because cold engine build latency or invalid GPU index errors would occur after pipeline startup instead of failing loudly at startup, and T1 would overflow `q1` while T2 builds engines.

---

## R4 — TensorRT 10.x C++ Engine Build, Single Static Profile, and Zero-Allocation `infer()`

- **Decision**:
  - **Device Selection & Validation**: Inside `TensorRtBackend::load(const ModelSpec& spec)`, validate `gpu_index >= 0`, query `cudaGetDeviceCount(&device_count)`, fail loudly (`StatusCode::kInvalidArgument` or `kBackendError`) if `gpu_index >= device_count` or CUDA driver/runtime returns an error, call `cudaSetDevice(gpu_index)`, and query `cudaGetDeviceProperties(&prop, gpu_index)` to capture `gpu_name` (`prop.name`) and `compute_capability` (`prop.major * 10 + prop.minor`, e.g., `75` for Turing).
  - **Model Validation Before Build**: Validate `ModelSpec` fields (non-empty path, regular file, SHA-256 verification via `model_package::sha256_file`, valid shapes, `precision == kFp32 || kFp16`, rejecting `kInt8`/`bf16`/`fp8`, and cache directory containment outside the model package directory) BEFORE any cache lookup or TensorRT engine build.
  - **ONNX Parsing & Graph Validation**: When building on cache miss (or validating an ONNX file before build), create `nvinfer1::IBuilder` -> `createNetworkV2(0U)` (TensorRT 10.x strong/explicit-batch default) -> `nvonnxparser::createParser(*network, logger)` -> `parseFromFile(spec.model_path.c_str(), ...)`. Verify `network->getNbInputs() == 1` and `network->getNbOutputs() == spec.outputs.size()`, and verify every input/output tensor's name, rank, static/dynamic dims, and `nvinfer1::DataType` match `ModelSpec` (`kShapeMismatch` / `kDTypeMismatch`) before configuring the builder.
  - **Single Fixed Optimization Profile**: Resolve any `-1` dimension in `spec.input.shape` (specifically batch axis `0`) to `config.fixed_dynamic_batch` (default `1` for pipeline; `in_npy.shape.dims[0]` in golden conformance). Create one `IOptimizationProfile` with `setDimensions(input_name, OptProfileSelector::kMIN / kOPT / kMAX, fixed_dims)` so `min == opt == max`, eliminating all runtime reshaping and dynamic batching.
  - **Precision Policy**:
    - `Precision::kFp32`: Default builder flags (FP32 kernels).
    - `Precision::kFp16`: Enable `builder_config->setFlag(nvinfer1::BuilderFlag::kFP16)` when `builder->platformHasFastFp16()` is true (supported on RTX 5000 SM 7.5). Keep external network I/O tensor datatypes as declared in the ONNX manifest (`float32`), so `vision::Preprocessor` and `vision::DetectorPostprocessor`/`OcrPostprocessor` stay 100% unchanged and zero-copy float32 views remain valid.
    - Explicitly never set `kBF16`, `kFP8`, or `kINT8`.
  - **Preallocation & Synchronous Stream Execution**:
    - In `load()`, allocate one `cudaStream_t` (`cudaStreamNonBlocking` or default stream owned by backend), pinned host buffers (`cudaMallocHost`) and GPU device buffers (`cudaMalloc`) for the single fixed input tensor and all fixed output tensors.
    - Create `IExecutionContext`, set input shape via `context->setInputShape(input_name, fixed_dims)`, bind every input and output device pointer once via TensorRT 10.x `context->setTensorAddress(name, dev_ptr)`, and run one warm-up `context->enqueueV3(stream)` + `cudaStreamSynchronize(stream)` inside `load()` so any CUDA/TRT lazy workspace initialization finishes before `load()` returns.
    - In `infer(const TensorView& input)`: validate loaded state, non-null pointer, exact dtype, exact rank, exact fixed shape (matching the fixed input shape), and exact `byte_size`; `std::memcpy` input bytes into pinned host input buffer; `cudaMemcpyAsync(..., cudaMemcpyHostToDevice, stream)`; `context->enqueueV3(stream)`; `cudaMemcpyAsync(..., cudaMemcpyDeviceToHost, stream)`; `cudaStreamSynchronize(stream)`; return prebuilt `TensorViewSet` pointing to the pinned host output buffers. Wrap entire `infer()` body in `try/catch (...)` returning `StatusCode::kBackendError` on any CUDA/TRT error so `infer()` never throws and performs zero host/device allocations.
- **Rationale**: TensorRT 10.x uses named tensor addresses (`setTensorAddress`) + `enqueueV3(stream)` exclusively. Binding addresses once in `load()` and synchronizing the owned `cudaStream_t` inside `infer()` satisfies deterministic buffer validity on return, zero hot-path allocations, and zero runtime reshaping.
- **Alternatives Considered**:
  - *CUDA managed memory (`cudaMallocManaged`)*: Rejected due to page-fault latency jitter on the hot path and unpredictable first-touch behavior.
  - *Device-to-host `TensorView` exposing GPU pointers*: Rejected because `vision::DetectorPostprocessor`, `vision::OcrPostprocessor`, and `test_inference_backend_conformance` read `TensorView::data` on the host CPU.

---

## R5 — Keyed Local Engine Cache with Integrity Envelope & Atomic Persistence

- **Decision**:
  - **Cache Directory Resolution & Package Isolation**: Read `backend.tensorrt_cache_dir` from `RuntimeConfig` (forwarded via `ModelSpec::cache_dir` or `TensorRtBackendConfig::cache_dir`). When omitted, default to `$XDG_CACHE_HOME/edgealpr/tensorrt` or `$HOME/.cache/edgealpr/tensorrt` (never inside `model_package_path`). Before creating or reading the cache, canonicalize (or lexically normalize) `cache_dir` and `model_path`'s package parent directory and reject startup with `StatusCode::kInvalidArgument` if `cache_dir` resides inside the model package directory.
  - **Cache Key Composition**: Build a canonical UTF-8 key string containing:
    `v1|<model_sha256>|trt=<NV_TENSORRT_MAJOR>.<NV_TENSORRT_MINOR>.<NV_TENSORRT_PATCH>|gpu=<sanitized_gpu_name>|cc=<major>.<minor>|prec=<fp32|fp16>|in=<tensor_name>:<dtype>:<d0>x<d1>...`
    Hash the canonical key string with `model_package::sha256_bytes()` -> `key_sha256[32]`, and name the cache file `<model_sha256[0..15]>_<key_sha256_hex[0..15]>.engine`.
  - **Binary Cache Envelope & Validation**: Prepend an 80-byte little-endian header to the serialized `IHostMemory` plan:
    `magic[8] = "EALPRTRT"`, `format_version (uint32 = 1)`, `reserved (uint32 = 0)`, `key_sha256[32]`, `payload_sha256[32]`, `payload_size (uint64)`.
    On cache hit candidate:
    1. Verify file exists, size >= 80, and `file_size == 80 + payload_size`.
    2. Verify `magic`, `format_version == 1`, `key_sha256 == expected_key_sha256`, and `sha256_bytes(payload) == payload_sha256`.
    3. Verify `runtime->deserializeCudaEngine(payload, payload_size)` succeeds and engine I/O tensor names, modes, fixed shapes, and dtypes match `ModelSpec`.
    4. If ANY check fails (stale key, truncated/corrupted bytes, incompatible TensorRT/GPU binary), log a clear warning to `stderr` / TRT logger, ignore/remove the invalid entry, rebuild from the validated ONNX file, and write the new cache atomically.
  - **Atomic Write**: Write to `<cache_path>.tmp.<pid>.<tid>`, flush + `::fsync(fd)` + close, and `std::filesystem::rename(tmp_path, cache_path)` (cleaning up `tmp_path` on write error).
- **Rationale**: Using a 32-byte key hash + 32-byte payload SHA-256 envelope guarantees that truncated writes, bit flips, stale TensorRT versions, switched GPUs, or changed fixed shapes are caught deterministically before deserialization, and atomic rename prevents concurrent/interrupted startups from observing half-written `.engine` files.
- **Alternatives Considered**:
  - *Raw `.engine` bytes without header*: Rejected because corrupted or truncated bytes could reach TensorRT's deserializer without clear integrity diagnostics, and key fields could not be verified independently.

---

## R6 — Conformance Suite Reuse & Per-Precision Tolerance

- **Decision**:
  - Keep `engine/tests/conformance/test_inference_backend_conformance.cpp` as the single shared conformance harness (`CONF-01`–`CONF-13`, plus `FakeBackend` `CONF-14`–`CONF-16`).
  - Generalize `CONF-02..04` (startup validation negative tests) and `CONF-09..10` (golden `.npy` numerical conformance) from `OnnxRuntimeBackend`-specific test fixtures into parameterized tests (or a backend factory table) covering every compiled real backend:
    - `OnnxRuntimeBackend` (when `EDGEALPR_HAS_ONNXRUNTIME=1`)
    - `TensorRtBackendFp32` (when `EDGEALPR_HAS_TENSORRT=1`)
    - `TensorRtBackendFp16` (when `EDGEALPR_HAS_TENSORRT=1`)
  - For golden case loading: skip `int8` golden cases for TensorRT (since INT8 is out of scope per spec), and run all `fp32` golden cases (`detector` batch `1`, `ocr` batch `2`) through TensorRT in both `Precision::kFp32` (asserting against `suite.fp32_tolerance` = `atol 1e-4, rtol 1e-3`) and `Precision::kFp16` (asserting against `suite.fp16_tolerance`, defaulting to documented Turing FP16 tolerance `atol = 1e-2, rtol = 1e-2` if `tolerances.fp16` is absent in `golden/suite.json`).
  - For `CONF-13` (allocation trap under `operator new`), apply the same engine-vs-third-party-library `dladdr` classification (`libnvinfer` / `libnvonnxparser` / `libcudart` analogous to `libonnxruntime`) so project/backend wrapper code is asserted to perform strictly `0` heap allocations on `infer()`, while also verifying zero CUDA/host buffer reallocations across 50 warm `infer()` calls.
- **Rationale**: Satisfies Constitution VII and the prompt requirement to reuse the conformance suite unchanged with only the per-precision tolerance parameter added.
- **Alternatives Considered**:
  - *Hardcoding a separate TensorRT conformance binary*: Rejected because it duplicates `CONF-01`–`CONF-13` and diverges from the single parameterized suite mandate.

---

## R7 — Cross-Backend Workstation Comparison JSONs & Report Reuse

- **Decision**:
  - Reuse `scripts/bench.sh` and `scripts/render_report.py` with **zero code changes to `scripts/render_report.py`**.
  - `render_report.py` groups `benchmark_run` `1.0.0` JSON files by `(host_name, backend)` and renders every pair of `gating_mode` (`on`, `off`) found in `engine/bench/results/`. Therefore, running `scripts/bench.sh` on the workstation (`fablab-nnlh`) with:
    1. `--backend onnxruntime` (using `engine/bench/bench_config.json`)
    2. `--backend tensorrt-fp32` (using `engine/configs/tensorrt_fp32_bench.json`)
    3. `--backend tensorrt-fp16` (using `engine/configs/tensorrt_fp16_bench.json`)
    produces six JSON files (`bench_<host>_<backend>_gating-{on,off}.json`) covering latency percentiles (`p50`/`p95`/`p99`), per-stage latency, sustained FPS, CPU utilization, peak RSS, drop counts, OCR calls, and plate accuracy on `engine/bench/bench_clip.mkv`, which `python3 scripts/render_report.py` renders automatically into `docs/benchmark-report.md`.
  - Update `scripts/bench.sh` minimally so it can locate `build/release-trt-gst/edgealpr_engine` (when `--engine-bin` is omitted or passed), exports `TENSORRT_ROOT/lib` if present, includes `--backend` in the recorded `reproduction_command`, and optionally records `tensorrt_version` / `gpu_name` metadata if available without breaking `render_report.py` validation.
- **Rationale**: Zero changes to `scripts/render_report.py` guarantees full compatibility with Feature 005's drop-in JSON reporting contract.
- **Alternatives Considered**:
  - *Adding a GPU-specific schema type in `render_report.py`*: Rejected because the prompt explicitly requires comparison JSONs in the existing format so they appear in the benchmark report without code changes.

---

## Recorded Workstation Verification Results (`2026-12-09`)

- **Host & Hardware**: `fablab-nnlh`, `x86_64` (`Intel Core i9-10900X`, 20 logical cores, 31878 MB RAM), `2× NVIDIA Corporation TU104GL [Quadro RTX 5000]` (Turing, Compute Capability `7.5`).
- **Installed Stack**:
  - NVIDIA Driver: `595.112.07` (`nvidia-driver-595-open`, `nvidia-smi` verified after reboot)
  - CUDA Toolkit: `12.4.131` (`V12.4.131`, `CMAKE_CUDA_ARCHITECTURES=75`)
  - TensorRT SDK: `10.16.1.11` (`NV_TENSORRT_MAJOR=10, MINOR=16, PATCH=1, BUILD=11`, `.sdk/tensorrt-x64`)
  - GStreamer: `1.28.2`, Compiler: `g++ 15.2.0`, CMake: `4.2.3`
- **Cold vs. Warm Engine Cache Startup (`release-trt-gst`, golden detector + OCR)**:
  - **FP32**: Cold `2344.46 ms + 463.63 ms = 2808.09 ms` -> Warm cache hit `296.86 ms + 4.33 ms = 301.19 ms` (~9.3× faster)
  - **FP16**: Cold `6546.50 ms + 1587.60 ms = 8134.10 ms` -> Warm cache hit `280.25 ms + 4.20 ms = 284.45 ms` (~28.6× faster)
- **Conformance & Test Suites**:
  - `./engine/scripts/test.sh debug-trt` (`ENABLE_TENSORRT=ON`): **131 / 131** passed (including `TensorRtBackendFp32` at `atol=1e-4, rtol=1e-3` and `TensorRtBackendFp16` at `atol=1e-2, rtol=1e-2`, zero `NaN`/`Inf`, zero hot-path wrapper allocations).
- **Workstation Comparison Benchmarks (`engine/bench/bench_clip.mkv`, `--warmup-sec 5`, `ocr.gating: on` vs `off`)**:
  - `onnxruntime` (CPU, 1 thread): `on` `457.04 FPS`, `e2e p50/p95/p99 = 0.3564 / 0.4383 / 0.4792 ms`, `stage2 p50 = 0.0497 ms`, `ocr = 9/300`, plates `["2053", "6757", "75"]` (`100%`); `off` `453.65 FPS`, `e2e p50 = 0.4219 ms`, `stage2 p50 = 0.1331 ms`, `ocr = 900/300`, plates `["75"]`.
  - `tensorrt-fp32` (GPU 0): `on` `451.62 FPS`, `e2e p50/p95/p99 = 0.3645 / 0.4874 / 1.0977 ms`, `stage2 p50 = 0.0768 ms`, `ocr = 9/300`, plates `["2053", "6757", "75"]` (`100%`); `off` `454.24 FPS`, `e2e p50 = 0.5489 ms`, `stage2 p50 = 0.2519 ms`, `ocr = 900/300`, plates `["75"]`.
  - `tensorrt-fp16` (GPU 0): `on` `458.26 FPS`, `e2e p50/p95/p99 = 0.3564 / 0.4628 / 1.3271 ms`, `stage2 p50 = 0.0768 ms`, `ocr = 9/300`, plates `["2053", "6757", "75"]` (`100%`); `off` `454.12 FPS`, `e2e p50 = 0.4956 ms`, `stage2 p50 = 0.2519 ms`, `ocr = 900/300`, plates `["75"]`.
  - **Plate-Read Parity**: **100% identical** plate reads (`["2053", "6757", "75"]` gated, `["75"]` ungated) across `onnxruntime`, `tensorrt-fp32`, and `tensorrt-fp16`. (Note: because the golden fixture models are tiny `16×16` / `8×16` test graphs, end-to-end throughput on `bench_clip.mkv` is bounded by GStreamer file decode and host-to-GPU PCIe transfer overhead rather than compute.)

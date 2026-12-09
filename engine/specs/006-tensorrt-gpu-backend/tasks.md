# Tasks: TensorRT GPU Inference Backend

**Input**: Design documents from `/specs/006-tensorrt-gpu-backend/`
**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [module-interfaces.md](contracts/module-interfaces.md), [quickstart.md](quickstart.md)

**Tests**: Test tasks are included because `spec.md` explicitly requires Option-OFF regression verification (`SC-001`), shared conformance suite verification in FP32 and FP16 (`SC-002`), cache hit/rebuild verification (`SC-003`), and end-to-end plate parity verification (`SC-004`).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Which user story this task belongs to (`[US1]`, `[US2]`, `[US3]`)
- Include exact file paths in descriptions (relative to repository root `/home/fablabnnlh/edgealpr-engine`)

## Path Conventions

- **Contracts**: `contracts/`
- **Engine**: `engine/CMakeLists.txt`, `engine/CMakePresets.json`, `engine/cmake/`, `engine/configs/`, `engine/include/`, `engine/scripts/`, `engine/src/`, `engine/tests/`
- **Benchmarking & Docs**: `scripts/`, `docs/`

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: CMake build option `ENABLE_TENSORRT` (default `OFF`), CUDA 12.x + TensorRT 10.x discovery, and preset/test-runner setup.

- [X] T001 Create CMake module to locate TensorRT 10.x headers (`NvInfer.h`, `NvOnnxParser.h`) and libraries (`libnvinfer`, `libnvonnxparser`) from `TENSORRT_ROOT` / `.sdk/tensorrt-x64` or system paths and define imported target `TensorRT::TensorRT` with `SYSTEM` include directories in `engine/cmake/FindTensorRT.cmake`
- [X] T002 Update `engine/CMakeLists.txt` to add `ENABLE_TENSORRT` option (default `OFF`, synchronized with `EDGEALPR_ENABLE_TENSORRT`), set `CMAKE_CUDA_ARCHITECTURES=75`, find `CUDAToolkit` and `TensorRT` only when enabled, add optional `edgealpr_backend_tensorrt` target linking `TensorRT::TensorRT` and `CUDA::cudart` strictly `PRIVATE`, and define `EDGEALPR_HAS_TENSORRT=1` only on `edgealpr_io` and `edgealpr_engine`
- [X] T003 [P] Add `debug-trt` (configure/build/test, `ENABLE_TENSORRT=ON`, `CMAKE_CUDA_ARCHITECTURES=75`) and `release-trt-gst` (configure/build, `EDGEALPR_ENABLE_ONNXRUNTIME=ON`, `ENABLE_TENSORRT=ON`, `EDGEALPR_ENABLE_GSTREAMER=ON`, `CMAKE_CUDA_ARCHITECTURES=75`) presets in `engine/CMakePresets.json`
- [X] T004 [P] Update `engine/scripts/test.sh` to forward `TENSORRT_ROOT` (defaulting to `.sdk/tensorrt-x64` if present) and extend `LD_LIBRARY_PATH` when running `*trt*` presets while leaving `ENABLE_TENSORRT=OFF` runs unaffected on hosts without CUDA/TensorRT

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Minor additive contract extensions (`Precision::kFp16`, `backend.gpu_index`), compile-time config gating, and backend-agnostic T2 thread lifecycle hooks required before any user story can execute.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T005 [P] Add `Precision::kFp16` enumerator to `contracts/inference-backend/inference_backend.hpp` (per [data-model.md](data-model.md): `Precision.kFp32`, `Precision.kInt8`, `Precision.kFp16`) and record minor additive contract updates (`inference-backend` `0.2.0`, `external-outputs` `0.4.0`) in `contracts/CHANGELOG.md`
- [X] T006 [P] Update `contracts/external-outputs/runtime_config.schema.json` to add `backend.gpu_index` and `"fp16"` precision support (per [data-model.md](data-model.md): `BackendConfig.type`, `BackendConfig.precision`, `BackendConfig.gpu_index`, `BackendConfig.tensorrt_cache_dir`)
- [X] T007 [P] Add `gpu_index` field to `edgealpr::io::BackendConfig` in `engine/include/edgealpr/io/config.hpp` (per [data-model.md](data-model.md): `BackendConfig.gpu_index`, `BackendConfig.tensorrt_cache_dir`)
- [X] T008 Implement compile-time `EDGEALPR_HAS_TENSORRT` gating for `backend.type == "tensorrt"`, precision-per-backend validation, `gpu_index`/legacy `device_id` parsing, and `tensorrt_cache_dir` parsing in `engine/src/io/config.cpp` (per [data-model.md](data-model.md): `BackendConfig.type`, `BackendConfig.precision`, `BackendConfig.gpu_index`, `BackendConfig.tensorrt_cache_dir`)
- [X] T009 [P] Add backend-agnostic no-op virtual lifecycle hooks `on_thread_start(std::string* error_out)` and `on_thread_stop() noexcept` to `core::IFrameProcessor` in `engine/include/edgealpr/core/pipeline.hpp`
- [X] T010 Invoke `processor_->on_thread_start()` on Thread T2 during the `Pipeline::start()` handshake before launching T1 capture (failing startup loudly on error) and invoke `processor_->on_thread_stop()` before T2 exits in `engine/src/core/pipeline.cpp`

**Checkpoint**: Foundation ready — user story implementation can now begin.

---

## Phase 3: User Story 1 - GPU Inference via TensorRT Behind Existing Backend Contract (Priority: P1) 🎯 MVP

**Goal**: Enable `ENABLE_TENSORRT` (`OFF` by default) to run detector and OCR models on a single selected NVIDIA RTX 5000 GPU (`backend.gpu_index`, `fp32` default or `fp16` via config) on inference thread T2 with fixed input shapes, preallocated pinned host + device buffers, single CUDA stream sync, zero allocations/exceptions in `infer()`, and zero changes to tracker, OCR gating, or logging—while `ENABLE_TENSORRT=OFF` builds cleanly without CUDA/TensorRT and rejects `"tensorrt"` at startup.

**Independent Test**: Run `./engine/scripts/test.sh debug-ort` (`ENABLE_TENSORRT=OFF`) without GPU toolkits and verify all existing tests pass and `backend.type: "tensorrt"` fails startup with `"TensorRT support was not compiled in"`; then run with `ENABLE_TENSORRT=ON` on the workstation and verify `test_config` and `test_tensorrt_backend` pass for valid/invalid `gpu_index`, `fp32`/`fp16` vs. `bf16`/`fp8`/`int8`, package validation before build, and single-thread `load()`/`infer()` execution.

### Tests for User Story 1

- [X] T011 [P] [US1] Update `engine/tests/unit/test_config.cpp` to verify `"tensorrt"` fails with `"TensorRT support was not compiled in"` when `EDGEALPR_HAS_TENSORRT` is undefined, and passes for `fp32`/`fp16` with valid/default `backend.gpu_index` while rejecting negative `gpu_index` and `bf16`/`fp8`/`int8` when `EDGEALPR_HAS_TENSORRT=1`
- [X] T012 [P] [US1] Create unit tests in `engine/tests/unit/test_tensorrt_backend.cpp` covering invalid/negative/out-of-range `gpu_index`, unsupported `kInt8` precision, missing model file, SHA-256 mismatch, ONNX graph I/O mismatch, FP32/FP16 inference, fixed dynamic batch shape validation, and single-thread affinity

### Implementation for User Story 1

- [X] T013 [P] [US1] Create Pimpl public backend header `engine/include/edgealpr/backends/tensorrt_backend.hpp` defining `TensorRtBackendConfig` and `TensorRtBackend final : public inference::IInferenceBackend` with zero CUDA/TensorRT includes (per [data-model.md](data-model.md): `TensorRtBackendConfig.gpu_index`, `TensorRtBackendConfig.cache_dir`, `TensorRtBackendConfig.fixed_dynamic_batch`, `TensorRtBackendConfig.workspace_pool_bytes`)
- [X] T014 [P] [US1] Create internal non-throwing `nvinfer1::ILogger` adapter in `engine/src/backends/tensorrt/trt_logger.hpp`
- [X] T015 [US1] Implement `TensorRtBackend::load()`, `info()`, `input_shape()`, and `output_shapes()` in `engine/src/backends/tensorrt/tensorrt_backend.cpp`: validate spec/file/SHA-256 before build (per [data-model.md](data-model.md): `ModelSpec.model_path`, `ModelSpec.expected_sha256`, `ModelSpec.precision`, `ModelSpec.input`, `ModelSpec.outputs`, `ModelSpec.cache_dir`), select device via `cudaGetDeviceCount()` and `cudaSetDevice(gpu_index)` on inference thread before any allocation, validate ONNX graph I/O via `nvonnxparser`, configure single static optimization profile (`kMIN == kOPT == kMAX`) using `TensorRtBackendConfig.fixed_dynamic_batch` and `BuilderFlag::kFP16` only for `Precision.kFp16`, preallocate RAII pinned host + device I/O buffers and one `cudaStream_t` (per [data-model.md](data-model.md): `PreallocatedGpuBuffers.pinned_host_input`, `PreallocatedGpuBuffers.device_input`, `PreallocatedGpuBuffers.pinned_host_outputs`, `PreallocatedGpuBuffers.device_outputs`, `PreallocatedGpuBuffers.cached_views`), bind tensor addresses via `setTensorAddress()`, and execute one warm-up `enqueueV3` + `cudaStreamSynchronize`
- [X] T016 [US1] Implement zero-allocation, non-throwing `TensorRtBackend::infer()` in `engine/src/backends/tensorrt/tensorrt_backend.cpp`: validate loaded state, non-null input, exact dtype, exact fixed shape, and byte size; copy to pinned host input, `cudaMemcpyAsync` H2D, `enqueueV3(stream)`, `cudaMemcpyAsync` D2H, `cudaStreamSynchronize(stream)`, and return prebuilt `TensorViewSet` or `Status`/`Result` error
- [X] T017 [US1] Wire `backend.type == "tensorrt"` in `engine/src/main.cpp` via a local `DeferredTensorRtStage` (`IFrameProcessor` adapter) that validates the model package on `main`, constructs/loads detector and OCR `TensorRtBackend` instances and initializes `AlprInferenceStage` inside `on_thread_start()` on T2 (destroying them in `on_thread_stop()` on T2), fails loudly when `EDGEALPR_HAS_TENSORRT` is undefined, and enables `lw_cfg.gated_mode` for both `"onnxruntime"` and `"tensorrt"`
- [X] T018 [US1] Update `engine/tests/CMakeLists.txt` to pass `EDGEALPR_HAS_TENSORRT=1` to `test_config` when enabled and register `test_tensorrt_backend` when `TARGET edgealpr_backend_tensorrt` exists

**Checkpoint**: User Story 1 is independently functional and testable (MVP ready).

---

## Phase 4: User Story 2 - Keyed Local Engine Cache with Self-Healing Rebuild (Priority: P2)

**Goal**: Cache serialized TensorRT engines outside the model package directory, keyed by model SHA-256, TensorRT version, GPU name, compute capability, precision, and fixed input shape; skip builds on valid cache hits, rebuild cleanly on stale or corrupt entries, write atomically, and reject cache directories inside the model package.

**Independent Test**: Run `test_tensorrt_backend` cache tests and start `edgealpr_engine` twice against a validated model package and empty local cache directory on the workstation—verifying cold miss builds and atomically persists `.engine` files outside the package, warm hit skips build with measurably lower startup time, corrupted/stale entries trigger rebuild, and zero engine files ever appear in the model package.

### Tests for User Story 2

- [X] T019 [P] [US2] Extend `engine/tests/unit/test_tensorrt_backend.cpp` with cache tests verifying cold build persistence outside model package, warm cache hit (`loaded_from_cache() == true` and reduced `last_load_ms()`), stale key invalidation (SHA-256/TRT version/GPU/CC/precision/shape), corrupted or truncated `.engine` self-healing rebuild, and startup rejection when `cache_dir` lies inside `model_package_path`

### Implementation for User Story 2

- [X] T020 [P] [US2] Create local engine cache interface in `engine/src/backends/tensorrt/trt_engine_cache.hpp` declaring `EngineCacheKeyInputs`, 88-byte `EngineCacheHeader`, path containment guard, key hashing, verified read, and atomic write (per [data-model.md](data-model.md): `EngineCacheKeyInputs.model_sha256`, `EngineCacheKeyInputs.trt_version`, `EngineCacheKeyInputs.gpu_name`, `EngineCacheKeyInputs.compute_capability`, `EngineCacheKeyInputs.precision`, `EngineCacheKeyInputs.fixed_input_shape`, `EngineCacheHeader.magic`, `EngineCacheHeader.format_version`, `EngineCacheHeader.reserved`, `EngineCacheHeader.key_sha256`, `EngineCacheHeader.payload_sha256`, `EngineCacheHeader.payload_size`)
- [X] T021 [US2] Implement canonical cache key generation, default user cache directory resolution, model-package containment rejection, 88-byte envelope SHA-256 verification, and atomic temp-file + `fsync` + `std::filesystem::rename` persistence in `engine/src/backends/tensorrt/trt_engine_cache.cpp` (per [data-model.md](data-model.md): `EngineCacheKeyInputs.model_sha256`, `EngineCacheKeyInputs.trt_version`, `EngineCacheKeyInputs.gpu_name`, `EngineCacheKeyInputs.compute_capability`, `EngineCacheKeyInputs.precision`, `EngineCacheKeyInputs.fixed_input_shape`, `EngineCacheHeader.magic`, `EngineCacheHeader.format_version`, `EngineCacheHeader.reserved`, `EngineCacheHeader.key_sha256`, `EngineCacheHeader.payload_sha256`, `EngineCacheHeader.payload_size`)
- [X] T022 [US2] Integrate `trt_engine_cache` into `TensorRtBackend::load()` in `engine/src/backends/tensorrt/tensorrt_backend.cpp` (validate model SHA-256 and package containment before cache lookup; verify deserialized engine I/O tensor metadata against `ModelSpec` on hit; log warning, rebuild from validated ONNX, and atomically overwrite on stale/corrupt entry; populate `loaded_from_cache()`, `last_load_ms()`, `resolved_cache_path()`) and add `src/backends/tensorrt/trt_engine_cache.cpp` to `edgealpr_backend_tensorrt` in `engine/CMakeLists.txt`
- [X] T023 [US2] Reject `backend.tensorrt_cache_dir` resolving inside `model_package_path` during runtime config validation in `engine/src/io/config.cpp` (per [data-model.md](data-model.md): `BackendConfig.tensorrt_cache_dir`)

**Checkpoint**: User Stories 1 and 2 are independently functional and testable.

---

## Phase 5: User Story 3 - Golden Conformance Verification and Cross-Backend Benchmark Comparison (Priority: P3)

**Goal**: Pass the shared conformance suite against the golden package in TensorRT FP32 (existing tolerance) and FP16 (documented looser Turing SM 7.5 tolerance), verify end-to-end plate-read parity against ONNX Runtime on `bench_clip.mkv`, collect workstation comparison JSONs for TensorRT FP32, TensorRT FP16, and ONNX Runtime CPU in the existing benchmark report format, and regenerate `docs/benchmark-report.md` without changing `scripts/render_report.py`.

**Independent Test**: Run `./engine/scripts/test.sh debug-trt` verifying `test_inference_backend_conformance` passes `CONF-01`–`CONF-13` for FP32 and FP16 and `test_tensorrt_startup_and_pipeline` passes; run `./scripts/bench.sh` for `onnxruntime`, `tensorrt-fp32`, and `tensorrt-fp16` on `engine/bench/bench_clip.mkv`; and run `python3 scripts/render_report.py` confirming all three workstation configurations appear in `docs/benchmark-report.md` with zero changes to `scripts/render_report.py`.

### Conformance & Integration Tests for User Story 3

- [X] T024 [P] [US3] Add optional `fp16_tolerance` to `GoldenSuite` in `engine/tests/conformance/npy_reader.hpp` and parse optional `"tolerances"."fp16"` from `golden/suite.json` in `engine/tests/conformance/npy_reader.cpp` (per [data-model.md](data-model.md): `GoldenSuite.fp32_tolerance`, `GoldenSuite.fp16_tolerance`, `GoldenSuite.int8_tolerance`)
- [X] T025 [US3] Generalize `CONF-02`–`CONF-04` and `CONF-09`–`CONF-10` and register `TensorRtBackendFp32` and `TensorRtBackendFp16` (under `EDGEALPR_HAS_TENSORRT`) in `engine/tests/conformance/test_inference_backend_conformance.cpp` (setting `TensorRtBackendConfig.fixed_dynamic_batch` from `.npy` batch size, asserting FP32 against `GoldenSuite.fp32_tolerance` and FP16 against `GoldenSuite.fp16_tolerance` with documented Turing fallback `atol=1e-2, rtol=1e-2`, and classifying `libnvinfer`/`libcudart` in `CONF-13`), and wire `edgealpr_backend_tensorrt` + `EDGEALPR_HAS_TENSORRT=1` into `test_inference_backend_conformance` in `engine/tests/CMakeLists.txt`
- [X] T026 [P] [US3] Create workstation benchmark runtime configs `engine/configs/tensorrt_fp32_bench.json` and `engine/configs/tensorrt_fp16_bench.json` for `engine/bench/bench_clip.mkv` and `.sdk/golden-pkg` (per [data-model.md](data-model.md): `BackendConfig.type`, `BackendConfig.precision`, `BackendConfig.gpu_index`, `BackendConfig.tensorrt_cache_dir`)
- [X] T027 [P] [US3] Create integration test `engine/tests/integration/test_tensorrt_startup_and_pipeline.cpp` (registered in `engine/tests/CMakeLists.txt` when `TARGET edgealpr_backend_tensorrt`) testing T2 single-thread `load()`+`infer()`, cold vs. warm startup cache timing, invalid `gpu_index` startup failure, and plate-read parity against ONNX Runtime when both backends are compiled in
- [X] T028 [P] [US3] Update `scripts/bench.sh` minimally to auto-detect `engine/build/release-trt-gst/edgealpr_engine`, export `TENSORRT_ROOT/lib` into `LD_LIBRARY_PATH` if present, and include `--backend` in `reproduction_command` while preserving `benchmark_run` `1.0.0` JSON output (per [data-model.md](data-model.md): `BenchmarkComparisonResult.host_name`, `BenchmarkComparisonResult.cpu_arch`, `BenchmarkComparisonResult.backend`, `BenchmarkComparisonResult.gating_mode`)

### Workstation Execution & Report Regeneration for User Story 3

- [X] T029 [US3] Run `./engine/scripts/test.sh debug-trt` on workstation `fablab-nnlh` (after driver reboot and CUDA 12.x + TensorRT 10.x setup) to verify 100% pass across `test_config`, `test_tensorrt_backend`, `test_inference_backend_conformance` (FP32 + FP16), and `test_tensorrt_startup_and_pipeline`, recording cold vs. warm engine startup times
- [X] T030 [US3] Run end-to-end plate-read parity check and workstation comparison benchmarks via `./scripts/bench.sh` for `--backend onnxruntime`, `--backend tensorrt-fp32`, and `--backend tensorrt-fp16` on `engine/bench/bench_clip.mkv`, storing JSON files in `engine/bench/results/` and reporting any plate-read differences
- [X] T031 [US3] Regenerate `docs/benchmark-report.md` via `python3 scripts/render_report.py` with zero edits to `scripts/render_report.py` and verify all three workstation backend sections (`onnxruntime`, `tensorrt-fp32`, `tensorrt-fp16`) appear cleanly

**Checkpoint**: All three user stories are complete, conformant, benchmarked, and rendered in the report.

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Header/module isolation audit, Option-OFF regression verification, documentation updates, and quickstart validation.

- [X] T032 [P] Audit header isolation across `engine/include/` and `engine/src/{core,tracker,vision,io,model_package}/` confirming zero TensorRT/CUDA headers outside `engine/src/backends/tensorrt/`, and confirm `engine/src/tracker/`, `engine/src/vision/`, `engine/src/io/log_writer/`, `engine/src/io/jsonl_writer.cpp`, and `scripts/render_report.py` have zero modifications
- [X] T033 [P] Run Option-OFF regression tests (`./engine/scripts/test.sh debug-ort` and `./engine/scripts/test.sh debug`) confirming clean build and 100% passing tests with `ENABLE_TENSORRT=OFF` plus startup failure message when passing `backend.type: "tensorrt"` to the Option-OFF binary
- [X] T034 [P] Update `engine/README.md` documenting `ENABLE_TENSORRT`, `debug-trt` / `release-trt-gst` presets, `backend.gpu_index` / `backend.tensorrt_cache_dir`, and the documented Turing SM 7.5 FP16 conformance tolerance
- [X] T035 Execute end-to-end validation steps in `engine/specs/006-tensorrt-gpu-backend/quickstart.md` and record exact installed CUDA 12.x, TensorRT 10.x (`NV_TENSORRT_MAJOR.MINOR.PATCH`), driver version, and cold/warm cache startup measurements in `engine/specs/006-tensorrt-gpu-backend/research.md`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately.
- **Foundational (Phase 2)**: Depends on Setup (`T001`–`T004`) — BLOCKS all user stories (`US1`, `US2`, `US3`).
- **User Story 1 (Phase 3 — P1)**: Depends on Foundational (`T005`–`T010`).
- **User Story 2 (Phase 4 — P2)**: Depends on User Story 1 (`T013`–`T016`) because `trt_engine_cache` integrates into `TensorRtBackend::load()` and `engine/CMakeLists.txt`.
- **User Story 3 (Phase 5 — P3)**: Depends on User Story 1 (`T015`–`T018`) for conformance and User Story 2 (`T022`) for end-to-end cache-backed benchmark runs (`T029`–`T031`); prep tasks `T024`, `T026`, `T028` can run in parallel earlier.
- **Polish (Phase 6)**: Depends on Phases 3–5 completion (`T032`–`T034` can run in parallel before `T035`).

### User Story Dependencies

- **User Story 1 (P1)**: Independent MVP once Phase 2 completes (`T011`–`T018`).
- **User Story 2 (P2)**: Extends `TensorRtBackend::load()` (`T015`) with keyed local caching (`T019`–`T023`); independently testable via cache unit tests and cold/warm runs.
- **User Story 3 (P3)**: Verifies `TensorRtBackend` in the shared conformance suite and compares workstation benchmarks against ONNX Runtime (`T024`–`T031`).

### Within Each User Story

- Tests (`T011`/`T012`, `T019`, `T024`/`T027`) written before or alongside target implementation and verified against `debug-ort` (Option OFF) and `debug-trt` (Option ON).
- Header/interface definitions (`T013`, `T014`, `T020`) before `.cpp` implementations (`T015`/`T016`, `T021`/`T022`).
- Story integration & CMake registration (`T017`/`T018`, `T022`/`T023`, `T025`/`T029`–`T031`) complete each story checkpoint before moving to the next phase.

### Parallel Opportunities

- **Phase 1**: `T003` (`CMakePresets.json`) and `T004` (`engine/scripts/test.sh`) can run in parallel after `T001`/`T002`.
- **Phase 2**: `T005` (`inference_backend.hpp`), `T006` (`runtime_config.schema.json`), `T007` (`config.hpp`), and `T009` (`pipeline.hpp`) touch distinct files and run in parallel before `T008` and `T010`.
- **Phase 3 (US1)**: `T011`, `T012`, `T013`, and `T014` run in parallel before `T015` -> `T016` -> `T017`/`T018`.
- **Phase 4 (US2)**: `T019` and `T020` and `T023` run in parallel before `T021` -> `T022`.
- **Phase 5 (US3)**: `T024`, `T026`, `T027`, and `T028` run in parallel before `T025` -> `T029` -> `T030` -> `T031`.
- **Phase 6**: `T032`, `T033`, and `T034` run in parallel before `T035`.

---

## Parallel Example: User Story 1

```bash
# Launch US1 test & interface tasks in parallel (different files):
Task: "T011 [P] [US1] Update engine/tests/unit/test_config.cpp"
Task: "T012 [P] [US1] Create engine/tests/unit/test_tensorrt_backend.cpp"
Task: "T013 [P] [US1] Create engine/include/edgealpr/backends/tensorrt_backend.hpp"
Task: "T014 [P] [US1] Create engine/src/backends/tensorrt/trt_logger.hpp"

# Then implement backend and wire main + tests:
Task: "T015 [US1] TensorRtBackend::load() in engine/src/backends/tensorrt/tensorrt_backend.cpp"
Task: "T016 [US1] TensorRtBackend::infer() in engine/src/backends/tensorrt/tensorrt_backend.cpp"
Task: "T017 [US1] Wire backend.type == tensorrt in engine/src/main.cpp"
Task: "T018 [US1] Register test_tensorrt_backend in engine/tests/CMakeLists.txt"
```

## Parallel Example: User Story 2

```bash
# Launch cache test, cache header, and config containment guard in parallel:
Task: "T019 [P] [US2] Extend engine/tests/unit/test_tensorrt_backend.cpp"
Task: "T020 [P] [US2] Create engine/src/backends/tensorrt/trt_engine_cache.hpp"
Task: "T023 [US2] Reject in-package tensorrt_cache_dir in engine/src/io/config.cpp"

# Then implement cache persistence and integrate into TensorRtBackend::load():
Task: "T021 [US2] Implement engine/src/backends/tensorrt/trt_engine_cache.cpp"
Task: "T022 [US2] Integrate trt_engine_cache into engine/src/backends/tensorrt/tensorrt_backend.cpp & engine/CMakeLists.txt"
```

## Parallel Example: User Story 3

```bash
# Launch conformance tolerance, bench configs, integration test, and bench.sh updates in parallel:
Task: "T024 [P] [US3] Add fp16_tolerance in engine/tests/conformance/npy_reader.{hpp,cpp}"
Task: "T026 [P] [US3] Create engine/configs/tensorrt_{fp32,fp16}_bench.json"
Task: "T027 [P] [US3] Create engine/tests/integration/test_tensorrt_startup_and_pipeline.cpp"
Task: "T028 [P] [US3] Update scripts/bench.sh"

# Then generalize conformance and execute workstation runs:
Task: "T025 [US3] Register TensorRtBackend in engine/tests/conformance/test_inference_backend_conformance.cpp & engine/tests/CMakeLists.txt"
Task: "T029 [US3] Run ./engine/scripts/test.sh debug-trt"
Task: "T030 [US3] Run ./scripts/bench.sh comparison runs"
Task: "T031 [US3] Regenerate docs/benchmark-report.md via scripts/render_report.py"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete **Phase 1: Setup** (`T001`–`T004`).
2. Complete **Phase 2: Foundational** (`T005`–`T010`).
3. Complete **Phase 3: User Story 1** (`T011`–`T018`).
4. **STOP and VALIDATE**: Confirm `./engine/scripts/test.sh debug-ort` passes with `ENABLE_TENSORRT=OFF` and `./engine/scripts/test.sh debug-trt` passes `test_config` and `test_tensorrt_backend` with `ENABLE_TENSORRT=ON`.

### Incremental Delivery

1. **Setup + Foundational** (`T001`–`T010`) -> Build toggles, `debug-trt` preset, `Precision::kFp16`, `gpu_index` config gating, and T2 lifecycle hooks ready.
2. **Add User Story 1** (`T011`–`T018`) -> Working GPU TensorRT inference behind `IInferenceBackend` (`MVP!`).
3. **Add User Story 2** (`T019`–`T023`) -> Keyed local `.engine` cache with integrity verification and self-healing atomic rebuild.
4. **Add User Story 3** (`T024`–`T031`) -> Shared golden conformance (FP32 + FP16), plate-read parity, and workstation comparison JSONs rendered into `docs/benchmark-report.md`.
5. **Polish** (`T032`–`T035`) -> Header isolation audit, Option-OFF regression confirmation, README docs, and final quickstart log.

---

## Notes

- `[P]` tasks operate on distinct files with no unmet dependencies.
- `[US1]` / `[US2]` / `[US3]` labels trace directly to `spec.md` User Stories 1–3.
- Do **not** modify `engine/src/tracker/`, `engine/src/vision/`, `engine/src/io/log_writer/`, `engine/src/io/jsonl_writer.cpp`, or `scripts/render_report.py`.
- Workstation prerequisite for `T029`–`T031` and `T035`: reboot `fablab-nnlh` to clear the `595.99.02` vs `595.112.07` NVML driver mismatch and install CUDA 12.x + TensorRT 10.x.

---

## Phase 7: Convergence

- [X] T036 CRITICAL: Resolve all 10 `clang-tidy` diagnostics in `engine/include/edgealpr/backends/tensorrt_backend.hpp`, `engine/src/backends/tensorrt/trt_engine_cache.cpp`, and `engine/src/backends/tensorrt/trt_logger.hpp` so `clang-tidy` passes with zero errors per Constitution VIII (contradicts)
- [X] T037 Return concrete fixed input and output shapes (`fixed_input_shape` and `cached_views` shapes) from `TensorRtBackend::input_shape()` and `TensorRtBackend::output_shapes()` in `engine/src/backends/tensorrt/tensorrt_backend.cpp` and add dynamic-batch shape assertions in `engine/tests/unit/test_tensorrt_backend.cpp` per FR-008 (contradicts)
- [X] T038 Log a warning, discard the incompatible cached engine, and fall through to ONNX validation and atomic rebuild when `validate_deserialized_engine_io()` fails on cache hit in `engine/src/backends/tensorrt/tensorrt_backend.cpp` per FR-013 (partial)
- [X] T039 Sync the repository to Raspberry Pi 5 (`ssh fabcom@pi5-fabcom.local`, no CUDA/TensorRT installed), run `./engine/scripts/test.sh debug-ort` (`ENABLE_TENSORRT=OFF`) verifying 100% passing tests, and confirm startup with `backend.type: "tensorrt"` fails loudly with `"TensorRT support was not compiled in"` per SC-001 (partial)
- [X] T040 Add `.sdk/tensorrt-x64` auto-discovery fallback when `TENSORRT_ROOT` is unset in `engine/cmake/FindTensorRT.cmake` so `cmake --preset debug-trt` and `cmake --preset release-trt-gst` configure without explicit `-DTENSORRT_ROOT` per plan: FindTensorRT.cmake (partial)
- [X] T041 Extend `engine/tests/unit/test_tensorrt_backend.cpp` to assert reduced warm `last_load_ms()`, test stale `key_sha256` header mismatch triggering self-healing rebuild at an existing cache path, and verify cache key sensitivity across model SHA-256, TensorRT version, GPU name, compute capability, precision, and fixed input shape per US2/AC3 (partial)
- [X] T042 Resolve the enclosing model package root via ancestor `manifest.json` lookup in `TensorRtBackend::load()` (`engine/src/backends/tensorrt/tensorrt_backend.cpp`) so `cache_dir` inside a package with nested ONNX paths is rejected, with a matching unit test in `engine/tests/unit/test_tensorrt_backend.cpp` per FR-014 (partial)

## Phase 8: Convergence

- [X] T043 CRITICAL: Replace direct `#include <NvInferRuntimeBase.h>` with `#include <NvInferRuntime.h>` in `engine/src/backends/tensorrt/trt_logger.hpp` so the header is self-contained and `clang-tidy -p build/debug-trt` passes with zero errors across all TensorRT headers and sources per Constitution VIII (contradicts)
- [X] T044 CRITICAL: Replace the per-instance `trt_detail::TrtLogger logger{}` member in `TensorRtBackend::Impl` (`engine/src/backends/tensorrt/tensorrt_backend.cpp`) with a process-wide singleton `shared_trt_logger()` so coexisting detector and OCR `TensorRtBackend` instances never trigger TensorRT global-logger mismatch warnings, dangling-logger use-after-free on out-of-order destruction, or lost OCR error diagnostics, and add a unit test in `engine/tests/unit/test_tensorrt_backend.cpp` covering out-of-order destruction of two coexisting instances per Constitution II (contradicts)
- [X] T045 Guard moved-from null `impl_` in `TensorRtBackend::info()` and `TensorRtBackend::load()` in `engine/src/backends/tensorrt/tensorrt_backend.cpp` to match the moved-from safety of all other `TensorRtBackend` methods per contracts/module-interfaces.md: TensorRtBackend (partial)

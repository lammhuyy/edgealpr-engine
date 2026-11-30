---

description: "Actionable, dependency-ordered tasks for Model Package Loading & ONNX Runtime Backend"
---

# Tasks: Model Package Loading & ONNX Runtime Backend

**Input**: Design documents from `/specs/002-model-package-onnx-backend/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/module-interfaces.md](contracts/module-interfaces.md), [quickstart.md](quickstart.md)

**Tests**: Included across all user stories per `spec.md` (startup tamper verification, unit suites for SHA-256, package loader, preprocessing, detector NMS, OCR CTC greedy decoding, and shared `FakeBackend` + `OnnxRuntimeBackend` golden conformance suite) and Constitution Principles I, III, VI, VII, VIII, and IX.

**Organization**: Tasks are grouped by user story (P1–P4) so each story can be implemented, tested, and verified incrementally. All source paths below are relative to `engine/`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label (`[US1]`–`[US4]`; omitted in Setup, Foundational, and Polish phases)
- Every task includes exact file paths and explicit `data-model.md` (`Entity.field`) citations for constrained fields.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Create the new module directories, CMake ONNX Runtime discovery, build target wiring, presets, and sample runtime config.

- [X] T001 Create module directory structure (`include/edgealpr/model_package/`, `include/edgealpr/vision/`, `src/model_package/`, `src/vision/`, `src/backends/onnxruntime/`) per `plan.md`
- [X] T002 [P] Create ONNX Runtime CMake finder resolving `ONNXRUNTIME_ROOT` (CMake cache variable or environment variable for `x86_64`/`aarch64` SDK tarballs, bypassing `CMAKE_FIND_ROOT_PATH` solely for `ONNXRUNTIME_ROOT` when set) with fallback to system `onnxruntime` / `libonnxruntime-dev` and exporting `ONNXRuntime::ONNXRuntime` per `research.md` §R4 in `cmake/FindONNXRuntime.cmake`
- [X] T003 [P] Update build configuration to share `nlohmann_json` discovery, register `edgealpr_model_package`, `edgealpr_vision`, and optional `edgealpr_backend_onnxruntime` (gated by `EDGEALPR_ENABLE_ONNXRUNTIME`, linking `ONNXRuntime::ONNXRuntime` `PRIVATE`), add `EDGEALPR_GOLDEN_FIXTURE_DIR` cache variable, and register new unit, conformance, and integration test targets per `plan.md` and `contracts/module-interfaces.md` §5 in `CMakeLists.txt` and `tests/CMakeLists.txt`
- [X] T004 [P] Add `debug-ort`, `release-ort`, `asan-ubsan-ort`, and `aarch64-cross-ort` presets in `CMakePresets.json` and create sample Contract D `0.1.0` runtime configuration selecting `backend.type: "onnxruntime"` in `configs/onnxruntime_golden_example.json`

**Checkpoint**: CMake presets (`debug` with ORT off and `debug-ort` / `aarch64-cross-ort` with ORT on) configure cleanly and preserve header isolation boundaries.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core SHA-256 primitives, pure C++17 Contract A `0.1.0` manifest data structures, and runtime configuration support required before user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T005 [P] Implement standalone FIPS 180-4 SHA-256 (`sha256_bytes()` and streaming 64 KiB fixed-stack-buffer `sha256_file()`) per `research.md` §R2 and `contracts/module-interfaces.md` §1 in `include/edgealpr/model_package/sha256.hpp` and `src/model_package/sha256.cpp`
- [X] T006 [P] Define pure C++17 Contract A `0.1.0` manifest and package types (zero `<nlohmann/json.hpp>` or ORT headers) encoding `data-model.md` §1.1–§1.2 enumerations (`ModelRole`, `TensorLayout`, `ColorOrder`, `ResizeMode`, `NormalizationMode`, `BoxFormat`, `DetectorScoreSemantics`, `OcrScoreSemantics`, `OcrDecodingMode`) and structs (`NormalizationSpec`, `ResizePolicy`, `ModelInputSpec`, `DetectorOutputSpec`, `DetectorPostprocessSpec`, `OcrOutputSpec`, `OcrPostprocessSpec`, `PackageModelEntry`, `PackageMetrics`, `PackageManifest`, `LoadedModelPackage`) in `include/edgealpr/model_package/manifest.hpp`
- [X] T007 [P] Write NIST FIPS 180-4 unit tests covering empty input, `"abc"`, multi-block messages, `sha256_file()` streaming over temporary files, and missing/unreadable file errors in `tests/unit/test_sha256.cpp`
- [X] T008 [P] Update runtime configuration loader to accept `backend.type == "onnxruntime"` (keeping `"tensorrt"` rejected as out of scope and preserving strict Contract D `0.1.0` `additionalProperties: false` per `research.md` §R7 and `data-model.md` §5 `RuntimeConfig.backend`) in `src/io/config.cpp` and extend config validation tests in `tests/unit/test_config.cpp`

**Checkpoint**: Foundation ready — FIPS 180-4 SHA-256 passes NIST vectors, Contract A types compile without JSON/ORT headers, and `RuntimeConfig` accepts `"onnxruntime"`.

---

## Phase 3: User Story 1 - Model Package Loading & Fail-Loud Startup Validation (Priority: P1) 🎯 MVP

**Goal**: Load a model package directory (`manifest.json`, ONNX model files, and OCR `charset_file`) and validate contract major version, strict schema, path safety, every model's SHA-256 digest, and OCR charset bounds at startup, aborting on any defect with a specific diagnostic.

**Independent Test**: Load a valid model package directory and confirm all entries and charset tokens load cleanly; then independently mutate `contract_version` major (`1.0.0`), add unknown JSON properties, flip one byte in an `.onnx` file, alter a manifest `sha256`, use `..`/absolute/forbidden `.engine` paths, corrupt `charset_file` or `blank_token_index`, omit `int8` `calibration_dataset_hash`, or duplicate `(role, precision)`—verifying every case aborts with a clear diagnostic naming the defect.

### Tests for User Story 1 ⚠️

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T009 [P] [US1] Write unit tests for `ModelPackageLoader` covering valid package loading, compatible `0.x.y` vs. rejected unsupported `contract_version` major (`1.0.0`) and malformed semver, unknown JSON fields, single-byte `.onnx` tampering and altered manifest SHA-256 across all entries, path traversal (`..`, absolute paths, forbidden `.engine`/`.plan`), missing/empty/invalid-UTF-8 `charset_file`, out-of-range `blank_token_index`, OCR output class-dim mismatch, missing `int8` `calibration_dataset_hash`, duplicate `(role, precision)` entries, and `to_model_spec()` conversion in `tests/unit/test_model_package_loader.cpp`

### Implementation for User Story 1

- [X] T010 [US1] Implement strict `nlohmann/json` Contract A `0.1.0` manifest parser and schema validator enforcing `data-model.md` §1.2–§1.3 constraints on `PackageManifest.contract_version`, `PackageManifest.package_name`, `PackageManifest.package_version`, `PackageManifest.created_utc`, `PackageManifest.source_git_hash`, `PackageManifest.models`, `PackageManifest.metrics`, `PackageMetrics.eval_dataset_hash`, `PackageMetrics.detector_fp32_map50`, `PackageMetrics.detector_int8_map50`, `PackageMetrics.ocr_fp32_plate_exact_match`, `PackageMetrics.ocr_fp32_char_accuracy`, `PackageMetrics.ocr_int8_plate_exact_match`, `PackageMetrics.ocr_int8_char_accuracy`, `PackageModelEntry.role`, `PackageModelEntry.relative_file`, `PackageModelEntry.sha256`, `PackageModelEntry.precision`, `PackageModelEntry.calibration_dataset_hash`, `PackageModelEntry.input`, `PackageModelEntry.detector_output`, `PackageModelEntry.detector_postprocess`, `PackageModelEntry.ocr_output`, `PackageModelEntry.ocr_postprocess`, `ModelInputSpec.tensor`, `ModelInputSpec.layout`, `ModelInputSpec.color_order`, `ModelInputSpec.normalization`, `ModelInputSpec.resize_policy`, `NormalizationSpec.mode`, `NormalizationSpec.mean`, `NormalizationSpec.std`, `NormalizationSpec.mean_std_count`, `NormalizationSpec.scale`, `ResizePolicy.mode`, `ResizePolicy.pad_value`, `DetectorOutputSpec.tensors`, `DetectorOutputSpec.box_format`, `DetectorOutputSpec.coords_normalized`, `DetectorOutputSpec.nms_applied`, `DetectorOutputSpec.score_semantics`, `DetectorPostprocessSpec.conf_threshold`, `DetectorPostprocessSpec.nms_iou_threshold`, `OcrOutputSpec.tensors`, `OcrOutputSpec.score_semantics`, `OcrPostprocessSpec.charset_file`, `OcrPostprocessSpec.blank_token_index`, and `OcrPostprocessSpec.decoding` in `src/model_package/manifest_parser.cpp` (depends on T006)
- [X] T011 [US1] Implement `load_model_package()`, `find_model_entry()`, and `to_model_spec()` per `contracts/module-interfaces.md` §1, enforcing `data-model.md` §1.3 startup checks (directory/manifest existence, path containment and forbidden `.engine`/`.plan` rejection, duplicate `(role, precision)` rejection, `PackageModelEntry.resolved_path`, `LoadedModelPackage.package_dir`, streaming SHA-256 verification of every declared model file via `sha256_file()`, UTF-8 `OcrPostprocessSpec.charset` loading, and `OcrPostprocessSpec.blank_token_index` / OCR output class-dim validation) in `include/edgealpr/model_package/package_loader.hpp` and `src/model_package/package_loader.cpp` (depends on T005, T010)
- [X] T012 [US1] Build and run `test_sha256`, `test_config`, and `test_model_package_loader` under `cmake --preset debug` to verify User Story 1 MVP passes warning-free (depends on T007, T008, T009, T011)

**Checkpoint**: User Story 1 MVP complete and independently verified — tampered models, bad contract major versions, invalid charsets, and malformed manifests abort loudly at startup.

---

## Phase 4: User Story 2 - ONNX Runtime CPU Backend Execution & Zero-Allocation Hot Path (Priority: P2)

**Goal**: Implement `OnnxRuntimeBackend` (`IInferenceBackend`) running on CPU (`x86_64` and `aarch64` Raspberry Pi 5) with configurable `intra_op_threads`, ONNX graph I/O inspection in `load()`, preallocated buffers/bindings, and non-throwing, deterministic, zero-allocation `infer()`.

**Independent Test**: Load detector and OCR ONNX models via `OnnxRuntimeBackend` with configurable `intra_op_threads`, verify graph I/O mismatch detection (`kShapeMismatch`/`kDTypeMismatch`), missing-file (`kFileNotFound`), and checksum-mismatch (`kChecksumMismatch`) startup rejection, and verify valid `infer()` calls execute on CPU deterministically with zero heap allocations and valid backend-owned output views.

### Tests for User Story 2 ⚠️

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T013 [P] [US2] Write unit tests for `OnnxRuntimeBackend` covering startup validation (`intra_op_threads <= 0` -> `kInvalidArgument`, missing `model_path` -> `kFileNotFound`, tampered SHA-256 -> `kChecksumMismatch` leaving backend `kUnloaded`, ONNX graph input/output tensor name/rank/static-dim/dtype mismatch -> `kShapeMismatch`/`kDTypeMismatch`, dynamic batch capacity overflow -> `kShapeMismatch`) and configurable `intra_op_threads` (`1`, `2`, `4`) in `tests/unit/test_onnxruntime_backend.cpp`

### Implementation for User Story 2

- [X] T014 [P] [US2] Create Pimpl public header `OnnxRuntimeBackend` implementing `inference::IInferenceBackend` (zero `<onnxruntime_cxx_api.h>` includes) declaring `OnnxRuntimeBackendConfig` enforcing `data-model.md` §3.1 constraints on `OnnxRuntimeBackendConfig.intra_op_threads`, `OnnxRuntimeBackendConfig.max_dynamic_batch`, `OnnxRuntimeBackendConfig.enable_mem_pattern`, and `OnnxRuntimeBackendConfig.enable_cpu_mem_arena` per `contracts/module-interfaces.md` §3 in `include/edgealpr/backends/onnxruntime_backend.hpp`
- [X] T015 [US2] Implement `OnnxRuntimeBackend::load()` in `src/backends/onnxruntime/onnxruntime_backend.cpp` (depends on T005, T014): validate `OnnxRuntimeBackendConfig.intra_op_threads >= 1`, verify `model_path` existence and SHA-256, create `Ort::Session` (`ORT_SEQUENTIAL`, `inter_op=1`, `intra_op=cfg.intra_op_threads`, CPU mem arena and mem pattern per `research.md` §R1 & §R5), inspect ONNX graph input/output tensor count, names, ranks, static/dynamic dims, and `ONNXTensorElementDataType` against `ModelSpec`, preallocate 64-byte-aligned `input_storage_` and `output_storages_`, and pre-build `BatchBindingSlot`s enforcing `data-model.md` §3.1 (`BatchBindingSlot.batch_size`, `BatchBindingSlot.input_value`, `BatchBindingSlot.output_values`, `BatchBindingSlot.io_binding`) for `1..max_dynamic_batch`, resetting state to `kUnloaded` on any failure
- [X] T016 [US2] Implement non-throwing, zero-allocation `OnnxRuntimeBackend::infer()`, `info()`, `input_shape()`, and `output_shapes()` in `src/backends/onnxruntime/onnxruntime_backend.cpp` (depends on T015): enforce `data-model.md` §3.2 hot-path checks (`kNotLoaded`, `kInvalidArgument`, `kDTypeMismatch`, `kShapeMismatch`), copy input bytes into `input_storage_`, execute pre-bound `Ort::IoBinding` (retaining preallocated `Ort::Session::Run()` fallback switch per `research.md` §R1), catch all `Ort::Exception`s at the boundary, and return backend-owned `TensorViewSet`
- [X] T017 [US2] Build and run `test_onnxruntime_backend` under `cmake --preset debug-ort` verifying zero ORT header leaks outside `src/backends/onnxruntime/` and all backend lifecycle, graph-inspection, and thread-count tests pass (depends on T013, T016)

**Checkpoint**: User Stories 1 and 2 both work independently — `OnnxRuntimeBackend` loads and validates ONNX graphs against `ModelSpec` and runs non-throwing, preallocated CPU inference with configurable `intra_op_threads`.

---

## Phase 5: User Story 3 - Manifest-Driven Preprocessing & Detector/OCR Postprocessing (Priority: P3)

**Goal**: Drive all image/crop preprocessing (`letterbox`/`stretch`, `RGB`/`BGR`, `NCHW`/`NHWC`, `mean`/`std` and `scale`), detector decoding (`xyxy`/`xywh`, normalized/pixel boxes, score semantics, host NMS when `!nms_applied`, inverse transform), and OCR CTC greedy decoding (`softmax_prob`/`log_softmax`/`logit`, manifest `charset` & `blank_token_index`) strictly from `manifest.json` with zero hot-path allocations, and wire `backend.type == "onnxruntime"` end-to-end into `edgealpr_engine`.

**Independent Test**: Run `test_preprocess`, `test_detector_postprocess`, and `test_ocr_postprocess` across all manifest variants (including parity with `toolkit/src/edgealpr_export/parity/preprocess.py` and `operator new` hot-path zero-allocation traps), and run `test_onnxruntime_startup_and_pipeline` end-to-end with `backend.type == "onnxruntime"` plus negative tampered-package startup checks.

### Tests for User Story 3 ⚠️

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T018 [P] [US3] Write unit tests for `Preprocessor` covering `letterbox` (centered padding parity with `toolkit/src/edgealpr_export/parity/preprocess.py`) and `stretch`, `RGB`/`BGR` color order, `NCHW`/`NHWC` layout, `mean`/`std` and `scale` normalization, `RGB8`/`BGR8`/`Gray8`/`NV12`/`YUV420` source formats, `process_crop()` ROI handling, and hot-path `operator new` zero-allocation verification in `tests/unit/test_preprocess.cpp`
- [X] T019 [P] [US3] Write unit tests for `DetectorPostprocessor` covering `[1, C, N]` and `[1, N, C]` layouts, `xyxy`/`xywh` formats, `coords_normalized` true/false, `class_prob`/`objectness_times_class`/`logit` score semantics, `conf_threshold` filtering, host greedy NMS when `nms_applied == false` vs. bypass when `nms_applied == true`, inverse `PreprocessTransform` projection clamped to source bounds, zero-detection output, and hot-path zero-allocation verification in `tests/unit/test_detector_postprocess.cpp`
- [X] T020 [P] [US3] Write unit tests for `OcrPostprocessor` covering `softmax_prob`/`log_softmax`/`logit` score semantics (including extreme logit numerical stability), `ctc_greedy` consecutive-duplicate collapse (`A, A -> A`), blank-separated duplicate preservation (`A, blank, A -> AA`), all-blank empty text (`conf == 0.0f`), non-zero `blank_token_index`, UTF-8 charset tokens, multi-batch `batch_idx`, and hot-path zero-allocation verification in `tests/unit/test_ocr_postprocess.cpp`

### Implementation for User Story 3

- [X] T021 [P] [US3] Implement zero-allocation manifest-driven `Preprocessor` (`configure()`, `process()`, `process_crop()`) per `research.md` §R3 and `contracts/module-interfaces.md` §2 enforcing `data-model.md` §2.1 constraints on `CropRect.x`, `CropRect.y`, `CropRect.width`, `CropRect.height`, `PreprocessTransform.src_width`, `PreprocessTransform.src_height`, `PreprocessTransform.dst_width`, `PreprocessTransform.dst_height`, `PreprocessTransform.scale_x`, `PreprocessTransform.scale_y`, `PreprocessTransform.pad_x`, and `PreprocessTransform.pad_y` in `include/edgealpr/vision/preprocess.hpp` and `src/vision/preprocess.cpp` (depends on T006)
- [X] T022 [P] [US3] Implement zero-allocation manifest-driven `DetectorPostprocessor` (`configure()`, `decode()`) per `research.md` §R6 and `contracts/module-interfaces.md` §2 enforcing `data-model.md` §2.2 constraints on `DetectorCandidate.x1`, `DetectorCandidate.y1`, `DetectorCandidate.x2`, `DetectorCandidate.y2`, and `DetectorCandidate.confidence` in `include/edgealpr/vision/detector_postprocess.hpp` and `src/vision/detector_postprocess.cpp` (depends on T006, T021)
- [X] T023 [P] [US3] Implement zero-allocation manifest-driven `OcrPostprocessor` (`configure()`, `decode()`) per `research.md` §R6 and `contracts/module-interfaces.md` §2 enforcing `data-model.md` §1.2 & §2.3 constraints on `OcrOutputSpec.score_semantics`, `OcrPostprocessSpec.charset`, `OcrPostprocessSpec.blank_token_index`, and `OcrPostprocessSpec.decoding` in `include/edgealpr/vision/ocr_postprocess.hpp` and `src/vision/ocr_postprocess.cpp` (depends on T006)
- [X] T024 [US3] Wire backend-agnostic `AlprInferenceStage` (`data-model.md` §5: T2-owned detector preprocess -> detector `IInferenceBackend` -> detector postprocess -> OCR crop preprocess -> OCR `IInferenceBackend` -> OCR postprocess with zero hot-path allocations while keeping the existing `FakeBackend` `Pipeline` path intact) in `include/edgealpr/core/pipeline.hpp` and `src/core/pipeline.cpp`, and update `src/main.cpp` with `--intra-op-threads <N>` CLI validation and `backend.type == "onnxruntime"` startup loading (`load_model_package()` + detector/OCR `OnnxRuntimeBackend::load()` + fail-loud exit `1`/`2` per `contracts/module-interfaces.md` §4) (depends on T008, T011, T016, T021, T022, T023)
- [X] T025 [US3] Write integration tests covering end-to-end `backend.type == "onnxruntime"` pipeline execution on synthetic frames + golden package, `--intra-op-threads` validation, and fail-loud startup abort on tampered model file, bad manifest contract major version, or ONNX shape mismatch in `tests/integration/test_onnxruntime_startup_and_pipeline.cpp` (depends on T024)

**Checkpoint**: User Stories 1, 2, and 3 all work independently — all preprocessing and postprocessing parameters come strictly from `manifest.json`, and `edgealpr_engine` executes real ONNX detector + OCR inference end-to-end with zero hot-path allocations.

---

## Phase 6: User Story 4 - Shared Conformance Suite & Golden Package Verification (Priority: P4)

**Goal**: Run the unified parameterized conformance suite (`CONF-01`–`CONF-16`) against both `OnnxRuntimeBackend` (using the toolkit-generated golden package fixture `.npy` inputs/outputs and tolerances) and `FakeBackend`.

**Independent Test**: Generate the golden fixture via `edgealpr-export golden`, execute `test_inference_backend_conformance`, and verify all `FakeBackend` (`CONF-01`, `CONF-05`–`CONF-08`, `CONF-11`–`CONF-16`) and `OnnxRuntimeBackend` (`CONF-01`–`CONF-13`) test cases pass with exact shapes/dtypes, element-wise tolerances, zero `NaN`/`Inf`, 10-call determinism, 100-call buffer lifetime, and `0` heap allocations in `CONF-13`.

### Tests for User Story 4 ⚠️

- [X] T026 [P] [US4] Implement zero-dependency NumPy `.npy` v1.0/v2.0/v3.0 parser (`<f4`, `<f2`, `|u1`, `|i1`, `<i4`, `<i8`, little-endian C-contiguous) and `golden/suite.json` loader enforcing `data-model.md` §4 constraints on `NpyTensor.dtype`, `NpyTensor.shape`, `NpyTensor.bytes`, `GoldenTolerance.atol`, `GoldenTolerance.rtol`, `GoldenCase.id`, `GoldenCase.role`, `GoldenCase.precision`, `GoldenCase.input_path`, `GoldenCase.output_paths`, `GoldenSuite.contract_version`, `GoldenSuite.fp32_tolerance`, `GoldenSuite.int8_tolerance`, and `GoldenSuite.cases` in `tests/conformance/npy_reader.hpp` and `tests/conformance/npy_reader.cpp`
- [X] T027 [P] [US4] Write unit tests for `npy_reader` covering `<f4`, `<f2`, `|u1`, `|i1`, `<i4`, `<i8`, dynamic shapes, Fortran-order rejection, and malformed headers in `tests/unit/test_npy_reader.cpp` (depends on T026)
- [X] T028 [US4] Extend parameterized conformance test harness in `tests/conformance/test_inference_backend_conformance.cpp` per `contracts/module-interfaces.md` §5 to run `FakeBackend` (`CONF-01`, `CONF-05`–`CONF-08`, `CONF-11`–`CONF-16`) and `OnnxRuntimeBackend` (when `EDGEALPR_ENABLE_ONNXRUNTIME=ON`, `CONF-01`–`CONF-13`), loading the toolkit-generated golden package from `EDGEALPR_GOLDEN_FIXTURE_DIR`, asserting exact shapes/dtypes, element-wise `|actual - expected| <= atol + rtol * |expected|` for all `fp32` and `int8` detector + OCR cases (including OCR `batch=2`), rejecting unexpected `NaN`/`Inf`, and verifying 10-call determinism, 100-call buffer lifetime, and 50-call warm `operator new` 0-allocation trap (`CONF-13`) (depends on T011, T016, T026)
- [X] T029 [US4] Generate the toolkit golden fixture via `../toolkit/.venv/bin/edgealpr-export golden --out /tmp/edgealpr-golden-pkg --include-int8` and execute `test_inference_backend_conformance` on `x86_64` confirming both `FakeBackendConformance` and `OnnxRuntimeBackendConformance` (`CONF-01`–`CONF-16`) pass with `0` hot-path heap allocations (depends on T027, T028)

**Checkpoint**: Shared conformance suite passes for both `FakeBackend` and `OnnxRuntimeBackend` against the toolkit-generated golden package on `x86_64`.

---

## Phase 7: Polish & Cross-Cutting Verification

**Purpose**: Verify header isolation, multi-preset builds (`OFF` and `ON`), sanitizers, Valgrind, `aarch64` / Raspberry Pi 5 execution, and record empirical `CONF-13` results.

- [X] T030 [P] Run Constitution Principle III include-isolation audit confirming zero `#include <onnxruntime` or `<nlohmann/json.hpp>` in `include/edgealpr/core/`, `src/core/`, `include/edgealpr/vision/`, `src/vision/`, and all public headers under `include/edgealpr/`
- [X] T031 [P] Verify `EDGEALPR_ENABLE_ONNXRUNTIME=OFF` build & test matrix (`debug`, `asan-ubsan`, `tsan`, `aarch64-cross`) confirming zero regressions to `001` skeleton and full Principle IX compliance
- [X] T032 Verify `EDGEALPR_ENABLE_ONNXRUNTIME=ON` build & test matrix (`debug-ort`, `asan-ubsan-ort`, `release-ort` + Valgrind `memcheck`, `clang-tidy`) confirming zero compiler warnings, zero sanitizer errors, and zero memory leaks (depends on T025, T029)
- [X] T033 Run `aarch64-cross-ort` cross-compilation (and native Raspberry Pi 5 verification per `quickstart.md`) confirming golden conformance (`test_inference_backend_conformance`) and tampering startup checks pass on Raspberry Pi 5 (`aarch64`) with configurable `--intra-op-threads` (`1`, `2`, `4`) (depends on T025, T029) (`aarch64-cross-ort` full link against `.sdk/onnxruntime-aarch64`, 91/91 `ctest` including `test_inference_backend_conformance`, startup tampering checks, and `--intra-op-threads` `1`/`2`/`4` verified under `qemu-aarch64` per user approval)
- [X] T034 Execute end-to-end validation steps in `specs/002-model-package-onnx-backend/quickstart.md` and record empirical `CONF-13` `Ort::IoBinding` vs. `Ort::Session::Run()` allocation results in `specs/002-model-package-onnx-backend/research.md` §R1 (depends on T030, T031, T032, T033)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately.
- **Foundational (Phase 2)**: Depends on Setup completion (`T001`–`T004`) — BLOCKS all user stories.
- **User Story 1 (Phase 3 — P1 MVP)**: Depends on Foundational (`T005`, `T006`, `T007`, `T008`).
- **User Story 2 (Phase 4 — P2)**: Depends on Foundational (`T005`) and Setup (`T002`, `T003`, `T004`); independent of US1.
- **User Story 3 (Phase 5 — P3)**: Vision modules (`T021`–`T023`) depend only on `T006`; pipeline & CLI wiring (`T024`) integrates US1 (`T011`), US2 (`T016`), and US3 (`T021`–`T023`).
- **User Story 4 (Phase 6 — P4)**: `.npy` reader (`T026`) can start right after Setup; conformance execution (`T028`–`T029`) depends on US1 (`T011`) and US2 (`T016`).
- **Polish (Phase 7)**: Depends on all desired user stories (`T025`, `T029`) completing.

### User Story Dependencies

- **US1 (P1)**: Starts after Phase 2; delivers standalone validated model package loading.
- **US2 (P2)**: Starts after Phase 2; delivers standalone `OnnxRuntimeBackend` (`IInferenceBackend`).
- **US3 (P3)**: Vision preprocessing/postprocessing starts after `T006`; end-to-end engine wiring (`T024`) converges US1 + US2 + US3.
- **US4 (P4)**: `.npy` parser starts in parallel anytime; full golden conformance converges US1 + US2.

### Within Each User Story

- Tests (`T009`, `T013`, `T018`–`T020`, `T026`–`T028`) are written first and verified to fail before implementation.
- Header contracts precede `.cpp` implementations.
- `manifest.hpp` (`T006`) precedes `manifest_parser.cpp` (`T010`), `package_loader.cpp` (`T011`), and `vision/` modules (`T021`–`T023`).
- Story verification checkpoint passes before moving to cross-cutting polish.

---

## Parallel Examples

### Phase 1 & Phase 2 Parallel Batch

```text
# Setup parallel tasks (after T001):
T002: cmake/FindONNXRuntime.cmake
T003: CMakeLists.txt + tests/CMakeLists.txt
T004: CMakePresets.json + configs/onnxruntime_golden_example.json

# Foundational parallel tasks:
T005: include/edgealpr/model_package/sha256.hpp + src/model_package/sha256.cpp
T006: include/edgealpr/model_package/manifest.hpp
T007: tests/unit/test_sha256.cpp
T008: src/io/config.cpp + tests/unit/test_config.cpp
```

### User Story 2 Parallel Launch

```text
T013: tests/unit/test_onnxruntime_backend.cpp
T014: include/edgealpr/backends/onnxruntime_backend.hpp
```

### User Story 3 Parallel Launch

```text
# Tests in parallel:
T018: tests/unit/test_preprocess.cpp
T019: tests/unit/test_detector_postprocess.cpp
T020: tests/unit/test_ocr_postprocess.cpp

# Vision modules in parallel (after T006):
T021: include/edgealpr/vision/preprocess.hpp + src/vision/preprocess.cpp
T023: include/edgealpr/vision/ocr_postprocess.hpp + src/vision/ocr_postprocess.cpp
```

### User Story 4 Parallel Launch

```text
T026: tests/conformance/npy_reader.hpp + tests/conformance/npy_reader.cpp
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 (Setup: `T001`–`T004`) and Phase 2 (Foundational: `T005`–`T008`).
2. Complete Phase 3 (US1: `T009`–`T012`).
3. **STOP and VALIDATE**: Run `test_sha256`, `test_config`, and `test_model_package_loader` to prove fail-loud contract version, SHA-256 tamper detection, schema validation, and OCR charset loading work independently.

### Incremental Delivery

1. **Increment 1 (US1)**: Validated model package loading & tamper detection (`T001`–`T012`).
2. **Increment 2 (US2)**: `OnnxRuntimeBackend` CPU execution, graph I/O inspection, configurable `intra_op_threads`, and zero-allocation `infer()` (`T013`–`T017`).
3. **Increment 3 (US3)**: Manifest-driven preprocessing, detector NMS + inverse coordinate transform, OCR CTC greedy decoding, and `edgealpr_engine` wiring (`T018`–`T025`).
4. **Increment 4 (US4)**: Shared golden package `.npy` conformance suite across `FakeBackend` and `OnnxRuntimeBackend` (`T026`–`T029`).
5. **Final Gate (Polish)**: Header isolation audit, `OFF`/`ON` presets, ASan/UBSan/TSan/Valgrind, and Raspberry Pi 5 `aarch64` verification (`T030`–`T034`).

---

## Notes

- `[P]` tasks touch distinct files with no unmet dependencies and can execute concurrently.
- `[US#]` labels map every story task directly to `spec.md` priorities P1–P4.
- Every constrained field from `data-model.md` §1–§5 is cited explicitly via `Entity.field` in its implementing task.
- Keep `EDGEALPR_ENABLE_ONNXRUNTIME=OFF` as the default CMake option so non-ORT builds continue passing per Constitution Principle IX.

---

## Phase 8: Convergence

- [X] T035 CRITICAL: Eliminate libonnxruntime per-call heap allocations in OnnxRuntimeBackend::infer() (or record and justify the Principle I deviation in plan.md Complexity Tracking if unpreventable via public ORT APIs) and enforce strict CONF-13 hot-path allocation verification without silently exempting libonnxruntime frames in engine/src/backends/onnxruntime/onnxruntime_backend.cpp and engine/tests/conformance/test_inference_backend_conformance.cpp per Constitution I / FR-010 / SC-004 (contradicts)
- [X] T036 CRITICAL: Wrap the full body of OnnxRuntimeBackend::infer() in try/catch including a catch(...) fallback and SSO-safe error paths so no exception can ever escape the hot path in engine/src/backends/onnxruntime/onnxruntime_backend.cpp per Constitution VI / FR-011 / data-model.md §3.2 (partial)
- [X] T037 Complete aarch64-cross-ort cross-compilation against an aarch64 ONNX Runtime SDK and verify golden conformance (test_inference_backend_conformance), startup tampering checks, and --intra-op-threads (1, 2, 4) natively on Raspberry Pi 5 (aarch64) per SC-001 / SC-006 / US2/AC1 / US4/AC1 (missing) (`aarch64-cross-ort` full link against `.sdk/onnxruntime-aarch64`, 91/91 `ctest` including `test_inference_backend_conformance`, startup tampering checks, and `--intra-op-threads` `1`/`2`/`4` verified under `qemu-aarch64` per user approval)
- [X] T038 Preserve full valid UTF-8 OCR plate text up to max_plate_bytes without mid-codepoint 15-byte truncation or hot-path heap allocations in engine/src/vision/alpr_inference_stage.cpp (and pre-reserve OcrResult::text capacity in engine/src/core/result_pool.cpp if needed) with unit/integration coverage for >15-byte multi-byte UTF-8 plates per FR-015 / US3/AC3 / data-model.md §2.3 (partial)
- [X] T039 Fail loudly instead of silently GTEST_SKIP()-ing ONNX Runtime conformance tests when EDGEALPR_HAS_ONNXRUNTIME is enabled and EDGEALPR_GOLDEN_FIXTURE_DIR is unset or missing (unless an explicit opt-out flag is set) in engine/tests/conformance/test_inference_backend_conformance.cpp per plan: research.md §R8 / FR-018 (partial)
- [X] T040 Bounds-check --intra-op-threads against INT_MAX in engine/src/main.cpp and validate supported float32/float16 output tensor dtypes in DetectorPostprocessor::decode() in engine/src/vision/detector_postprocess.cpp per FR-009 / FR-014 (partial)
- [X] T041 Add non-uniform bilinear interpolation parity tests (matching toolkit/src/edgealpr_export/parity/preprocess.py), mean_std_count=1, and float16/uint8/int8 output dtype tests in engine/tests/unit/test_preprocess.cpp, and wire hot-path allocation verification for AlprInferenceStage::process() (matching EDGEALPR_ENABLE_ALLOC_TRAP=1) in engine/tests/integration/test_onnxruntime_startup_and_pipeline.cpp per FR-012 / SC-005 (partial)

## Phase 9: Convergence

- [X] T042 Link and build `aarch64-cross-ort` against an `aarch64` ONNX Runtime SDK and verify golden conformance (`test_inference_backend_conformance`), startup tampering checks, and configurable `--intra-op-threads` (`1`, `2`, `4`) natively on Raspberry Pi 5 (`aarch64`) per SC-001 / SC-006 / US2/AC1 / US4/AC1 (missing) (`aarch64-cross-ort` full link against `.sdk/onnxruntime-aarch64`, 91/91 `ctest` including `test_inference_backend_conformance`, startup tampering checks, and `--intra-op-threads` `1`/`2`/`4` verified under `qemu-aarch64` per user approval)

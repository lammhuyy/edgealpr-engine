---

description: "Actionable, dependency-ordered task list for 003-packaging-validation"
---

# Tasks: Model Packaging, Validation & Golden Test Fixture

**Input**: Design documents from `/specs/003-packaging-validation/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/cli-package-validate-contract.md`, `contracts/golden-suite.schema.json`, `quickstart.md`

**Tests**: Included per `edgealpr-toolkit` Constitution Principle VI (`pytest`, `mypy --strict`, `ruff`), Constitution Determinism Gate, and `plan.md` test structure (`tests/unit/`, `tests/contract/`, `tests/integration/`) including explicit hash-corruption and removed-field tests.

**Organization**: Tasks are grouped by user story (`US1`–`US5`) to enable independent implementation and verification of each slice.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Maps task to a user story from `spec.md` (`[US1]`–`[US5]`; omitted in Setup, Foundational, and Polish phases)
- All paths are relative to `toolkit/` (repository root for the Python package)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Create the new `package/`, `validate/`, and `golden/` subpackage layout, vendor `golden-suite.schema.json` for `importlib.resources` loading, and extend test fixtures for Feature `003-packaging-validation`.

- [X] T001 Create subpackage directories and `__init__.py` markers for `src/edgealpr_export/package/__init__.py`, `src/edgealpr_export/validate/__init__.py`, and `src/edgealpr_export/golden/__init__.py` per `specs/003-packaging-validation/plan.md`
- [X] T002 [P] Copy `specs/003-packaging-validation/contracts/golden-suite.schema.json` into `src/edgealpr_export/manifest_fragment/schemas/golden-suite.schema.json`, verify `src/edgealpr_export/manifest_fragment/schemas/manifest.schema.json` matches `../contracts/model-package/manifest.schema.json`, and confirm `pyproject.toml` `package-data` globs include all `*.json` schemas
- [X] T003 [P] Extend `tests/conftest.py` with shared fixtures producing quantized detector and OCR INT8 artifacts, passing `accuracy-report.json`, and `manifest.int8.fragment.json` (reusing Feature 001/002 fixtures) for packaging and validation tests

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core packaging/validation exceptions, frozen dataclasses enforcing canonical [data-model.md](data-model.md) constraints, INT8 fragment/accuracy-report loaders reusing `manifest_fragment/`, Contract A `0.1.0` JSON Schema resolver, ONNX graph I/O contract checker, and core `validate_package` orchestrator.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T004 [P] Extend `src/edgealpr_export/errors.py` with `PackageValidationError` (`exit_code = 1`) and `GoldenGenerationError` (`exit_code = 1`) matching `specs/003-packaging-validation/contracts/cli-package-validate-contract.md`
- [X] T005 [P] Extend `src/edgealpr_export/types.py` with frozen dataclasses reusing existing `ModelEntry`, `DetectorAccuracyMetrics`, and `OcrAccuracyMetrics` and enforcing canonical constraints from [data-model.md](data-model.md): `RoleMetricsBundle` (`RoleMetricsBundle.fp32`, `RoleMetricsBundle.int8`), `PackageMetrics` (`PackageMetrics.eval_dataset_hash`, `PackageMetrics.detector`, `PackageMetrics.ocr`), `PackageManifest` (`PackageManifest.contract_version`, `PackageManifest.package_name`, `PackageManifest.package_version`, `PackageManifest.created_utc`, `PackageManifest.source_git_hash`, `PackageManifest.models`, `PackageManifest.metrics`), `PackageRequest` (`PackageRequest.package_name`, `PackageRequest.package_version`, `PackageRequest.out_dir`, `PackageRequest.detector_fp32`, `PackageRequest.detector_fp32_fragment`, `PackageRequest.detector_int8`, `PackageRequest.detector_int8_fragment`, `PackageRequest.detector_report`, `PackageRequest.ocr_fp32`, `PackageRequest.ocr_fp32_fragment`, `PackageRequest.ocr_int8`, `PackageRequest.ocr_int8_fragment`, `PackageRequest.ocr_report`, `PackageRequest.charset_path`, `PackageRequest.source_git_hash`, `PackageRequest.schema_path`, `PackageRequest.created_utc`), `ValidationIssue` (`ValidationIssue.category`, `ValidationIssue.path`, `ValidationIssue.message`), `ValidationReport` (`ValidationReport.package_dir`, `ValidationReport.valid`, `ValidationReport.package_name`, `ValidationReport.package_version`, `ValidationReport.model_count`, `ValidationReport.golden_case_count`, `ValidationReport.issues`), `PrecisionTolerance` (`PrecisionTolerance.atol`, `PrecisionTolerance.rtol`), `GoldenCase` (`GoldenCase.id`, `GoldenCase.role`, `GoldenCase.precision`, `GoldenCase.input`, `GoldenCase.outputs`), `GoldenSuite` (`GoldenSuite.contract_version`, `GoldenSuite.tolerances`, `GoldenSuite.cases`), and `GoldenRequest` (`GoldenRequest.out_dir`, `GoldenRequest.package_name`, `GoldenRequest.package_version`, `GoldenRequest.source_git_hash`, `GoldenRequest.include_int8`, `GoldenRequest.schema_path`, `GoldenRequest.created_utc`)
- [X] T006 [P] Extend `src/edgealpr_export/manifest_fragment/builder.py` (reusing `_parse_input_spec`, `_parse_output_tensors`, `_reject_json_constant`, `compute_sha256`, `validate_schema_payload`, and `validate_accuracy_report`) with `LoadedInt8Fragment` (`LoadedInt8Fragment.fragment_path`, `LoadedInt8Fragment.model_path`, `LoadedInt8Fragment.model`, `LoadedInt8Fragment.source_git_hash`, `LoadedInt8Fragment.eval_dataset_hash`, `LoadedInt8Fragment.fp32_metrics`, `LoadedInt8Fragment.int8_metrics`, `LoadedInt8Fragment.gate`, `LoadedInt8Fragment.releasable`, `LoadedInt8Fragment.fp32_model_sha256`, `LoadedInt8Fragment.charset`, `LoadedInt8Fragment.charset_path` per [data-model.md](data-model.md)), `load_int8_fragment`, and `load_accuracy_report` returning `AccuracyReport`
- [X] T007 [P] Implement Contract A `0.1.0` schema resolver and `jsonschema` Draft 2020-12 validation helpers in `src/edgealpr_export/validate/schema.py` (resolution precedence: explicit `--schema`, monorepo `../contracts/model-package/manifest.schema.json`, bundled `manifest.schema.json`; plus `golden-suite.schema.json` loader and `Draft202012Validator` with `FormatChecker`)
- [X] T008 [P] Implement ONNX structural and graph I/O contract checker in `src/edgealpr_export/validate/onnx_checker.py` using `onnx.load` and `onnx.checker.check_model(full_check=True)` to verify input/output tensor names, ranks, dtypes, and static vs dynamic `null` dimensions against `ModelEntry`
- [X] T009 Implement core `validate_package` orchestrator in `src/edgealpr_export/validate/validator.py` producing `ValidationReport` (`ValidationReport.package_dir`, `ValidationReport.valid`, `ValidationReport.package_name`, `ValidationReport.package_version`, `ValidationReport.model_count`, `ValidationReport.golden_case_count`, `ValidationReport.issues`) and `ValidationIssue` (`ValidationIssue.category`, `ValidationIssue.path`, `ValidationIssue.message`) per [data-model.md](data-model.md), running JSON parse, schema validation (`schema.py`), semantic rules (major version `0`, required `detector` and `ocr` roles, unique `(role, precision)`, `mean`/`std` lengths, INT8 `calibration_dataset_hash` and `metrics.<role>.int8`, path containment), `hashlib` SHA-256 verification via `compute_sha256`, OCR `charset.txt` and `blank_token_index` validation, ONNX graph contract checks (`onnx_checker.py`), and forbidden `.engine`/`.plan` scan

**Checkpoint**: Foundation ready — user story phases can now be implemented cleanly.

---

## Phase 3: User Story 1 — Assemble Validated Model Package (Priority: P1) 🎯 MVP

**Goal**: Run `edgealpr-export package` to assemble a Contract A `0.1.0` model package directory containing `manifest.json`, detector/OCR ONNX files (FP32 and/or INT8), and `charset.txt`, validating schema, semantics, checksums, charset, and ONNX contracts in staging BEFORE committing anything to `--out`.

**Independent Test**: Invoke `edgealpr-export package` with valid detector and OCR artifacts across FP32+INT8, FP32-only, and INT8-only combinations; confirm exit code `0`, automatic `--out` creation when missing, valid `manifest.json` passing `validate`, and zero files emitted to `--out` when staging validation fails.

### Implementation for User Story 1

- [X] T010 [P] [US1] Implement upstream artifact loader and cross-consistency checker in `src/edgealpr_export/package/inputs.py` reusing `load_fp32_fragment`, `load_int8_fragment`, `load_accuracy_report`, and `detect_git_state` to resolve default fragment/report/charset paths, verify ONNX SHA-256 agreement with fragments and reports, derive deterministic `PackageMetrics.eval_dataset_hash` per [data-model.md](data-model.md) (`specs/003-packaging-validation/research.md` §3), and resolve `PackageManifest.source_git_hash`
- [X] T011 [US1] Implement package assembler in `src/edgealpr_export/package/assembler.py` building canonical `PackageManifest` (`PackageManifest.contract_version`, `PackageManifest.package_name`, `PackageManifest.package_version`, `PackageManifest.created_utc`, `PackageManifest.source_git_hash`, `PackageManifest.models`, `PackageManifest.metrics`) and `PackageMetrics` (`PackageMetrics.eval_dataset_hash`, `PackageMetrics.detector`, `PackageMetrics.ocr`) per [data-model.md](data-model.md), copying ONNX files and `charset.txt` into an isolated `tempfile.TemporaryDirectory`, running full `validate_package(staging_dir)` BEFORE commit (validate-before-emit), and atomically committing into `PackageRequest.out_dir`
- [X] T012 [US1] Wire `build_package_request` and the `package` Typer subcommand in `src/edgealpr_export/cli.py` matching `specs/003-packaging-validation/contracts/cli-package-validate-contract.md` and enforcing `PackageRequest` (`PackageRequest.package_name`, `PackageRequest.package_version`, `PackageRequest.out_dir`, `PackageRequest.detector_fp32`, `PackageRequest.detector_fp32_fragment`, `PackageRequest.detector_int8`, `PackageRequest.detector_int8_fragment`, `PackageRequest.detector_report`, `PackageRequest.ocr_fp32`, `PackageRequest.ocr_fp32_fragment`, `PackageRequest.ocr_int8`, `PackageRequest.ocr_int8_fragment`, `PackageRequest.ocr_report`, `PackageRequest.charset_path`, `PackageRequest.source_git_hash`, `PackageRequest.schema_path`, `PackageRequest.created_utc`) from [data-model.md](data-model.md)

### Tests for User Story 1

- [X] T013 [P] [US1] Add unit tests for `package/inputs.py` and `package/assembler.py` in `tests/unit/test_package_assembler.py` covering FP32+INT8, FP32-only, INT8-only, mixed-precision assembly, shared vs distinct `eval_dataset_hash` derivation, and validate-before-emit staging failure leaving `--out` uncreated/untouched
- [X] T014 [P] [US1] Add Contract A `0.1.0` schema and verifier tests in `tests/contract/test_package_contract.py` validating emitted `package` manifests directly against `../contracts/model-package/manifest.schema.json` and `../contracts/model-package/validate_manifest.py --verify-files`
- [X] T015 [US1] Add end-to-end CLI integration tests for `edgealpr-export package` (full FP32+INT8, FP32-only, INT8-only, automatic `--out` creation, validation failure emitting zero files) in `tests/integration/test_package_validate_cli.py`

**Checkpoint**: User Story 1 delivers an independently testable, validate-before-emit `edgealpr-export package` workflow.

---

## Phase 4: User Story 2 — Validate an Existing Model Package (Priority: P1)

**Goal**: Run `edgealpr-export validate <dir>` to verify an existing package's `manifest.json` against Contract A `0.1.0`, recompute SHA-256 checksums, validate `charset.txt`, inspect ONNX graph I/O contracts, and reject forbidden `.engine`/`.plan` artifacts with specific diagnostics.

**Independent Test**: Run `edgealpr-export validate <dir>` on a valid package (exit `0`), then deliberately corrupt an ONNX file's bytes, remove each required field from `manifest.json`, omit a referenced file, mismatch an ONNX tensor shape, or place a `.engine` file in `<dir>`, verifying every defective package exits non-zero with a specific diagnostic naming the defect.

### Implementation for User Story 2

- [X] T016 [US2] Wire the `validate <dir>` Typer subcommand (`--schema`, `--golden/--no-golden`) and human-readable `VALID` / per-defect `INVALID` formatting in `src/edgealpr_export/cli.py` and `src/edgealpr_export/validate/validator.py` per `specs/003-packaging-validation/contracts/cli-package-validate-contract.md` (exit `0` on valid, exit `1` on `PackageValidationError`, exit `2` on invalid `<dir>` or `--schema` path)

### Tests for User Story 2

- [X] T017 [P] [US2] Add unit tests in `tests/unit/test_package_validator.py` covering valid packages, deliberate ONNX file hash corruption (asserting file path + expected/actual SHA-256), deliberate removal of every required manifest field (`contract_version`, `package_name`, `package_version`, `created_utc`, `source_git_hash`, `models`, `metrics`, `metrics.eval_dataset_hash`, `metrics.detector`, `metrics.ocr`, `metrics.detector.fp32`, `metrics.ocr.fp32`, INT8 `calibration_dataset_hash`, INT8 `metrics.<role>.int8`), extra unknown properties, wrong contract major (`1.0.0`), missing role, duplicate `(role, precision)`, ONNX tensor name/shape/dtype mismatch (accepting `null` dynamic dims), invalid `charset.txt`/`blank_token_index`, path traversal/symlink escape, and forbidden `.engine`/`.plan` files
- [X] T018 [P] [US2] Add contract parity tests in `tests/contract/test_package_contract.py` verifying `edgealpr_export.validate` agrees with `../contracts/model-package/validate_manifest.py --verify-files` on valid packages, corrupted hashes, removed required fields, and forbidden `.engine` files
- [X] T019 [US2] Add CLI integration tests for `edgealpr-export validate <dir>` (valid pass exit `0`, corrupted hash exit `1` with specific hash message, removed required field exit `1` with field path, missing file / `.engine` file exit `1`, nonexistent `<dir>` exit `2`) in `tests/integration/test_package_validate_cli.py`

**Checkpoint**: User Stories 1 and 2 together provide full package assembly and independent package validation.

---

## Phase 5: User Story 3 — Generate Self-Contained Golden Test Fixture for Engine Conformance (Priority: P1)

**Goal**: Generate a tiny, self-contained golden test package (`edgealpr-export golden --out <dir>`) using programmatic toy ONNX models (`detector` and `ocr`, FP32 and QDQ INT8), `charset.txt`, `golden/suite.json`, and C-contiguous little-endian `.npy` reference tensors requiring zero real weights or external datasets, validated end-to-end by `edgealpr-export validate`.

**Independent Test**: Run `edgealpr-export golden --out <dir>` without weights or datasets, confirm total package size `< 1 MB`, confirm `edgealpr-export validate <dir>` exits `0` (verifying `.npy` headers and live CPU ONNX Runtime output agreement within `suite.json` tolerances), and confirm perturbing a `.npy` output beyond tolerance makes `validate` fail.

### Implementation for User Story 3

- [X] T020 [P] [US3] Implement programmatic `onnx.helper` and `onnx.numpy_helper` toy model builders in `src/edgealpr_export/golden/toy_models.py` creating canonicalized, checked tiny `detector.onnx` (FP32), `detector.int8.onnx` (QDQ INT8), `ocr.onnx` (FP32 with dynamic batch `None`), and `ocr.int8.onnx` (QDQ INT8 with dynamic batch `None`) with zero PyTorch or external dataset dependencies
- [X] T021 [US3] Implement golden suite validation in `src/edgealpr_export/validate/validator.py` validating `golden/suite.json` against `golden-suite.schema.json`, checking `.npy` headers via `numpy.lib.format` (v1.0+, C-contiguous, little-endian, non-object, `allow_pickle=False`), verifying exact dtype, concrete shape compatibility with `manifest.json` (accepting positive integers for `null` dynamic dims), finiteness (`np.isfinite`), and live single-threaded CPU ONNX Runtime element-wise conformance `|actual - expected| <= atol + rtol * |expected|` using `PrecisionTolerance` (`PrecisionTolerance.atol`, `PrecisionTolerance.rtol`) and `GoldenCase` (`GoldenCase.id`, `GoldenCase.role`, `GoldenCase.precision`, `GoldenCase.input`, `GoldenCase.outputs`) from [data-model.md](data-model.md)
- [X] T022 [US3] Implement self-contained golden fixture generator in `src/edgealpr_export/golden/generator.py` creating deterministic inputs (`np.random.default_rng(42)`), running CPU ONNX Runtime for expected outputs, writing C-contiguous little-endian `.npy` tensors via `numpy.save(..., allow_pickle=False)`, assembling `GoldenSuite` (`GoldenSuite.contract_version`, `GoldenSuite.tolerances`, `GoldenSuite.cases` per [data-model.md](data-model.md)), `manifest.json`, and `charset.txt` in staging, running full `validate_package(staging_dir, check_golden=True)` BEFORE commit, and atomically committing into `GoldenRequest.out_dir`
- [X] T023 [US3] Wire `build_golden_request` and the `golden` Typer subcommand (`--out`, `--name`, `--version`, `--source-git-hash`, `--include-int8/--no-include-int8`, `--schema`, `--created-utc`) in `src/edgealpr_export/cli.py` enforcing `GoldenRequest` (`GoldenRequest.out_dir`, `GoldenRequest.package_name`, `GoldenRequest.package_version`, `GoldenRequest.source_git_hash`, `GoldenRequest.include_int8`, `GoldenRequest.schema_path`, `GoldenRequest.created_utc`) from [data-model.md](data-model.md) and `specs/003-packaging-validation/contracts/cli-package-validate-contract.md`

### Tests for User Story 3

- [X] T024 [P] [US3] Add unit tests in `tests/unit/test_golden_generator.py` verifying programmatic toy FP32 and INT8 ONNX model validity, total golden package size `< 1 MB`, `.npy` format v1.0+ C-contiguous little-endian headers, live ORT conformance pass, and `validate` failure on perturbed `.npy` output beyond tolerance, wrong shape/dtype, big-endian/Fortran-order `.npy`, or `NaN`/`Inf` values
- [X] T025 [US3] Add CLI integration and contract tests in `tests/integration/test_package_validate_cli.py` and `tests/contract/test_package_contract.py` running `edgealpr-export golden` -> `edgealpr-export validate` -> `../contracts/model-package/validate_manifest.py --verify-files` for both `--include-int8` and `--no-include-int8`

**Checkpoint**: User Stories 1, 2, and 3 form the complete P1 MVP covering package assembly, package validation, and golden test fixture generation.

---

## Phase 6: User Story 4 — Produce Deterministic, Reproducible Model Packages (Priority: P2)

**Goal**: Guarantee that repeated invocations of `edgealpr-export package` and `edgealpr-export golden` with identical inputs produce identical cryptographic hashes for all ONNX, charset, and `.npy` files, byte-identical `golden/suite.json`, and byte-identical `manifest.json` when `created_utc` is excluded.

**Independent Test**: Run `edgealpr-export package` twice and `edgealpr-export golden` twice into distinct output directories (and across varied `PYTHONHASHSEED`) and verify identical file SHA-256 digests and byte-identical manifests excluding `created_utc`.

### Implementation & Tests for User Story 4

- [X] T026 [US4] Verify and harden canonical `(role, precision)` model ordering, `ModelProto` canonicalization, deterministic `eval_dataset_hash` combination, and sorted-key LF JSON serialization (`to_deterministic_dict()` excluding `created_utc`) across `src/edgealpr_export/package/assembler.py` and `src/edgealpr_export/golden/generator.py`
- [X] T027 [P] [US4] Add unit determinism tests for repeated `assemble_package` and `generate_golden_package` invocations (including varied `PYTHONHASHSEED`) in `tests/unit/test_package_assembler.py` and `tests/unit/test_golden_generator.py`
- [X] T028 [US4] Add end-to-end CLI double-run determinism tests comparing ONNX/charset/`.npy` SHA-256 hashes, `golden/suite.json` byte identity, and `manifest.json` byte identity excluding `created_utc` in `tests/integration/test_package_validate_cli.py`

**Checkpoint**: User Story 4 guarantees bit-exact reproducibility across repeated packaging and golden generation runs.

---

## Phase 7: User Story 5 — Enforce Accuracy Gate, Provenance, and Boundary Hygiene (Priority: P2)

**Goal**: Enforce release hygiene at packaging time: reject non-releasable INT8 reports (`AccuracyGateError` exit `4`), reject mismatched ONNX/report/fragment SHA-256 hashes, validate package metadata and `source_git_hash`, block path traversal/symlink escapes, and forbid TensorRT `.engine`/`.plan` artifacts.

**Independent Test**: Invoke `edgealpr-export package` with a gate-failed INT8 report (`releasable: false`), mismatched ONNX hash vs report, invalid package name/semver, missing git hash outside a git repo, or path-escaping `charset_file`, verifying fast failure before emission with appropriate non-zero exit codes.

### Implementation & Tests for User Story 5

- [X] T029 [US5] Harden accuracy-gate rejection (`releasable: false` or `gate.passed: false` raising `AccuracyGateError` exit `4`), ONNX-vs-fragment and ONNX-vs-report SHA-256 cross-checks, `calibration_dataset_hash`/`eval_dataset_hash` agreement checks, `package_name`/`package_version`/`source_git_hash` validation, and path-traversal/symlink-escape guards across `src/edgealpr_export/package/inputs.py`, `src/edgealpr_export/package/assembler.py`, and `src/edgealpr_export/cli.py`
- [X] T030 [P] [US5] Add negative unit tests for gate-failed INT8 rejection, mismatched report/fragment hashes, conflicting FP32/INT8 OCR charsets, invalid package name/semver, missing git hash outside git repo, and pre-existing `--out` preservation on failed re-packaging in `tests/unit/test_package_assembler.py`
- [X] T031 [US5] Add CLI integration tests verifying exit code `4` on non-releasable INT8 reports, exit code `2` on invalid metadata/missing git hash, exit code `1` on mismatched hashes/path traversal, and zero emitted `.engine`/`.plan`/signature artifacts in `tests/integration/test_package_validate_cli.py`

**Checkpoint**: User Story 5 ensures strict accuracy-gate, provenance, and boundary enforcement.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Final schema synchronization verification, full code quality gates, and end-to-end validation against `specs/003-packaging-validation/quickstart.md`.

- [X] T032 [P] Add schema synchronization contract tests in `tests/contract/test_package_contract.py` asserting byte-for-byte identity between bundled `src/edgealpr_export/manifest_fragment/schemas/manifest.schema.json` and `../contracts/model-package/manifest.schema.json`, and between bundled `golden-suite.schema.json` and `specs/003-packaging-validation/contracts/golden-suite.schema.json`
- [X] T033 Run all Constitution Verification & Quality Gates in `toolkit/`: `.venv/bin/ruff check src tests`, `.venv/bin/ruff format --check src tests`, `.venv/bin/mypy --strict src`, and `.venv/bin/pytest`
- [X] T034 Execute the end-to-end validation scenarios in `specs/003-packaging-validation/quickstart.md` (package, validate, corrupted hash, removed required field, forbidden `.engine`, golden fixture, standalone `validate_manifest.py --verify-files`, and double-run determinism)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately.
- **Foundational (Phase 2)**: Depends on Setup (`T001`–`T003`) — **BLOCKS all user stories**.
- **User Story 1 (Phase 3, P1)**: Depends on Foundational (`T004`–`T009`).
- **User Story 2 (Phase 4, P1)**: Depends on Foundational (`T004`–`T009`); shares CLI wiring cleanly with US1 (`T012`, `T016`).
- **User Story 3 (Phase 5, P1)**: Depends on Foundational (`T004`–`T009`); integrates with `validate/validator.py` (`T009`) and `cli.py`.
- **User Story 4 (Phase 6, P2)**: Depends on US1 (`T011`) and US3 (`T022`) to verify determinism end-to-end.
- **User Story 5 (Phase 7, P2)**: Depends on US1 (`T010`–`T012`) to harden and test gate/provenance/boundary checks.
- **Polish (Phase 8)**: Depends on all desired user stories (`T001`–`T031`).

### User Story Dependencies

- **US1 (P1)**: Independent after Foundational — delivers `edgealpr-export package` with staging validate-before-emit.
- **US2 (P1)**: Independent after Foundational — exposes `edgealpr-export validate <dir>` and comprehensive negative tests (hash corruption, removed required fields).
- **US3 (P1)**: Independent after Foundational — delivers programmatic toy models, `.npy` golden tensor generation, and live ORT golden conformance validation.
- **US4 (P2)**: Determinism hardening and verification across US1 and US3 outputs.
- **US5 (P2)**: Gate, provenance, and boundary hygiene hardening across US1 packaging inputs.

### Parallel Opportunities

- **Phase 1**: `T002` and `T003` can run in parallel after `T001`.
- **Phase 2**: `T004`, `T005`, `T006`, `T007`, and `T008` touch distinct files (`errors.py`, `types.py`, `builder.py`, `validate/schema.py`, `validate/onnx_checker.py`) and can be developed in parallel before `T009`.
- **Phase 3 (US1)**: `T010` (`package/inputs.py`) can be built in parallel with `T013`/`T014` scaffolding; `T013` and `T014` run in parallel once `T011` lands.
- **Phase 4 (US2)**: `T017` and `T018` can run in parallel with or right after `T016`.
- **Phase 5 (US3)**: `T020` (`golden/toy_models.py`) can run in parallel with `T021` (`validate/validator.py` golden support).
- **Phase 6–8**: `T027`, `T030`, and `T032` can run in parallel within their phases prior to `T033`.

---

## Parallel Example: Foundational & P1 Core

```bash
# Phase 2 parallel foundation tasks (distinct files):
Task: "T004 [P] Extend src/edgealpr_export/errors.py"
Task: "T005 [P] Extend src/edgealpr_export/types.py"
Task: "T006 [P] Extend src/edgealpr_export/manifest_fragment/builder.py"
Task: "T007 [P] Implement src/edgealpr_export/validate/schema.py"
Task: "T008 [P] Implement src/edgealpr_export/validate/onnx_checker.py"

# Phase 4 parallel negative validation tests (US2):
Task: "T017 [P] [US2] Add hash-corruption & removed-field unit tests in tests/unit/test_package_validator.py"
Task: "T018 [P] [US2] Add Contract A parity tests in tests/contract/test_package_contract.py"
```

---

## Implementation Strategy

### MVP First (P1 Core: US1 + US2 + US3)

1. Complete **Phase 1: Setup** (`T001`–`T003`) and **Phase 2: Foundational** (`T004`–`T009`).
2. Complete **Phase 3: US1** (`T010`–`T015`) — deliver `edgealpr-export package` with staging validate-before-emit.
3. Complete **Phase 4: US2** (`T016`–`T019`) — deliver `edgealpr-export validate <dir>` with hash-corruption & removed-field tests.
4. Complete **Phase 5: US3** (`T020`–`T025`) — deliver `edgealpr-export golden` self-contained conformance fixture.
5. **STOP and VALIDATE**: Confirm all P1 functional requirements (`FR-001`–`FR-022`) pass end-to-end.

### Incremental Delivery

1. Add **Phase 6: US4** (`T026`–`T028`) — verify deterministic manifests and artifacts across repeated runs.
2. Add **Phase 7: US5** (`T029`–`T031`) — harden accuracy-gate (`exit 4`), provenance, and path-boundary enforcement.
3. Finish **Phase 8: Polish** (`T032`–`T034`) — run schema sync tests, `ruff`, `mypy --strict`, `pytest`, and `quickstart.md` checks.

---

## Notes

- `[P]` tasks operate on separate files with no unmet dependencies.
- `[US#]` labels map each task directly to User Stories 1–5 in `specs/003-packaging-validation/spec.md`.
- Reuse Feature 001/002 `types.py`, `errors.py`, `provenance.py`, and `manifest_fragment/` parsers/validators directly—do not duplicate schemas or fragment loading logic.
- Always resolve `../contracts/model-package/manifest.schema.json` first in monorepo runs, falling back to the byte-identical bundled schema in `manifest_fragment/schemas/manifest.schema.json`.

---

## Phase 9: Convergence

- [X] T035 Enforce package-root symlink containment checks (`resolve().is_relative_to(pkg_root)`) on `manifest.json`, `golden/`, and `golden/suite.json` before reading in `src/edgealpr_export/validate/validator.py` and add unit tests in `tests/unit/test_package_validator.py` per FR-012 (partial)
- [X] T036 Cross-check `fp32_metrics` and `int8_metrics` equality between `manifest.int8.fragment.json` and `accuracy-report.json` in `src/edgealpr_export/package/inputs.py` and add mismatch unit tests in `tests/unit/test_package_assembler.py` per plan: research.md §2 (partial)
- [X] T037 Reject pre-existing forbidden `.engine` and `.plan` files in `--out` before committing in `src/edgealpr_export/package/assembler.py` and `src/edgealpr_export/golden/generator.py` and add unit tests in `tests/unit/test_package_assembler.py` and `tests/unit/test_golden_generator.py` per US5/AC4 (partial)
- [X] T038 Catch `TypeError`/`ValueError` from `np.dtype(descr)` in `_load_and_validate_npy` in `src/edgealpr_export/validate/validator.py` to report a structured `golden` `ValidationIssue` and add a malformed-descr unit test in `tests/unit/test_golden_generator.py` per FR-021 (partial)

---

## Phase 10: Convergence

- [X] T039 Support explicit `--charset` override when sibling `charset.txt` is absent or invalid alongside OCR fragments in `src/edgealpr_export/manifest_fragment/builder.py` and `src/edgealpr_export/package/inputs.py`, and add unit/CLI tests in `tests/unit/test_package_assembler.py` and `tests/integration/test_package_validate_cli.py` per FR-007 (partial)

---

## Phase 11: Convergence

- [X] T040 Enforce `gate.role == model.role`, `gate.passed is True`, and `releasable is True` on `LoadedInt8Fragment` and `load_int8_fragment` in `src/edgealpr_export/manifest_fragment/builder.py`, and add unit tests in `tests/unit/test_package_assembler.py` per FR-006 (partial)

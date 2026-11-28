---

description: "Actionable, dependency-ordered task list for 001-onnx-export"
---

# Tasks: ONNX Export Capability

**Input**: Design documents from `/specs/001-onnx-export/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/cli-export-contract.md`, `contracts/draft-manifest-fragment.schema.json`, `quickstart.md`

**Tests**: Included per `edgealpr-toolkit` Constitution Principle VI (`pytest`, `mypy --strict`, `ruff`), Constitution Determinism Gate, and `plan.md` test structure (`tests/unit/`, `tests/contract/`, `tests/integration/`).

**Organization**: Tasks are grouped by user story (`US1`–`US5`) to enable independent implementation and verification of each slice.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Maps task to a user story from `spec.md` (`[US1]`–`[US5]`; omitted in Setup, Foundational, and Polish phases)
- All paths are relative to `toolkit/` (repository root for the Python package)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Initialize the `edgealpr-export` Python 3.11+ package layout, pinned dependencies, quality tool configuration, and shared test fixtures.

- [X] T001 Create package and test directory structure (`src/edgealpr_export/export/`, `src/edgealpr_export/parity/`, `src/edgealpr_export/manifest_fragment/`, `src/edgealpr_export/manifest_fragment/schemas/`, `tests/unit/`, `tests/contract/`, `tests/integration/`) with `__init__.py` files, package `__version__` in `src/edgealpr_export/__init__.py`, and vendored `draft-manifest-fragment.schema.json` and Contract A `0.1.0` `manifest.schema.json` in `src/edgealpr_export/manifest_fragment/schemas/`
- [X] T002 Create `pyproject.toml` with `requires-python = ">=3.11,<3.14"`, exact pinned runtime and dev dependencies per `specs/001-onnx-export/research.md`, `edgealpr-export = "edgealpr_export.cli:app"` console script entry point, package-data configuration for `src/edgealpr_export/manifest_fragment/schemas/*.json`, and `ruff`, `mypy --strict`, and `pytest` configurations
- [X] T003 [P] Create non-model test scaffolding in `tests/conftest.py` (shared `tmp_path` helpers, empty/corrupted/truncated files, invalid JSON sidecar configs, and sample image fixtures with no import of `edgealpr_export.export.models`)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core error types, canonical domain dataclasses matching `specs/001-onnx-export/data-model.md`, and Typer CLI skeleton required by all user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T004 [P] Implement typed domain exception hierarchy (`ExportError`, `InputValidationError` mapped to exit `2`; `CheckpointError`, `MetadataError`, `OnnxExportError`, `ParityError`, `ManifestValidationError` mapped to exit `1`) per `specs/001-onnx-export/contracts/cli-export-contract.md` in `src/edgealpr_export/errors.py`
- [X] T005 [P] Implement frozen typed domain dataclasses and enums in `src/edgealpr_export/types.py` enforcing canonical field types and invariants from [data-model.md](data-model.md) for `ExportRequest` (`ExportRequest.role`, `ExportRequest.weights_path`, `ExportRequest.out_dir`, `ExportRequest.config_path`, `ExportRequest.samples_dir`, `ExportRequest.atol`, `ExportRequest.rtol`), `MeanStdNormalization` (`MeanStdNormalization.mean`, `MeanStdNormalization.std`), `ScaleNormalization` (`ScaleNormalization.scale`), `LetterboxResizePolicy` (`LetterboxResizePolicy.mode`, `LetterboxResizePolicy.pad_value`), `StretchResizePolicy` (`StretchResizePolicy.mode`), `InputTensorSpec` (`InputTensorSpec.tensor_name`, `InputTensorSpec.shape`, `InputTensorSpec.dtype`, `InputTensorSpec.layout`, `InputTensorSpec.color_order`, `InputTensorSpec.normalization`, `InputTensorSpec.resize_policy`), `OutputTensorDescriptor` (`OutputTensorDescriptor.tensor_name`, `OutputTensorDescriptor.shape`, `OutputTensorDescriptor.dtype`), `DetectorOutputSemantics` (`DetectorOutputSemantics.box_format`, `DetectorOutputSemantics.coords_normalized`, `DetectorOutputSemantics.nms_applied`, `DetectorOutputSemantics.score_semantics`), `DetectorOutputSpec` (`DetectorOutputSpec.tensors`, `DetectorOutputSpec.semantics`), `DetectorPostprocessSpec` (`DetectorPostprocessSpec.conf_threshold`, `DetectorPostprocessSpec.nms_iou_threshold`), `OcrOutputSemantics` (`OcrOutputSemantics.score_semantics`), `OcrOutputSpec` (`OcrOutputSpec.tensors`, `OcrOutputSpec.semantics`), `OcrPostprocessSpec` (`OcrPostprocessSpec.charset_file`, `OcrPostprocessSpec.blank_token_index`, `OcrPostprocessSpec.decoding`), `ModelEntry` (`ModelEntry.role`, `ModelEntry.file`, `ModelEntry.sha256`, `ModelEntry.precision`, `ModelEntry.input`, `ModelEntry.output`, `ModelEntry.postprocess`), `ProvenanceRecord` (`ProvenanceRecord.weights_sha256`, `ProvenanceRecord.source_git_hash`, `ProvenanceRecord.git_dirty`, `ProvenanceRecord.library_versions`), `ParitySampleResult` (`ParitySampleResult.sample_id`, `ParitySampleResult.passed`, `ParitySampleResult.max_abs_diff`, `ParitySampleResult.max_rel_diff`, `ParitySampleResult.has_non_finite`, `ParitySampleResult.failure_reason`), `ParityReport` (`ParityReport.passed`, `ParityReport.num_samples`, `ParityReport.atol`, `ParityReport.rtol`, `ParityReport.max_abs_diff`, `ParityReport.max_rel_diff`, `ParityReport.sample_source`, `ParityReport.samples`), and `DraftManifestFragment` (`DraftManifestFragment.contract_version`, `DraftManifestFragment.source_git_hash`, `DraftManifestFragment.model`, `DraftManifestFragment.provenance`, `DraftManifestFragment.parity`)
- [X] T006 Implement Typer CLI entry point (`edgealpr-export export --role --weights --out [--config] [--samples] [--atol] [--rtol]`) and centralized exit-code dispatch (`0`/`1`/`2`) per `specs/001-onnx-export/contracts/cli-export-contract.md` in `src/edgealpr_export/cli.py`

**Checkpoint**: Foundation ready — user story implementation can proceed.

---

## Phase 3: User Story 1 — Export Detector or OCR Model to FP32 ONNX (Priority: P1) 🎯 MVP

**Goal**: Enable users to run `edgealpr-export export --role detector|ocr --weights <path> --out <dir>` and obtain a validated standalone FP32 ONNX model (`detector.onnx` for YOLOX-Tiny with NMS outside the graph, or `ocr.onnx` for STN-free CTC LPRNet), creating `--out` automatically when absent.

**Independent Test**: Invoke `edgealpr-export export` once with valid `yolox_tiny` detector weights (`--role detector`) and once with valid `lprnet` OCR weights (`--role ocr`), confirming each exits `0`, creates `--out` if needed, and emits a valid FP32 ONNX model passing `onnx.checker.check_model`.

### Implementation for User Story 1

- [X] T007 [P] [US1] Implement pure-PyTorch `YOLOX-Tiny` detector (`act="relu"` CSPDarknet + PAFPN + anchor-free decoupled head with NMS outside graph) and `LPRNet` OCR (STN-free pure-CNN CTC network transposing logits to `[N, T, C]`) modules plus architecture registry in `src/edgealpr_export/export/models.py`
- [X] T008 [P] [US1] Implement safe PyTorch checkpoint loader (`torch.load(..., map_location="cpu", weights_only=True)`) with optional `--config` JSON sidecar parsing in `src/edgealpr_export/export/checkpoints.py`, constructing and validating `InputTensorSpec` (`InputTensorSpec.tensor_name`, `InputTensorSpec.shape`, `InputTensorSpec.dtype`, `InputTensorSpec.layout`, `InputTensorSpec.color_order`, `InputTensorSpec.normalization`, `InputTensorSpec.resize_policy`), `DetectorOutputSemantics` (`DetectorOutputSemantics.box_format`, `DetectorOutputSemantics.coords_normalized`, `DetectorOutputSemantics.nms_applied`, `DetectorOutputSemantics.score_semantics`), `DetectorPostprocessSpec` (`DetectorPostprocessSpec.conf_threshold`, `DetectorPostprocessSpec.nms_iou_threshold`), `OcrOutputSemantics` (`OcrOutputSemantics.score_semantics`), and `OcrPostprocessSpec` (`OcrPostprocessSpec.charset_file`, `OcrPostprocessSpec.blank_token_index`, `OcrPostprocessSpec.decoding`) per [data-model.md](data-model.md)
- [X] T009 [US1] Implement FP32 ONNX exporter using `torch.onnx.export(..., dynamo=False, opset_version=17, do_constant_folding=True, export_params=True)`, `onnx.checker.check_model`, and ONNX graph I/O tensor descriptor extraction (mapping dynamic axes to `None`) in `src/edgealpr_export/export/exporter.py`, populating `OutputTensorDescriptor` (`OutputTensorDescriptor.tensor_name`, `OutputTensorDescriptor.shape`, `OutputTensorDescriptor.dtype`) per [data-model.md](data-model.md)
- [X] T010 [US1] Wire temporary staging export, automatic `--out` directory creation, and atomic commit of `detector.onnx`/`ocr.onnx` into `src/edgealpr_export/cli.py`, constructing `ExportRequest` (`ExportRequest.role`, `ExportRequest.weights_path`, `ExportRequest.out_dir`, `ExportRequest.config_path`) per [data-model.md](data-model.md)

### Tests for User Story 1

- [X] T011 [US1] Add deterministic synthetic `yolox_tiny` detector checkpoint, `lprnet` OCR checkpoint, raw `state_dict` + sidecar config, and role-mismatch checkpoint fixtures in `tests/conftest.py`
- [X] T012 [P] [US1] Add unit tests verifying `YOLOX-Tiny` (NMS-free output tensor shape) and `LPRNet` (dynamic batch `[null, T, C]` logits) FP32 ONNX export and `onnx.checker` validation in `tests/unit/test_exporter.py`
- [X] T013 [P] [US1] Add end-to-end CLI tests verifying `--role detector`, `--role ocr`, and automatic creation of non-existent `--out` directories in `tests/integration/test_export_cli.py`

**Checkpoint**: User Story 1 independently exports valid FP32 ONNX models for both `detector` and `ocr`.

---

## Phase 4: User Story 2 — Verify Numerical Parity After Export (Priority: P1)

**Goal**: Automatically run PyTorch CPU vs. ONNX Runtime (`CPUExecutionProvider`) numerical parity verification on sample images immediately after export (`atol=1e-4`, `rtol=1e-3`, zero `NaN`/`Inf`), failing with exit code `1`, diagnostic output, and zero finalized files in `--out` on any mismatch.

**Independent Test**: Run `edgealpr-export export` on valid checkpoints and verify automatic parity passes with exit `0`; perturb an exported graph or tighten tolerance or inject non-finite outputs and verify exit `1`, discrepancy report on `stderr`, and clean `--out`.

### Implementation for User Story 2

- [X] T014 [P] [US2] Implement deterministic built-in sample image generator (3 synthetic role-appropriate images including an empty/uniform scene for zero-detection testing) and user `--samples` directory image loader in `src/edgealpr_export/parity/samples.py` respecting `ExportRequest.samples_dir` in [data-model.md](data-model.md)
- [X] T015 [P] [US2] Implement Contract A `0.1.0` image preprocessing (`color_order`, `letterbox`/`stretch` resize, `scale` and `mean`/`std` normalization, `NCHW`/`NHWC` layout) in `src/edgealpr_export/parity/preprocess.py` enforcing `InputTensorSpec.layout`, `InputTensorSpec.color_order`, `InputTensorSpec.normalization`, `InputTensorSpec.resize_policy`, `MeanStdNormalization.mean`, `MeanStdNormalization.std`, `ScaleNormalization.scale`, `LetterboxResizePolicy.mode`, `LetterboxResizePolicy.pad_value`, and `StretchResizePolicy.mode` from [data-model.md](data-model.md)
- [X] T016 [US2] Implement PyTorch CPU vs. ONNX Runtime CPU numerical parity verifier (exact shape/dtype check, `NaN`/`Inf` rejection, element-wise `|actual - expected| <= atol + rtol * |expected|`) in `src/edgealpr_export/parity/verifier.py`, consuming `ExportRequest.atol` and `ExportRequest.rtol` and producing `ParitySampleResult` (`ParitySampleResult.sample_id`, `ParitySampleResult.passed`, `ParitySampleResult.max_abs_diff`, `ParitySampleResult.max_rel_diff`, `ParitySampleResult.has_non_finite`, `ParitySampleResult.failure_reason`) and `ParityReport` (`ParityReport.passed`, `ParityReport.num_samples`, `ParityReport.atol`, `ParityReport.rtol`, `ParityReport.max_abs_diff`, `ParityReport.max_rel_diff`, `ParityReport.sample_source`, `ParityReport.samples`) per [data-model.md](data-model.md)
- [X] T017 [US2] Integrate mandatory post-export parity verification into the staged pipeline in `src/edgealpr_export/cli.py` so parity failure prints observed discrepancy vs. tolerance to `stderr`, removes staged outputs, leaves `--out` unmodified, and exits `1`

### Tests for User Story 2

- [X] T018 [P] [US2] Add unit tests covering `letterbox` (with `pad_value`), `stretch`, `RGB`/`BGR`, `scale`, `mean`/`std`, and `NCHW`/`NHWC` preprocessing math in `tests/unit/test_preprocess.py`
- [X] T019 [P] [US2] Add unit tests covering parity pass, tolerance failure reporting, `NaN`/`Inf` rejection, zero-detection raw tensor comparison, and unreadable sample image failure in `tests/unit/test_parity_verifier.py`
- [X] T020 [US2] Add CLI integration tests for automatic parity pass, custom `--samples <dir>`, and parity failure rollback (exit `1`, discrepancy stderr report, empty `--out`) in `tests/integration/test_export_cli.py`

**Checkpoint**: User Stories 1 and 2 together deliver validated FP32 ONNX exports gated by ONNX Runtime numerical parity.

---

## Phase 5: User Story 3 — Emit Draft Manifest Fragment with Provenance and Tensor Specs (Priority: P2)

**Goal**: Emit `manifest.fragment.json` (plus `charset.txt` for OCR) recording weights SHA-256, library versions, git hash/dirty/unavailable status, complete input/output/postprocess tensor specs matching `contracts/model-package/manifest.schema.json#/$defs/modelEntry` (`0.1.0`) with `null` dynamic dims, validated via `jsonschema` Draft 2020-12 before committing to `--out`.

**Independent Test**: Export both `detector` and `ocr` models and validate each `manifest.fragment.json` against both `draft-manifest-fragment.schema.json` and monorepo `contracts/model-package/manifest.schema.json#/$defs/modelEntry`; test outside-git execution and verify missing spec metadata fails hard.

### Implementation for User Story 3

- [X] T021 [P] [US3] Implement provenance collector (streaming SHA-256 file digest, git HEAD hash & dirty-tree detection returning `None` cleanly outside git repos, sorted library versions mapping) in `src/edgealpr_export/manifest_fragment/provenance.py`, populating `ProvenanceRecord` (`ProvenanceRecord.weights_sha256`, `ProvenanceRecord.source_git_hash`, `ProvenanceRecord.git_dirty`, `ProvenanceRecord.library_versions`) per [data-model.md](data-model.md)
- [X] T022 [P] [US3] Implement draft manifest fragment builder and OCR `charset.txt` writer (UTF-8, one token per line, 0-based index) in `src/edgealpr_export/manifest_fragment/builder.py`, populating `ModelEntry` (`ModelEntry.role`, `ModelEntry.file`, `ModelEntry.sha256`, `ModelEntry.precision`, `ModelEntry.input`, `ModelEntry.output`, `ModelEntry.postprocess`), `DetectorOutputSpec` (`DetectorOutputSpec.tensors`, `DetectorOutputSpec.semantics`), `OcrOutputSpec` (`OcrOutputSpec.tensors`, `OcrOutputSpec.semantics`), and `DraftManifestFragment` (`DraftManifestFragment.contract_version`, `DraftManifestFragment.source_git_hash`, `DraftManifestFragment.model`, `DraftManifestFragment.provenance`, `DraftManifestFragment.parity`) per [data-model.md](data-model.md)
- [X] T023 [P] [US3] Implement Draft 2020-12 schema and semantic validator in `src/edgealpr_export/manifest_fragment/validator.py` loading both `draft-manifest-fragment.schema.json` and `manifest.schema.json` via `importlib.resources` from `edgealpr_export.manifest_fragment.schemas` so validation succeeds from any working directory (including outside a git repo), validating `fragment["model"]` against Contract A `0.1.0` `#/$defs/modelEntry`, verifying ONNX SHA-256 and OCR `charset.txt` bounds (`blank_token_index < len(charset)`), and rejecting any `.engine`/`.plan` files
- [X] T024 [US3] Wire provenance collection, OCR `charset.txt` generation, `manifest.fragment.json` building, and pre-commit schema validation into the staged commit pipeline in `src/edgealpr_export/cli.py`

### Tests for User Story 3

- [X] T025 [P] [US3] Add unit tests for SHA-256 calculation, library version collection, and git clean/dirty/outside-git provenance behavior in `tests/unit/test_provenance.py`
- [X] T026 [P] [US3] Add contract tests validating emitted detector and OCR `manifest.fragment.json` against `specs/001-onnx-export/contracts/draft-manifest-fragment.schema.json` and monorepo `../contracts/model-package/manifest.schema.json#/$defs/modelEntry`, and asserting byte-equality between bundled `src/edgealpr_export/manifest_fragment/schemas/manifest.schema.json` and `../contracts/model-package/manifest.schema.json` as well as bundled `src/edgealpr_export/manifest_fragment/schemas/draft-manifest-fragment.schema.json` and `specs/001-onnx-export/contracts/draft-manifest-fragment.schema.json` in `tests/contract/test_manifest_fragment_contract.py`
- [X] T027 [US3] Add integration tests verifying outside-git execution (`source_git_hash: null`), `null` dynamic dim serialization, OCR `charset.txt` emission, and hard failure on missing required tensor spec fields in `tests/integration/test_export_cli.py`

**Checkpoint**: User Stories 1, 2, and 3 emit fully validated, Contract A `0.1.0`-aligned draft manifest fragments alongside parity-verified FP32 ONNX models.

---

## Phase 6: User Story 4 — Produce Deterministic, Reproducible Exports (Priority: P2)

**Goal**: Ensure repeated runs of `edgealpr-export export` with identical weights, role, and environment produce identical `.onnx` SHA-256 digests and byte-identical `manifest.fragment.json` (and `charset.txt`) files.

**Independent Test**: Run `edgealpr-export export` twice into two separate directories for both `detector` and `ocr` and assert matching `.onnx` SHA-256 hashes and byte-identical `manifest.fragment.json` contents.

### Implementation for User Story 4

- [X] T028 [US4] Enforce full export and parity determinism (fixed `random`/`numpy`/`torch` seeds, `torch.use_deterministic_algorithms(True)`, single-threaded CPU execution in PyTorch and ONNX Runtime, and canonical `onnx.ModelProto` producer/metadata normalization) in `src/edgealpr_export/export/exporter.py` and `src/edgealpr_export/parity/verifier.py`
- [X] T029 [US4] Enforce canonical deterministic file serialization (`json.dumps(..., indent=2, sort_keys=True) + "\n"`, UTF-8, LF line endings for `charset.txt`, zero wall-clock timestamps) in `src/edgealpr_export/manifest_fragment/builder.py`

### Tests for User Story 4

- [X] T030 [P] [US4] Add double-run determinism integration tests verifying identical `.onnx` SHA-256 digests and byte-identical `manifest.fragment.json` (and `charset.txt`) for both `--role detector` and `--role ocr` in `tests/integration/test_determinism.py`

**Checkpoint**: Repeated exports are verified bit-for-bit reproducible for both roles.

---

## Phase 7: User Story 5 — Report Clear Errors for Invalid Inputs and Unsupported Weights (Priority: P3)

**Goal**: Validate all CLI inputs, filesystem paths, and checkpoint payloads up front and return clear, actionable diagnostics with deterministic exit codes (`2` for CLI/path errors, `1` for checkpoint/role/spec errors) while leaving `--out` untouched on failure.

**Independent Test**: Execute `edgealpr-export export` across every invalid path, invalid role, empty/corrupt/unsupported weights, role mismatch, and unwritable `--out` scenario, verifying exact exit codes, human-readable `stderr` diagnostics, and zero leftover files.

### Implementation for User Story 5

- [X] T031 [US5] Harden pre-export CLI and filesystem validation (missing flags, invalid `--role`, nonexistent/directory/unreadable/empty `--weights`, regular-file or unwritable `--out`, negative or non-finite `--atol`/`--rtol`, invalid `--samples`/`--config`, and safe atomic replacement when `--out` already exists) in `src/edgealpr_export/cli.py`
- [X] T032 [US5] Harden checkpoint validation diagnostics (empty/truncated/corrupted file, unsupported `arch` or format, `detector`-vs-`ocr` role mismatch, strict `state_dict` load mismatch, missing mandatory `spec` parameters, invalid `blank_token_index` or empty `charset`) in `src/edgealpr_export/export/checkpoints.py`

### Tests for User Story 5

- [X] T033 [P] [US5] Add unit tests covering every checkpoint validation error path (missing/empty/corrupt file, unsupported arch, role mismatch, `state_dict` mismatch, missing spec fields, invalid sidecar `--config`) in `tests/unit/test_checkpoints.py`
- [X] T034 [US5] Add CLI integration tests covering all invalid path, invalid role, unwritable `--out`, regular-file `--out`, corrupted weights, role mismatch, and existing `--out` overwrite/rollback scenarios in `tests/integration/test_export_cli.py`

**Checkpoint**: All five user stories are implemented and independently verified.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Verify all Constitution Principle VI engineering quality gates, non-goal boundaries, and end-to-end quickstart scenarios.

- [X] T035 Run static typing and lint/format gates (`mypy --strict src tests`, `ruff check src tests`, `ruff format --check src tests`) and resolve all issues across `src/edgealpr_export/` and `tests/`
- [X] T036 Run full test suite (`pytest -v`) and verify zero out-of-scope artifacts (`.engine`, `.plan`, quantized models, training artifacts) are produced across all test scenarios
- [X] T037 Validate all end-to-end scenarios documented in `specs/001-onnx-export/quickstart.md` (detector export, OCR export, double-run determinism check, failure rollback checks)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately (`T001` → `T002`, with `T003` parallel after `T001`).
- **Foundational (Phase 2)**: Depends on Setup completion (`T004`, `T005` parallel, then `T006`) — **BLOCKS all user stories**.
- **User Story 1 (Phase 3 — P1 MVP)**: Depends on Phase 2 (`T007`, `T008` parallel → `T009` → `T010`; model fixtures `T011` after `T007`, then tests `T012`, `T013` parallel).
- **User Story 2 (Phase 4 — P1)**: Depends on Phase 2; `T014`, `T015` can run in parallel with US1; `T016` → `T017` integrates into CLI after `T010`.
- **User Story 3 (Phase 5 — P2)**: Depends on Phase 2; `T021`, `T022`, `T023` can run in parallel; `T024` integrates into CLI after `T017`.
- **User Story 4 (Phase 6 — P2)**: Depends on US1, US2, and US3 (`T028`, `T029` → `T030`).
- **User Story 5 (Phase 7 — P3)**: Depends on US1–US3 (`T031`, `T032` → `T033`, `T034`).
- **Polish (Phase 8)**: Depends on completion of all user story phases (`T035` → `T036` → `T037`).

### User Story Dependency Graph

```text
Phase 1 (Setup) ──▶ Phase 2 (Foundational)
                          │
            ┌─────────────┼─────────────┐
            ▼             ▼             ▼
         US1 (P1)      US2 (P1)*     US3 (P2)*
            └──────┬──────┘             │
                   ▼                    │
            CLI Parity Gate ◀───────────┘
                   │
            ┌──────┴──────┐
            ▼             ▼
         US4 (P2)      US5 (P3)
            └──────┬──────┘
                   ▼
             Phase 8 (Polish)

* Module-level work (samples/preprocess/verifier and provenance/builder/validator)
  can be built in parallel with US1 before wiring into cli.py.
```

### Parallel Execution Examples

```bash
# Phase 2 (Foundational) — parallel domain types & errors:
T004: Implement exception hierarchy in src/edgealpr_export/errors.py
T005: Implement frozen dataclasses in src/edgealpr_export/types.py

# Phase 3 (US1) — parallel models & checkpoint loader:
T007: Implement YOLOX-Tiny & LPRNet in src/edgealpr_export/export/models.py
T008: Implement checkpoint loader in src/edgealpr_export/export/checkpoints.py

# Phase 4 (US2) — parallel samples & Contract A preprocessing:
T014: Implement sample image loader/generator in src/edgealpr_export/parity/samples.py
T015: Implement Contract A preprocessing in src/edgealpr_export/parity/preprocess.py

# Phase 5 (US3) — parallel provenance, builder, and schema validator:
T021: Implement provenance collector in src/edgealpr_export/manifest_fragment/provenance.py
T022: Implement manifest fragment builder in src/edgealpr_export/manifest_fragment/builder.py
T023: Implement Draft 2020-12 validator in src/edgealpr_export/manifest_fragment/validator.py
```

---

## Implementation Strategy

### MVP First (User Stories 1 + 2)
1. Complete **Phase 1 (Setup)** and **Phase 2 (Foundational)**.
2. Complete **Phase 3 (US1)** for end-to-end FP32 ONNX export of both `detector` and `ocr`.
3. Immediately layer **Phase 4 (US2)** to enforce mandatory ONNX Runtime numerical parity before commit.
4. **STOP and VALIDATE**: Run `pytest tests/unit/test_exporter.py tests/unit/test_preprocess.py tests/unit/test_parity_verifier.py` and verify valid exports pass and mismatched exports fail cleanly.

### Incremental Delivery
1. **Increment 1 (MVP)**: Setup + Foundational + US1 + US2 → Validated FP32 ONNX exports with automatic parity gating.
2. **Increment 2 (Contract & Reproducibility)**: US3 + US4 → Contract A `0.1.0`-validated `manifest.fragment.json` + OCR `charset.txt` + verified double-run determinism.
3. **Increment 3 (Hardening & Quality Gates)**: US5 + Polish → Exhaustive error diagnostics, `mypy --strict`, `ruff`, full `pytest`, and `quickstart.md` verification.

---

## Phase 9: Convergence

- [X] T038 Reject `nms_applied=True` for NMS-free `yolox_tiny` checkpoints in `src/edgealpr_export/export/checkpoints.py` and add unit test coverage in `tests/unit/test_checkpoints.py` per plan: NMS outside graph constraint (partial)
- [X] T039 Validate OCR `charset` length against resolved model `num_classes` in `src/edgealpr_export/export/checkpoints.py` and against the exported output tensor class dimension in `src/edgealpr_export/manifest_fragment/validator.py`, adding tests in `tests/unit/test_checkpoints.py` and `tests/contract/test_manifest_fragment_contract.py` per FR-007 (partial)
- [X] T040 Handle `git status --porcelain` failure in `detect_git_state()` in `src/edgealpr_export/manifest_fragment/provenance.py` without returning an invalid `(commit_hash, None)` pair that raises an uncaught `ValueError` in `ProvenanceRecord`, and add unit test coverage in `tests/unit/test_provenance.py` per FR-005 (partial)

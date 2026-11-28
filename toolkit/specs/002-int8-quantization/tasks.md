---

description: "Actionable, dependency-ordered task list for 002-int8-quantization"
---

# Tasks: INT8 Quantization & Accuracy Gating

**Input**: Design documents from `/specs/002-int8-quantization/`

**Prerequisites**: `plan.md`, `spec.md`, `research.md`, `data-model.md`, `contracts/cli-quantize-contract.md`, `contracts/eval-dataset-contract.md`, `contracts/int8-manifest-fragment.schema.json`, `contracts/accuracy-report.schema.json`, `quickstart.md`

**Tests**: Included per `edgealpr-toolkit` Constitution Principle VI (`pytest`, `mypy --strict`, `ruff`), Constitution Determinism Gate, and `plan.md` test structure (`tests/unit/`, `tests/contract/`, `tests/integration/`).

**Organization**: Tasks are grouped by user story (`US1`–`US5`) to enable independent implementation and verification of each slice.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: Maps task to a user story from `spec.md` (`[US1]`–`[US5]`; omitted in Setup, Foundational, and Polish phases)
- All paths are relative to `toolkit/` (repository root for the Python package)

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Create the new `quantize/`, `evaluate/`, and `report/` subpackage layout, vendor the new JSON schemas for `importlib.resources` loading, and extend test fixtures for Feature `002-int8-quantization`.

- [X] T001 Create subpackage directories and `__init__.py` markers for `src/edgealpr_export/quantize/__init__.py`, `src/edgealpr_export/evaluate/__init__.py`, and `src/edgealpr_export/report/__init__.py` per `specs/002-int8-quantization/plan.md`
- [X] T002 [P] Copy `specs/002-int8-quantization/contracts/int8-manifest-fragment.schema.json` and `specs/002-int8-quantization/contracts/accuracy-report.schema.json` into `src/edgealpr_export/manifest_fragment/schemas/`, add `src/edgealpr_export/manifest_fragment/schemas/eval-labels.schema.json` per `specs/002-int8-quantization/contracts/eval-dataset-contract.md`, and verify `pyproject.toml` `package-data` globs include all `*.json` files
- [X] T003 [P] Extend `tests/conftest.py` with reusable fixtures for exported FP32 detector/OCR ONNX models + Feature 001 `manifest.fragment.json` (plus `charset.txt`), disjoint synthetic calibration image directories, and labeled evaluation directories (`labels.json`)

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core domain exceptions, frozen dataclasses with canonical [data-model.md](data-model.md) constraints, FP32/INT8 fragment loading/serialization/schema validation, and `edgealpr-export quantize` CLI skeleton.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T004 [P] Extend `src/edgealpr_export/errors.py` with `DatasetOverlapError` (`exit_code = 3`), `AccuracyGateError` (`exit_code = 4`), `QuantizationError` (`exit_code = 1`), and `EvaluationError` (`exit_code = 1`) matching `specs/002-int8-quantization/contracts/cli-quantize-contract.md`
- [X] T005 [P] Extend `src/edgealpr_export/types.py` with frozen dataclasses enforcing canonical constraints from [data-model.md](data-model.md): `Precision`, `ModelEntry.precision`, `ModelEntry.calibration_dataset_hash`, `QuantizeRequest` (`QuantizeRequest.model_path`, `QuantizeRequest.fragment_path`, `QuantizeRequest.calib_dir`, `QuantizeRequest.eval_dir`, `QuantizeRequest.out_dir`, `QuantizeRequest.max_map_drop`, `QuantizeRequest.max_exact_match_drop`, `QuantizeRequest.latency_warmup`, `QuantizeRequest.latency_runs`), `ImageFileRecord` (`ImageFileRecord.rel_path`, `ImageFileRecord.abs_path`, `ImageFileRecord.sha256`, `ImageFileRecord.size_bytes`), `DetectorBox` (`DetectorBox.x1`, `DetectorBox.y1`, `DetectorBox.x2`, `DetectorBox.y2`, `DetectorBox.class_id`, `DetectorBox.score`), `DetectorEvalSample` (`DetectorEvalSample.image`, `DetectorEvalSample.boxes`), `OcrEvalSample` (`OcrEvalSample.image`, `OcrEvalSample.text`), `DatasetProvenance` (`DatasetProvenance.calib_images`, `DatasetProvenance.eval_images`, `DatasetProvenance.calibration_dataset_hash`, `DatasetProvenance.eval_dataset_hash`, `DatasetProvenance.overlap_count`), `QuantizationConfig` (`QuantizationConfig.format`, `QuantizationConfig.per_channel`, `QuantizationConfig.activation_type`, `QuantizationConfig.weight_type`, `QuantizationConfig.activation_symmetric`, `QuantizationConfig.weight_symmetric`, `QuantizationConfig.reduce_range`, `QuantizationConfig.calibrate_method`, `QuantizationConfig.op_types_to_quantize`), `QuantizedOnnxArtifact` (`QuantizedOnnxArtifact.onnx_path`, `QuantizedOnnxArtifact.sha256`, `QuantizedOnnxArtifact.size_bytes`, `QuantizedOnnxArtifact.input_name`, `QuantizedOnnxArtifact.input_shape`, `QuantizedOnnxArtifact.input_dtype`, `QuantizedOnnxArtifact.output_tensors`), `DetectorAccuracyMetrics` (`DetectorAccuracyMetrics.map_50`), `OcrAccuracyMetrics` (`OcrAccuracyMetrics.plate_exact_match`, `OcrAccuracyMetrics.char_accuracy`), `LatencyStats` (`LatencyStats.mean_ms`, `LatencyStats.median_ms`, `LatencyStats.p95_ms`, `LatencyStats.min_ms`, `LatencyStats.warmup_runs`, `LatencyStats.timed_runs`, `LatencyStats.host_arch`, `LatencyStats.provider`, `LatencyStats.intra_op_num_threads`), `HostCpuLatencyComparison` (`HostCpuLatencyComparison.fp32`, `HostCpuLatencyComparison.int8`, `HostCpuLatencyComparison.speedup_ratio`), `ModelSizeComparison` (`ModelSizeComparison.fp32_bytes`, `ModelSizeComparison.int8_bytes`, `ModelSizeComparison.size_ratio`, `ModelSizeComparison.reduction_percent`), `AccuracyGateResult` (`AccuracyGateResult.role`, `AccuracyGateResult.metric_name`, `AccuracyGateResult.fp32_value`, `AccuracyGateResult.int8_value`, `AccuracyGateResult.observed_drop`, `AccuracyGateResult.max_allowed_drop`, `AccuracyGateResult.passed`), `AccuracyReport` (`AccuracyReport.contract_version`, `AccuracyReport.role`, `AccuracyReport.fp32_model_sha256`, `AccuracyReport.int8_model_sha256`, `AccuracyReport.calibration_dataset_hash`, `AccuracyReport.eval_dataset_hash`, `AccuracyReport.quantization_config`, `AccuracyReport.fp32_metrics`, `AccuracyReport.int8_metrics`, `AccuracyReport.metric_deltas`, `AccuracyReport.gate`, `AccuracyReport.releasable`, `AccuracyReport.model_size`, `AccuracyReport.host_cpu_latency`), `QuantizeProvenanceRecord` (`QuantizeProvenanceRecord.fp32_model_sha256`, `QuantizeProvenanceRecord.source_git_hash`, `QuantizeProvenanceRecord.git_dirty`, `QuantizeProvenanceRecord.library_versions`), and `Int8ManifestFragment` (`Int8ManifestFragment.contract_version`, `Int8ManifestFragment.source_git_hash`, `Int8ManifestFragment.model`, `Int8ManifestFragment.eval_dataset_hash`, `Int8ManifestFragment.metrics`, `Int8ManifestFragment.gate`, `Int8ManifestFragment.releasable`, `Int8ManifestFragment.provenance`)
- [X] T006 [P] Extend `src/edgealpr_export/manifest_fragment/builder.py` with `load_fp32_fragment` (loading Feature 001 `manifest.fragment.json`, verifying `model.sha256` against `--model`, and reading OCR `charset.txt` into typed domain specs) and `build_int8_manifest_fragment` / `write_int8_fragment_file` producing `Int8ManifestFragment` (`Int8ManifestFragment.model`, `Int8ManifestFragment.eval_dataset_hash`, `Int8ManifestFragment.metrics`, `Int8ManifestFragment.gate`, `Int8ManifestFragment.releasable`, `Int8ManifestFragment.provenance`) per [data-model.md](data-model.md)
- [X] T007 [P] Extend `src/edgealpr_export/manifest_fragment/validator.py` with `validate_int8_manifest_fragment` (checking bundled `int8-manifest-fragment.schema.json`, Contract A `0.1.0` `manifest.schema.json#/$defs/modelEntry`, `.int8.onnx` SHA-256, OCR `charset.txt`, and zero `.engine`/`.plan`/`.cache` artifacts) and `validate_accuracy_report` (checking bundled `accuracy-report.schema.json`)
- [X] T008 Extend `src/edgealpr_export/cli.py` with `build_quantize_request` and the `quantize` Typer subcommand (`--model`, `--fragment`, `--calib-dir`, `--eval-dir`, `--out`, `--max-map-drop`, `--max-exact-match-drop`, `--latency-warmup`, `--latency-runs`) mapping `ExportError` subclasses to exit codes `1`/`2`/`3`/`4` per `specs/002-int8-quantization/contracts/cli-quantize-contract.md`

**Checkpoint**: Foundation ready — user story phases can now be implemented cleanly.

---

## Phase 3: User Story 1 — Quantize FP32 Detector or OCR Model to ARM-Suitable INT8 ONNX (Priority: P1) 🎯 MVP

**Goal**: Quantize a Feature 001 FP32 detector or OCR ONNX model to an ARM64-suitable static `QDQ` `S8S8` `per_channel=True` INT8 ONNX model (`<role>.int8.onnx`), validate it structurally and on CPU ONNX Runtime, and emit releasable INT8 manifest metadata (plus `charset.txt` for OCR) into `--out` (creating `--out` automatically when absent).

**Independent Test**: Invoke `edgealpr-export quantize` on a valid FP32 detector model and a valid FP32 OCR model with disjoint calibration and labeled evaluation directories; confirm exit code `0`, `<role>.int8.onnx` using standard `QuantizeLinear`/`DequantizeLinear` ops running cleanly on `CPUExecutionProvider`, automatic creation of non-existent `--out`, and valid `manifest.int8.fragment.json`.

### Implementation for User Story 1

- [X] T009 [P] [US1] Implement deterministic ONNX Runtime `CalibrationDataReader` in `src/edgealpr_export/quantize/calibration.py` reading `InputTensorSpec` from the Feature 001 fragment, iterating `ImageFileRecord` items in canonical order, preprocessing via `edgealpr_export.parity.preprocess.preprocess_image`, and enforcing finite inputs
- [X] T010 [US1] Implement static INT8 quantizer in `src/edgealpr_export/quantize/quantizer.py` running `onnxruntime.quantization.shape_inference.quant_pre_process` and `quantize_static` with `QuantFormat.QDQ`, `per_channel=True`, `activation_type=QuantType.QInt8`, `weight_type=QuantType.QInt8`, `reduce_range=False`, `calibrate_method=CalibrationMethod.MinMax`, `extra_options={"ActivationSymmetric": False, "WeightSymmetric": True, "UseQDQContribOps": False, "QuantizeBias": True}` matching `QuantizationConfig` (`QuantizationConfig.format`, `QuantizationConfig.per_channel`, `QuantizationConfig.activation_type`, `QuantizationConfig.weight_type`, `QuantizationConfig.activation_symmetric`, `QuantizationConfig.weight_symmetric`, `QuantizationConfig.reduce_range`, `QuantizationConfig.calibrate_method`, `QuantizationConfig.op_types_to_quantize`) in [data-model.md](data-model.md), validating standard ONNX domain ops (zero `com.microsoft` or GPU/TRT ops), running `onnx.checker.check_model(full_check=True)` + CPU ORT smoke inference, and populating `QuantizedOnnxArtifact` (`QuantizedOnnxArtifact.onnx_path`, `QuantizedOnnxArtifact.sha256`, `QuantizedOnnxArtifact.size_bytes`, `QuantizedOnnxArtifact.input_name`, `QuantizedOnnxArtifact.input_shape`, `QuantizedOnnxArtifact.input_dtype`, `QuantizedOnnxArtifact.output_tensors`)
- [X] T011 [US1] Wire staged quantization, `QuantizeProvenanceRecord` (`QuantizeProvenanceRecord.fp32_model_sha256`, `QuantizeProvenanceRecord.source_git_hash`, `QuantizeProvenanceRecord.git_dirty`, `QuantizeProvenanceRecord.library_versions`) collection in `src/edgealpr_export/manifest_fragment/provenance.py`, OCR `charset.txt` copying, `manifest.int8.fragment.json` validation, automatic `--out` creation, and atomic commit into `src/edgealpr_export/cli.py`

### Tests for User Story 1

- [X] T012 [P] [US1] Add unit tests for `CalibrationDataReader` ordering/preprocessing and QDQ `S8S8` `per_channel=True` quantization (standard `QuantizeLinear`/`DequantizeLinear` nodes present, zero contrib/vendor ops, `onnx.checker` pass, CPU ORT inference pass) in `tests/unit/test_quantizer.py`
- [X] T013 [P] [US1] Add unit tests for `load_fp32_fragment` and `build_int8_manifest_fragment` in `tests/unit/test_int8_manifest.py` and Contract A `0.1.0` schema conformance tests against `../contracts/model-package/manifest.schema.json#/$defs/modelEntry` (`precision="int8"`, `calibration_dataset_hash` required) in `tests/contract/test_int8_contract.py`
- [X] T014 [US1] Add end-to-end CLI tests for `edgealpr-export quantize` on both `detector` and `ocr` models (including OCR `charset.txt` emission and automatic non-existent `--out` creation) in `tests/integration/test_quantize_cli.py`

**Checkpoint**: User Story 1 independently quantizes both `detector` and `ocr` models into ARM-CPU-suitable INT8 ONNX artifacts with validated Contract A `0.1.0` manifest fragments.

---

## Phase 4: User Story 2 — Enforce Calibration and Evaluation Dataset Disjointness and Record Dataset Hashes (Priority: P1)

**Goal**: Compute raw-byte `SHA-256` hashes for every calibration and evaluation image prior to quantization or evaluation, refuse to proceed on any content-hash overlap (even across renamed or relocated files) with exit code `3`, and deterministically compute and record `calibration_dataset_hash` and `eval_dataset_hash`.

**Independent Test**: Run `edgealpr-export quantize` with disjoint calibration and evaluation sets and confirm deterministic hashes are recorded; copy and rename a calibration image into the evaluation directory and confirm the command exits with code `3` before quantization starts and writes zero artifacts to `--out`.

### Implementation for User Story 2

- [X] T015 [US2] Implement image discovery, Pillow image decoding verification, per-file `SHA-256` hashing, cross-dataset overlap detection raising `DatasetOverlapError`, `labels.json` schema/completeness parsing, and canonical path-independent `calibration_dataset_hash` and `eval_dataset_hash` calculation in `src/edgealpr_export/quantize/datasets.py` enforcing `ImageFileRecord` (`ImageFileRecord.rel_path`, `ImageFileRecord.abs_path`, `ImageFileRecord.sha256`, `ImageFileRecord.size_bytes`), `DetectorBox` (`DetectorBox.x1`, `DetectorBox.y1`, `DetectorBox.x2`, `DetectorBox.y2`, `DetectorBox.class_id`, `DetectorBox.score`), `DetectorEvalSample` (`DetectorEvalSample.image`, `DetectorEvalSample.boxes`), `OcrEvalSample` (`OcrEvalSample.image`, `OcrEvalSample.text`), and `DatasetProvenance` (`DatasetProvenance.calib_images`, `DatasetProvenance.eval_images`, `DatasetProvenance.calibration_dataset_hash`, `DatasetProvenance.eval_dataset_hash`, `DatasetProvenance.overlap_count`) from [data-model.md](data-model.md)
- [X] T016 [US2] Wire pre-quantization `DatasetProvenance` loading and overlap rejection (prior to `quantize_static` and evaluation) into `src/edgealpr_export/cli.py`, propagating `DatasetProvenance.calibration_dataset_hash` to `ModelEntry.calibration_dataset_hash` and `DatasetProvenance.eval_dataset_hash` to `Int8ManifestFragment.eval_dataset_hash`

### Tests for User Story 2

- [X] T017 [P] [US2] Add unit tests in `tests/unit/test_datasets.py` covering content-hash disjointness detection (same name, renamed copy, nested subdirectory), intra-dataset duplicate stability, relocation/traversal-order invariance for `calibration_dataset_hash` and `eval_dataset_hash`, and hash sensitivity to any image or label byte change
- [X] T018 [US2] Add CLI integration tests in `tests/integration/test_quantize_cli.py` verifying exit code `3`, clear overlap diagnostics on `stderr`, zero quantized or manifest files emitted on overlap, and matching dataset hashes recorded in outputs when disjoint

**Checkpoint**: User Stories 1 and 2 together guarantee strict pre-quantization data hygiene and auditable dataset provenance.

---

## Phase 5: User Story 3 — Generate FP32-vs-INT8 Accuracy Report and Enforce Accuracy Gates (Priority: P1)

**Goal**: Evaluate FP32 and INT8 ONNX models on the held-out evaluation set using manifest-specified preprocessing and postprocessing, measure model file sizes and host CPU latency, emit `accuracy-report.json`, and enforce configurable accuracy gates (`<= 0.02` detector `mAP@0.5` drop, `<= 0.03` OCR exact-match drop; exit `4` and `releasable: false` on failure).

**Independent Test**: Run `edgealpr-export quantize` when accuracy stays within gate (verify exit `0`, `releasable: true`, complete `accuracy-report.json`, and `manifest.int8.fragment.json`), and when drop exceeds default or custom `--max-map-drop` / `--max-exact-match-drop` (verify exit `4`, `accuracy-report.json` with `releasable: false`, clear stderr failure summary, and no releasable `.int8.onnx` or `manifest.int8.fragment.json` left in `--out`).

### Implementation for User Story 3

- [X] T019 [P] [US3] Implement small, pure-NumPy tested metric functions (`compute_iou_matrix`, `nms_xyxy`, `compute_average_precision`, `compute_map50`, `decode_ctc_greedy`, `compute_edit_distance`, `compute_ocr_metrics`) in `src/edgealpr_export/evaluate/metrics.py` producing `DetectorAccuracyMetrics` (`DetectorAccuracyMetrics.map_50`) and `OcrAccuracyMetrics` (`OcrAccuracyMetrics.plate_exact_match`, `OcrAccuracyMetrics.char_accuracy`) from [data-model.md](data-model.md)
- [X] T020 [US3] Implement manifest-driven ONNX Runtime CPU evaluation runner in `src/edgealpr_export/evaluate/runner.py` decoding detector predictions (`box_format`, `coords_normalized`, `nms_applied`, `score_semantics`, `conf_threshold`, `nms_iou_threshold`, letterbox unpadding back to image coordinates) and OCR CTC greedy predictions (`charset`, `blank_token_index`), rejecting any `NaN`/`Inf` outputs via `EvaluationError`
- [X] T021 [P] [US3] Implement single-threaded host CPU inference latency benchmarker in `src/edgealpr_export/evaluate/benchmark.py` measuring FP32 and INT8 `LatencyStats` (`LatencyStats.mean_ms`, `LatencyStats.median_ms`, `LatencyStats.p95_ms`, `LatencyStats.min_ms`, `LatencyStats.warmup_runs`, `LatencyStats.timed_runs`, `LatencyStats.host_arch`, `LatencyStats.provider`, `LatencyStats.intra_op_num_threads`) and `HostCpuLatencyComparison` (`HostCpuLatencyComparison.fp32`, `HostCpuLatencyComparison.int8`, `HostCpuLatencyComparison.speedup_ratio`) from [data-model.md](data-model.md)
- [X] T022 [P] [US3] Implement configurable accuracy gate evaluator in `src/edgealpr_export/report/gate.py` computing `AccuracyGateResult` (`AccuracyGateResult.role`, `AccuracyGateResult.metric_name`, `AccuracyGateResult.fp32_value`, `AccuracyGateResult.int8_value`, `AccuracyGateResult.observed_drop`, `AccuracyGateResult.max_allowed_drop`, `AccuracyGateResult.passed`) from [data-model.md](data-model.md) with inclusive `observed_drop <= max_allowed_drop` semantics
- [X] T023 [US3] Implement comparison report builder, model size comparison calculator, schema validator hook, JSON writer, and human-readable CLI formatter in `src/edgealpr_export/report/generator.py` populating `ModelSizeComparison` (`ModelSizeComparison.fp32_bytes`, `ModelSizeComparison.int8_bytes`, `ModelSizeComparison.size_ratio`, `ModelSizeComparison.reduction_percent`) and `AccuracyReport` (`AccuracyReport.contract_version`, `AccuracyReport.role`, `AccuracyReport.fp32_model_sha256`, `AccuracyReport.int8_model_sha256`, `AccuracyReport.calibration_dataset_hash`, `AccuracyReport.eval_dataset_hash`, `AccuracyReport.quantization_config`, `AccuracyReport.fp32_metrics`, `AccuracyReport.int8_metrics`, `AccuracyReport.metric_deltas`, `AccuracyReport.gate`, `AccuracyReport.releasable`, `AccuracyReport.model_size`, `AccuracyReport.host_cpu_latency`) from [data-model.md](data-model.md)
- [X] T024 [US3] Integrate evaluation, host CPU benchmarking, accuracy gating, `accuracy-report.json` emission, and gate-failure handling (remove any stale releasable `<role>.int8.onnx` and `manifest.int8.fragment.json` in `--out`, emit `accuracy-report.json` with `releasable: false`, print failure summary to `stderr`, and raise `AccuracyGateError` exit `4`) into `src/edgealpr_export/cli.py`

### Tests for User Story 3

- [X] T025 [P] [US3] Add exhaustive unit tests in `tests/unit/test_metrics.py` covering `compute_iou_matrix`, `nms_xyxy`, `compute_average_precision`, `compute_map50` (including zero GT / zero predictions / multi-image matching), `decode_ctc_greedy`, `compute_edit_distance`, and `compute_ocr_metrics` against hand-computed reference values
- [X] T026 [P] [US3] Add unit tests in `tests/unit/test_gate_and_report.py` covering inclusive boundary (`observed_drop == max_allowed_drop`), negative drop (INT8 improvement), gate failure (`releasable=False`), `ModelSizeComparison`, `HostCpuLatencyComparison`, `accuracy-report.schema.json` validation, and `NaN`/`Inf` rejection in `evaluate/runner.py`
- [X] T027 [US3] Add CLI integration tests in `tests/integration/test_quantize_cli.py` covering passing detector/OCR reports (`releasable: true`), custom `--max-map-drop` / `--max-exact-match-drop` gate failure (exit `4`, `releasable: false`, no `manifest.int8.fragment.json`), and stale releasable artifact cleanup on subsequent gate failure

**Checkpoint**: User Stories 1, 2, and 3 form the complete P1 MVP delivering ARM-suitable INT8 quantization with strict data hygiene and automated accuracy gating.

---

## Phase 6: User Story 4 — Produce Deterministic, Reproducible INT8 Quantization (Priority: P2)

**Goal**: Guarantee that repeated invocations of `edgealpr-export quantize` with identical FP32 model, fragment, calibration set, evaluation set, and environment (including across different `PYTHONHASHSEED` values) yield identical `.int8.onnx` SHA-256 hashes, identical accuracy metrics, and byte-identical `manifest.int8.fragment.json` files.

**Independent Test**: Execute `edgealpr-export quantize` twice into separate directories (and across distinct `PYTHONHASHSEED` subprocesses) for both `detector` and `ocr`, and assert identical `.int8.onnx` SHA-256 digests, identical `accuracy-report.json` deterministic metrics, and byte-identical `manifest.int8.fragment.json` files.

### Implementation for User Story 4

- [X] T028 [US4] Harden `src/edgealpr_export/quantize/quantizer.py` for cross-process determinism: fix `random.seed(0)` and `np.random.seed(0)`, pass explicitly sorted `op_types_to_quantize` (avoiding ORT 1.22.0's `list(set(...))` `PYTHONHASHSEED` ordering), pin `calibration_providers=["CPUExecutionProvider"]`, canonicalize `onnx.ModelProto` (`graph.initializer` and `graph.value_info` sorted by `name`, cleared `metadata_props`, fixed `producer_name`/`producer_version`), and ensure deterministic JSON serialization (`sort_keys=True`, LF newlines, no wall-clock timestamps or latency fields) in `src/edgealpr_export/manifest_fragment/builder.py`
- [X] T029 [P] [US4] Add unit test verifying canonicalized `.int8.onnx` determinism across shuffled calibration directory discovery order and varied `PYTHONHASHSEED` in `tests/unit/test_quantizer.py`
- [X] T030 [US4] Add integration tests in `tests/integration/test_quantize_determinism.py` verifying double-run and cross-`PYTHONHASHSEED` CLI invocations produce identical `.int8.onnx` SHA-256 hashes, identical dataset hashes and accuracy/size/gate sections in `accuracy-report.json`, and byte-identical `manifest.int8.fragment.json` for both `detector` and `ocr`

**Checkpoint**: User Story 4 ensures bit-exact reproducibility of quantized ONNX models and manifest metadata across repeated runs and processes.

---

## Phase 7: User Story 5 — Report Clear Errors for Invalid Inputs and Malformed Datasets (Priority: P3)

**Goal**: Fail fast before quantization with human-readable error messages and appropriate non-zero exit codes for missing/corrupted ONNX models, missing/invalid Feature 001 fragments or SHA-256 mismatches, empty calibration/evaluation directories, unreadable images, missing/malformed/incomplete `labels.json`, out-of-charset OCR labels, invalid gate thresholds or latency flags, and unwritable `--out` paths.

**Independent Test**: Invoke `edgealpr-export quantize` across every negative input scenario and verify fast failure with specific diagnostics on `stderr`, non-zero exit codes (`1` or `2`), and zero emitted artifacts.

### Implementation for User Story 5

- [X] T031 [US5] Harden pre-quantization input, fragment, and dataset error diagnostics across `src/edgealpr_export/cli.py`, `src/edgealpr_export/manifest_fragment/builder.py`, and `src/edgealpr_export/quantize/datasets.py` (missing/non-file `--model` or `--fragment`, FP32 SHA-256 mismatch, invalid `--max-map-drop`/`--max-exact-match-drop`/`--latency-warmup`/`--latency-runs`, empty `--calib-dir`/`--eval-dir`, corrupt images, missing/malformed `labels.json`, orphan/missing sample keys, invalid detector boxes, out-of-charset OCR labels, zero total GT boxes/chars, and unwritable `--out`)
- [X] T032 [P] [US5] Expand unit tests for malformed `labels.json`, orphan/missing image labels, invalid boxes (`x2 <= x1`), out-of-charset OCR labels, empty datasets, corrupt images, and FP32 fragment SHA-256 mismatch in `tests/unit/test_datasets.py` and `tests/unit/test_int8_manifest.py`
- [X] T033 [US5] Add negative CLI error-handling tests covering all invalid paths, thresholds, corrupted ONNX files, malformed datasets, and unwritable `--out` targets in `tests/integration/test_quantize_cli.py`

**Checkpoint**: User Story 5 ensures clear, actionable fast-failure diagnostics across all invalid inputs.

---

## Phase 8: Polish & Cross-Cutting Concerns

**Purpose**: Final schema synchronization verification, full code quality gates, and end-to-end validation against `specs/002-int8-quantization/quickstart.md`.

- [X] T034 [P] Add contract assertions in `tests/contract/test_int8_contract.py` verifying bundled schemas in `src/edgealpr_export/manifest_fragment/schemas/` stay byte-identical to `specs/002-int8-quantization/contracts/int8-manifest-fragment.schema.json` and `specs/002-int8-quantization/contracts/accuracy-report.schema.json`, and confirming zero `.engine`, `.plan`, or `.cache` files are ever created
- [X] T035 Run all Constitution Verification & Quality Gates in `toolkit/`: `.venv/bin/ruff check src tests`, `.venv/bin/ruff format --check src tests`, `.venv/bin/mypy --strict src`, and `.venv/bin/pytest`
- [X] T036 Execute the end-to-end validation scenarios in `specs/002-int8-quantization/quickstart.md` and confirm all exit codes (`0`, `3`, `4`) and output artifacts match expectations

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — start immediately.
- **Foundational (Phase 2)**: Depends on Setup (`T001`–`T003`) — **BLOCKS all user stories**.
- **User Story 1 (Phase 3, P1)**: Depends on Foundational (`T004`–`T008`).
- **User Story 2 (Phase 4, P1)**: Depends on Foundational (`T004`–`T008`); integrates cleanly with US1 `cli.py` and `builder.py`.
- **User Story 3 (Phase 5, P1)**: Depends on US1 (`T010`) and US2 (`T015`) for quantized models and labeled evaluation samples.
- **User Story 4 (Phase 6, P2)**: Depends on US1 (`T010`), US2 (`T015`), and US3 (`T023`) to verify full end-to-end deterministic quantization and manifest output.
- **User Story 5 (Phase 7, P3)**: Depends on US1 (`T011`), US2 (`T015`), and US3 (`T024`) to harden and test every negative validation path.
- **Polish (Phase 8)**: Depends on all desired user stories (`T001`–`T033`).

### User Story Dependencies

- **US1 (P1)**: Independent after Foundational — delivers working QDQ `S8S8` `per_channel=True` INT8 quantization and Contract A `0.1.0` manifest fragment emission.
- **US2 (P1)**: Independent dataset hashing and overlap-rejection module (`datasets.py`), wired into `cli.py` before quantization.
- **US3 (P1)**: Independent pure-NumPy metrics (`metrics.py`), latency benchmarker (`benchmark.py`), and gate (`gate.py`) modules, integrated via `runner.py`, `generator.py`, and `cli.py`.
- **US4 (P2)**: Determinism hardening and cross-`PYTHONHASHSEED` verification across the US1–US3 pipeline.
- **US5 (P3)**: Hardens and tests invalid-input diagnostics across US1–US3 components.

### Parallel Opportunities

- **Phase 1**: `T002` and `T003` can run in parallel after `T001`.
- **Phase 2**: `T004`, `T005`, `T006`, and `T007` touch distinct files (`errors.py`, `types.py`, `builder.py`, `validator.py`) and can be developed in parallel (with `T006`/`T007`/`T008` aligning on `types.py` signatures).
- **Phase 3 (US1)**: `T009` (`calibration.py`) can be built in parallel with `T012`/`T013` test scaffolding; `T012` and `T013` run in parallel once `T010` lands.
- **Phase 5 (US3)**: `T019` (`evaluate/metrics.py`), `T021` (`evaluate/benchmark.py`), and `T022` (`report/gate.py`) have zero inter-dependencies and can be implemented in parallel; `T025` and `T026` unit tests can run in parallel.
- **Phase 7–8**: `T032` and `T034` run in parallel with or prior to `T035`.

---

## Parallel Example: User Story 3

```bash
# Launch independent pure-NumPy metrics, CPU latency benchmarker, and gate modules in parallel:
Task: "T019 [P] [US3] Implement pure-NumPy metric functions in src/edgealpr_export/evaluate/metrics.py"
Task: "T021 [P] [US3] Implement host CPU latency benchmarker in src/edgealpr_export/evaluate/benchmark.py"
Task: "T022 [P] [US3] Implement configurable accuracy gate in src/edgealpr_export/report/gate.py"

# Launch independent unit test suites in parallel once metrics/gate/report land:
Task: "T025 [P] [US3] Add unit tests in tests/unit/test_metrics.py"
Task: "T026 [P] [US3] Add unit tests in tests/unit/test_gate_and_report.py"
```

---

## Implementation Strategy

### MVP First (P1 Core: US1 + US2 + US3)

1. Complete **Phase 1: Setup** (`T001`–`T003`) and **Phase 2: Foundational** (`T004`–`T008`).
2. Complete **Phase 3: US1** (`T009`–`T014`) — validate ARM-suitable QDQ `S8S8` `per_channel=True` INT8 quantization independently.
3. Complete **Phase 4: US2** (`T015`–`T018`) — enforce pre-quantization SHA-256 overlap rejection (`exit 3`) and deterministic dataset hashing.
4. Complete **Phase 5: US3** (`T019`–`T027`) — deliver pure-NumPy `mAP@0.5` & OCR accuracy evaluation, host CPU latency & size reporting, and configurable accuracy gates (`exit 4` on fail).
5. **STOP and VALIDATE**: At this checkpoint, the toolkit satisfies every P1 functional requirement (`FR-001`–`FR-020` core flow).

### Incremental Delivery

1. Add **Phase 6: US4** (`T028`–`T030`) — guarantee cross-run and cross-`PYTHONHASHSEED` reproducibility.
2. Add **Phase 7: US5** (`T031`–`T033`) — complete negative input and malformed dataset error coverage.
3. Finish **Phase 8: Polish** (`T034`–`T036`) — run `ruff`, `mypy --strict`, `pytest`, and `quickstart.md` validation.

---

## Notes

- `[P]` tasks operate on separate files with no unmet dependencies.
- `[US#]` labels map each task directly to User Stories 1–5 in `specs/002-int8-quantization/spec.md`.
- Keep all metric functions in `src/edgealpr_export/evaluate/metrics.py` small, single-purpose, and pure NumPy (`mypy --strict` clean).
- Never store wall-clock timestamps or host CPU latency inside `manifest.int8.fragment.json` (preserve Constitution Principle I byte-identical manifests).

---

## Phase 9: Convergence

- [X] T037 Detect non-finite (NaN/Inf) FP32 calibration outputs and quantized initializers during calibration in `src/edgealpr_export/quantize/quantizer.py` and add calibration non-finite tests in `tests/unit/test_quantizer.py` per FR-018 (partial)
- [X] T038 Reject empty per-sample OCR ground-truth plate strings during pre-quantization validation in `src/edgealpr_export/quantize/datasets.py` and `src/edgealpr_export/manifest_fragment/schemas/eval-labels.schema.json` with unit tests in `tests/unit/test_datasets.py` per FR-019 (partial)
- [X] T039 Include the emitted INT8 ONNX file path and accurate pass/fail comparison operator in `format_report_summary` in `src/edgealpr_export/report/generator.py` (wired from `src/edgealpr_export/cli.py`) with tests in `tests/unit/test_gate_and_report.py` per plan: contracts/cli-quantize-contract.md (partial)

# Phase 1 Data Model: Model Packaging, Validation & Golden Test Fixture

**Feature**: `003-packaging-validation` | **Date**: 2026-11-28

## 1. Reuse Map (Existing Domain Types & Utilities — Not Duplicated)

The following frozen dataclasses and utilities already exist in `edgealpr_export` and MUST be reused directly:

| Component | Existing Location | Reused For |
| --- | --- | --- |
| `ModelRole`, `Precision`, `TensorDType`, `TensorDim` | `edgealpr_export/types.py` | Package manifest, validator, and golden suite typing |
| `InputTensorSpec`, `OutputTensorDescriptor`, `DetectorOutputSpec`, `OcrOutputSpec`, `DetectorPostprocessSpec`, `OcrPostprocessSpec` | `edgealpr_export/types.py` | Model specs inside `PackageManifest` and golden toy models |
| `ModelEntry` | `edgealpr_export/types.py` | Each entry in `PackageManifest.models` |
| `DetectorAccuracyMetrics`, `OcrAccuracyMetrics`, `AccuracyGateResult`, `AccuracyReport` | `edgealpr_export/types.py` | Validated accuracy metrics and releasability gate checks |
| `LoadedFp32Fragment`, `load_fp32_fragment`, `write_charset_file`, `_parse_input_spec`, `_parse_output_tensors`, `_serialize_json_mapping` | `edgealpr_export/manifest_fragment/builder.py` | Loading/validating FP32 fragments and writing canonical JSON/charset |
| `validate_schema_payload`, `validate_accuracy_report` | `edgealpr_export/manifest_fragment/validator.py` | JSON Schema Draft 2020-12 checks & accuracy report validation |
| `compute_sha256`, `detect_git_state` | `edgealpr_export/manifest_fragment/provenance.py` | File SHA-256 verification and automatic `source_git_hash` detection |

---

## 2. Extended & New Domain Entities

### 2.1 `LoadedInt8Fragment` (in `edgealpr_export/manifest_fragment/builder.py`)

Mirrors `LoadedFp32Fragment` for Feature 002 `manifest.int8.fragment.json` inputs:

| Field | Type | Validation / Rules |
| --- | --- | --- |
| `fragment_path` | `Path` | Readable JSON file passing `int8-manifest-fragment.schema.json` and `modelEntry` |
| `model_path` | `Path` | Existing `.onnx` file whose `compute_sha256(model_path)` == `model.sha256` |
| `model` | `ModelEntry` | Must have `precision == "int8"` and non-null `calibration_dataset_hash` |
| `source_git_hash` | `str \| None` | Optional 7–40 lowercase hex git hash |
| `eval_dataset_hash` | `str` | 64-char lowercase hex SHA-256 |
| `fp32_metrics` | `DetectorAccuracyMetrics \| OcrAccuracyMetrics` | Matches `model.role` |
| `int8_metrics` | `DetectorAccuracyMetrics \| OcrAccuracyMetrics` | Matches `model.role` |
| `gate` | `AccuracyGateResult` | Must have `passed is True` and `role == model.role` |
| `releasable` | `bool` | Must be `True` |
| `fp32_model_sha256` | `str` | From `provenance.fp32_model_sha256`; 64-char lowercase hex SHA-256 |
| `charset` | `tuple[str, ...] \| None` | Populated for `role == "ocr"` after reading & validating `charset.txt` |
| `charset_path` | `Path \| None` | Resolved path to `charset.txt` |

### 2.2 `RoleMetricsBundle` & `PackageMetrics` (in `edgealpr_export/types.py`)

Represents `manifest.json["metrics"]` per Contract A `0.1.0`:

| Entity | Field | Type | Rules |
| --- | --- | --- | --- |
| `RoleMetricsBundle` | `fp32` | `DetectorAccuracyMetrics \| OcrAccuracyMetrics` | Required for both roles |
| `RoleMetricsBundle` | `int8` | `DetectorAccuracyMetrics \| OcrAccuracyMetrics \| None` | Required when an `int8` model for that role is packaged |
| `PackageMetrics` | `eval_dataset_hash` | `str` | 64-char hex SHA-256 (verbatim when detector & OCR eval hashes match; `sha256("detector:<det>\nocr:<ocr>\n")` when distinct) |
| `PackageMetrics` | `detector` | `RoleMetricsBundle` | Holds `DetectorAccuracyMetrics` |
| `PackageMetrics` | `ocr` | `RoleMetricsBundle` | Holds `OcrAccuracyMetrics` |

### 2.3 `PackageManifest` (in `edgealpr_export/types.py`)

Represents the top-level Contract A `0.1.0` `manifest.json` document:

| Field | Type | Validation / Rules |
| --- | --- | --- |
| `contract_version` | `str` | Semver, `"0.1.0"` |
| `package_name` | `str` | Matches `^[a-z0-9][a-z0-9._-]{0,63}$` |
| `package_version` | `str` | Matches Contract A `semver` regex |
| `created_utc` | `str` | Matches `^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$` |
| `source_git_hash` | `str` | Matches `^[0-9a-f]{7,40}$` |
| `models` | `tuple[ModelEntry, ...]` | Non-empty; includes at least one `"detector"` and one `"ocr"`; unique `(role, precision)` pairs; sorted canonically by `(role, precision)` (`detector/fp32`, `detector/int8`, `ocr/fp32`, `ocr/int8`) |
| `metrics` | `PackageMetrics` | `metrics.<role>.int8` present iff an `int8` entry for `<role>` exists in `models` |

- `to_dict()`: Serializes full Contract A `0.1.0` payload.
- `to_deterministic_dict()`: Serializes full payload omitting `created_utc` for determinism comparisons.

### 2.4 `PackageRequest` (in `edgealpr_export/types.py`)

Validated CLI parameters for `edgealpr-export package`:

| Field | Type | Rules |
| --- | --- | --- |
| `package_name` | `str` | Matches `^[a-z0-9][a-z0-9._-]{0,63}$` |
| `package_version` | `str` | Valid semver |
| `out_dir` | `Path` | Writable directory or creatable under writable parent; not an existing regular file |
| `detector_fp32` | `Path \| None` | Optional `.onnx` path (at least one of `detector_fp32` or `detector_int8` required) |
| `detector_fp32_fragment` | `Path \| None` | Defaults to `<detector_fp32.parent>/manifest.fragment.json` |
| `detector_int8` | `Path \| None` | Optional `.onnx` path |
| `detector_int8_fragment` | `Path \| None` | Defaults to `<detector_int8.parent>/manifest.int8.fragment.json` |
| `detector_report` | `Path \| None` | Required (or defaulted next to `detector_int8` / `detector_fp32` as `accuracy-report.json`) |
| `ocr_fp32` | `Path \| None` | Optional `.onnx` path (at least one of `ocr_fp32` or `ocr_int8` required) |
| `ocr_fp32_fragment` | `Path \| None` | Defaults to `<ocr_fp32.parent>/manifest.fragment.json` |
| `ocr_int8` | `Path \| None` | Optional `.onnx` path |
| `ocr_int8_fragment` | `Path \| None` | Defaults to `<ocr_int8.parent>/manifest.int8.fragment.json` |
| `ocr_report` | `Path \| None` | Required (or defaulted next to `ocr_int8` / `ocr_fp32` as `accuracy-report.json`) |
| `charset_path` | `Path \| None` | Defaults to `charset_file` resolved alongside OCR fragment |
| `source_git_hash` | `str \| None` | Optional explicit 7–40 lowercase hex override; auto-detected via `detect_git_state()` if omitted |
| `schema_path` | `Path \| None` | Optional explicit `manifest.schema.json` override |
| `created_utc` | `str \| None` | Optional ISO-8601 UTC override (useful for testing/reproducible builds; defaults to current UTC time) |

### 2.5 `ValidationIssue` & `ValidationReport` (in `edgealpr_export/types.py`)

| Entity | Field | Type | Description |
| --- | --- | --- | --- |
| `ValidationIssue` | `category` | `Literal["json", "schema", "semantic", "checksum", "charset", "onnx", "forbidden_file", "golden"]` | Failure category |
| `ValidationIssue` | `path` | `str` | Failing field path or relative file path |
| `ValidationIssue` | `message` | `str` | Actionable diagnostic message |
| `ValidationReport` | `package_dir` | `Path` | Validated package root directory |
| `ValidationReport` | `valid` | `bool` | `True` iff `len(issues) == 0` |
| `ValidationReport` | `package_name` | `str \| None` | Parsed `package_name` when available |
| `ValidationReport` | `package_version` | `str \| None` | Parsed `package_version` when available |
| `ValidationReport` | `model_count` | `int` | Count of entries in `manifest.models` |
| `ValidationReport` | `golden_case_count` | `int` | Count of validated golden cases (`0` when no `golden/` suite) |
| `ValidationReport` | `issues` | `tuple[ValidationIssue, ...]` | Ordered list of detected issues |

### 2.6 Golden Fixture Entities (`PrecisionTolerance`, `GoldenCase`, `GoldenSuite`, `GoldenRequest`)

| Entity | Field | Type | Rules |
| --- | --- | --- | --- |
| `PrecisionTolerance` | `atol` | `float` | Finite `>= 0.0` (defaults: `1e-4` FP32, `1e-2` INT8) |
| `PrecisionTolerance` | `rtol` | `float` | Finite `>= 0.0` (defaults: `1e-3` FP32, `5e-2` INT8) |
| `GoldenCase` | `id` | `str` | Unique non-empty identifier (`^[A-Za-z0-9._-]+$`) |
| `GoldenCase` | `role` | `ModelRole` | `"detector"` or `"ocr"` |
| `GoldenCase` | `precision` | `Precision` | `"fp32"` or `"int8"` |
| `GoldenCase` | `input` | `str` | Safe relative `.npy` filename under `golden/` |
| `GoldenCase` | `outputs` | `tuple[str, ...]` | Non-empty tuple of safe relative `.npy` filenames under `golden/` |
| `GoldenSuite` | `contract_version` | `str` | `"0.1.0"` |
| `GoldenSuite` | `tolerances` | `dict[Precision, PrecisionTolerance]` | Must cover every precision used in `cases` (`fp32` required) |
| `GoldenSuite` | `cases` | `tuple[GoldenCase, ...]` | Non-empty; each `(role, precision)` must exist in `manifest.models` |
| `GoldenRequest` | `out_dir` | `Path` | Writable or creatable target directory |
| `GoldenRequest` | `package_name` | `str` | Defaults to `"edgealpr-golden-fixture"` |
| `GoldenRequest` | `package_version` | `str` | Defaults to `"0.1.0"` |
| `GoldenRequest` | `source_git_hash` | `str \| None` | Explicit override, git `HEAD`, or fallback `"0000000"` when outside git |
| `GoldenRequest` | `include_int8` | `bool` | Defaults to `True` (emits FP32 + INT8 toy detector and OCR) |
| `GoldenRequest` | `schema_path` | `Path \| None` | Optional explicit `manifest.schema.json` override |
| `GoldenRequest` | `created_utc` | `str \| None` | Optional ISO-8601 UTC override |

---

## 3. State Transitions

### 3.1 `edgealpr-export package` Lifecycle
```text
[CLI Input Validation] --invalid--> Exit 2 (InputValidationError)
        | valid
        v
[Load & Cross-Check Fragments + Reports + Charset]
        |--missing/malformed/hash mismatch--> Exit 1 (Manifest/PackageValidationError)
        |--INT8 gate.passed==False / releasable==False--> Exit 4 (AccuracyGateError)
        | valid
        v
[Assemble into Isolated Staging Dir (manifest.json + ONNX + charset.txt)]
        |
        v
[Run Full validate_package(staging_dir)] --any defect--> Cleanup staging, Exit 1 (--out untouched)
        | valid (0 issues)
        v
[Atomic Commit via os.replace into --out] --> Exit 0
```

### 3.2 `edgealpr-export validate <dir>` Pipeline
```text
[Check <dir> & manifest.json readable] --invalid path/JSON--> Exit 1/2
        |
        v
[Schema Check (manifest.schema.json)] --> collect issues
[Semantic Checks (roles, uniqueness, mean/std, int8 metrics, path containment)] --> collect issues
[File Existence & SHA-256 Checksums + Charset Bounds Check] --> collect issues
[ONNX Graph Inspection (check_model + input/output names, shapes, dtypes)] --> collect issues
[Forbidden TensorRT Scan (*.engine, *.plan)] --> collect issues
[Optional Golden Suite Check (suite.json + .npy headers + live ORT tolerances)] --> collect issues
        |
        +-- issues non-empty --> Print each INVALID issue to stderr, Exit 1
        +-- issues empty     --> Print VALID summary to stdout, Exit 0
```

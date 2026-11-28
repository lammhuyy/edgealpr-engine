# Implementation Plan: INT8 Quantization & Accuracy Gating

**Branch**: `002-int8-quantization` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/002-int8-quantization/spec.md`

## Summary

Extend `edgealpr-export` with the `quantize` subcommand (`edgealpr-export quantize --model <fp32.onnx> [--fragment <manifest.fragment.json>] --calib-dir <dir> --eval-dir <dir> --out <dir>`) organized cleanly into three new subpackages: `edgealpr_export/quantize/`, `edgealpr_export/evaluate/`, and `edgealpr_export/report/`. Based on Phase 0 research ([research.md](research.md)), static INT8 quantization uses `onnxruntime.quantization.quantize_static` (preceded by `quant_pre_process`) in **`QuantFormat.QDQ`** with **`per_channel=True`**, **`S8S8` (`QuantType.QInt8` activations and weights)**, asymmetric activations (`ActivationSymmetric=False`), symmetric weights (`WeightSymmetric=True`), `reduce_range=False`, `CalibrationMethod.MinMax`, an explicitly sorted `op_types_to_quantize` list (eliminating ORT's `PYTHONHASHSEED`-dependent `set()` iteration), and `ModelProto` canonicalization—producing portable, ARMv8.2-A `SDOT`-optimized INT8 ONNX models for Raspberry Pi 5. Before quantization starts, all calibration and evaluation images are hashed by file content (`SHA-256`) to enforce strict disjointness and compute deterministic `calibration_dataset_hash` and `eval_dataset_hash`. Evaluation reuses Contract A `0.1.0` preprocessing and implements pure-NumPy detector `mAP@0.5` and OCR plate exact-match / character accuracy as small tested functions, pairs them with FP32-vs-INT8 file size and host CPU latency measurements in `accuracy-report.json`, enforces configurable accuracy-drop gates (defaults: `0.02` detector `mAP@0.5`, `0.03` OCR exact-match), and emits a deterministic, schema-validated `manifest.int8.fragment.json` only when the gate passes.

## Technical Context

**Language/Version**: Python 3.11+ (`requires-python = ">=3.11,<3.14"`)

**Primary Dependencies**: Existing pinned dependencies in `toolkit/pyproject.toml` (zero new dependencies added): `onnx==1.18.0`, `onnxruntime==1.22.0`, `numpy==2.2.6`, `typer==0.16.0`, `pillow==11.2.1`, `jsonschema==4.24.0`, `torch==2.7.1` (dev: `pytest==8.4.0`, `ruff==0.12.0`, `mypy==1.15.0`, `types-jsonschema==4.23.0.20241208`)

**Storage**: Local filesystem only (input FP32 `.onnx` + Feature 001 `manifest.fragment.json` + optional `charset.txt`, `--calib-dir` images, `--eval-dir` images + `labels.json`, temporary staging directory, atomic commit to `--out`)

**Testing**: `pytest==8.4.0` (unit tests for pure-NumPy metrics, dataset hashing/overlap, QDQ quantization, report/gate logic; Contract A `0.1.0` schema tests; cross-process determinism tests; CLI end-to-end integration tests) + `mypy --strict` + `ruff check` + `ruff format --check`

**Target Platform**: Linux host CPU for deterministic quantization, evaluation, and host CPU latency reporting; produced `.int8.onnx` artifacts target Raspberry Pi 5 (ARM64 Cortex-A76 ONNX Runtime `CPUExecutionProvider`)

**Project Type**: CLI (`edgealpr-export` single entry point extended with `quantize` subcommand)

**Performance Goals**: Single-threaded deterministic CPU quantization, held-out evaluation, and host CPU warmup/timed benchmarking completing cleanly on developer hosts with zero GPU requirement

**Constraints**:
- Strict pre-quantization calibration/evaluation disjointness check by file content `SHA-256` (exit code `3` on overlap)
- Deterministic `.int8.onnx` `SHA-256`, dataset hashes, accuracy metrics, and byte-identical `manifest.int8.fragment.json` across repeated runs and processes (`PYTHONHASHSEED`-invariant)
- Standard ONNX `QDQ` operators (`UseQDQContribOps=False`), zero TensorRT `.cache`/`.engine`/`.plan` files, zero QAT
- Validate before emit: non-releasable models (`gate.passed == False`) emit diagnostic `accuracy-report.json` (`releasable: false`), never leave a releasable `.int8.onnx` or `manifest.int8.fragment.json`, and exit `4`

**Scale/Scope**: Single-model INT8 quantization per invocation (`detector` or `ocr`), reusing Feature 001's `manifest.fragment.json` contract (`0.1.0`)

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design against all eight principles in `.specify/memory/constitution.md` (v1.0.0).*

| Principle | Pre-Research Status | Post-Design Status | Compliance Evidence & Justification |
| --- | --- | --- | --- |
| **I. Reproducibility** | PASS | PASS | Exact pinned dependencies in `toolkit/pyproject.toml`; fixed seeds (`random.seed(0)`, `np.random.seed(0)`); deterministic `(sha256, rel_path)` calibration ordering; explicit sorted `op_types_to_quantize` eliminating ORT's `set()` `PYTHONHASHSEED` variance; `ModelProto` canonicalization (`initializer`/`value_info` sorting, cleared metadata); deterministic `calibration_dataset_hash` and `eval_dataset_hash`; `manifest.int8.fragment.json` excludes timestamps and run-to-run host CPU latency so repeated runs produce byte-identical manifests and identical `.int8.onnx` SHA-256 hashes. |
| **II. Validate Before Emit** | PASS | PASS | Quantization runs in a temporary staging directory. `onnx.checker.check_model(full_check=True)`, CPU ONNX Runtime session load/inference (`NaN`/`Inf` check), accuracy gate (`observed_drop <= max_allowed_drop`), SHA-256 verification, and `jsonschema` Draft 2020-12 validation against `contracts/model-package/manifest.schema.json#/$defs/modelEntry` and `int8-manifest-fragment.schema.json` MUST all pass before committing releasable files into `--out`. On gate failure, any stale releasable files in `--out` are cleared, only `accuracy-report.json` (`releasable: false`) is written, and the CLI exits non-zero (`4`). |
| **III. Accuracy Gates** | PASS | PASS | Evaluates both FP32 and INT8 on the held-out evaluation set using Contract A `0.1.0` preprocessing/postprocessing (`map_50` for detector; `plate_exact_match` and `char_accuracy` for OCR). Configurable maximum allowed drops default to `0.02` (2 percentage points) for detector `mAP@0.5` and `0.03` (3 percentage points) for OCR exact-match. Exceeding the threshold emits a full report (`baseline`, `int8`, `delta`, `threshold`, `releasable: false`), prints a clear failure summary to stderr, and exits `4`. |
| **IV. Data Hygiene** | PASS | PASS | Pre-quantization `DatasetProvenance` loader hashes every calibration and evaluation image by raw-byte `SHA-256` and rejects any intersection (`calib_hashes & eval_hashes`) immediately with exit code `3` before quantization or evaluation begins. Both `calibration_dataset_hash` (recorded in `model.calibration_dataset_hash` and `accuracy-report.json`) and `eval_dataset_hash` (recorded in `manifest.int8.fragment.json` and `accuracy-report.json`) are deterministic and path-independent. |
| **V. Manifest as Single Source of Truth** | PASS | PASS | Quantization calibration preprocessing, evaluation preprocessing, detector postprocessing (`box_format`, `coords_normalized`, `nms_applied`, `score_semantics`, `conf_threshold`, `nms_iou_threshold`), and OCR CTC decoding (`charset_file`, `blank_token_index`, `decoding`) are read exclusively from the input Feature 001 `manifest.fragment.json`. Emitted `manifest.int8.fragment.json` preserves and updates `model` (`precision: "int8"`, `calibration_dataset_hash`) without hardcoding or guessing any spec parameter. |
| **VI. Engineering Quality** | PASS | PASS | Python 3.11+, `mypy --strict`, `ruff check`, `ruff format --check`, and `pytest` enforced across all new `quantize/`, `evaluate/`, `report/` modules and tests. Exposed cleanly through the single `edgealpr-export` Typer CLI (`quantize` subcommand). Zero notebooks. |
| **VII. Boundary Discipline** | PASS | PASS | Depends solely on `contracts/model-package/` (`0.1.0`) schemas and Feature 001 fragment outputs; zero coupling to `engine/` C++ internals; never emits TensorRT `.cache`, `.engine`, or `.plan` files. |
| **VIII. Simplicity** | PASS | PASS | Uses `onnxruntime.quantization.quantize_static`, `onnx`, `numpy`, and `pillow` directly with small pure-NumPy metric functions. **Zero new third-party dependencies** are added to `toolkit/pyproject.toml`. |

**Gate Decision**: **ALL GATES PASS (8/8)** — zero Constitution violations.

## Project Structure

### Documentation (this feature)

```text
toolkit/specs/002-int8-quantization/
├── plan.md                                      # This file (/speckit-plan output)
├── research.md                                  # Phase 0 QDQ vs QOperator, S8S8, per-channel, determinism & metrics research
├── data-model.md                                # Phase 1 dataclasses, Contract A 0.1.0 updates, and state transitions
├── quickstart.md                                # Phase 1 end-to-end validation guide
├── contracts/
│   ├── cli-quantize-contract.md                 # `edgealpr-export quantize` CLI options, defaults, exit codes (0/1/2/3/4)
│   ├── eval-dataset-contract.md                 # Calibration/eval layout, `labels.json` schema, SHA-256 hashing formulas
│   ├── int8-manifest-fragment.schema.json       # Draft 2020-12 schema for `manifest.int8.fragment.json`
│   └── accuracy-report.schema.json              # Draft 2020-12 schema for `accuracy-report.json`
├── checklists/
│   └── requirements.md                          # Spec quality checklist
└── tasks.md                                     # Phase 2 output (/speckit-tasks — not created by /speckit-plan)
```

### Source Code (repository root: `toolkit/`)

```text
toolkit/
├── pyproject.toml                               # Existing pinned deps; ensure new bundled schemas under manifest_fragment/schemas/*.json are packaged
├── src/
│   └── edgealpr_export/
│       ├── __init__.py
│       ├── cli.py                               # Extended with `edgealpr-export quantize` subcommand + atomic commit/cleanup
│       ├── errors.py                            # Extended with DatasetOverlapError (exit 3), AccuracyGateError (exit 4), QuantizationError, EvaluationError
│       ├── types.py                             # Extended Precision ("fp32"|"int8"), ModelEntry.calibration_dataset_hash, QuantizeRequest, Dataset/Metric/Report/Fragment types
│       ├── export/                              # Existing Feature 001 modules (unchanged)
│       ├── parity/                              # Existing Feature 001 modules (`preprocess.py` reused for calibration & evaluation)
│       ├── manifest_fragment/
│       │   ├── provenance.py                    # Reused (`compute_sha256`, `detect_git_state`, `collect_library_versions`)
│       │   ├── builder.py                       # Extended with INT8 fragment loader (`load_fp32_fragment`) & INT8 fragment builder/serializer
│       │   ├── validator.py                     # Extended with `validate_int8_manifest_fragment` & `validate_accuracy_report`
│       │   └── schemas/                         # Packaged schemas (+ `int8-manifest-fragment.schema.json`, `accuracy-report.schema.json`, `eval-labels.schema.json`)
│       ├── quantize/
│       │   ├── __init__.py
│       │   ├── datasets.py                      # Image discovery, Pillow validation, SHA-256 overlap rejection, deterministic dataset hashes, `labels.json` parser
│       │   ├── calibration.py                   # Deterministic ORT `CalibrationDataReader` reading manifest `input` spec via `preprocess_image`
│       │   └── quantizer.py                     # `quant_pre_process`, deterministic QDQ S8S8 `per_channel=True` `quantize_static`, ONNX canonicalizer & checker
│       ├── evaluate/
│       │   ├── __init__.py
│       │   ├── metrics.py                       # Pure-NumPy `compute_iou_matrix`, `nms_xyxy`, `compute_average_precision`, `compute_map50`, `decode_ctc_greedy`, `compute_edit_distance`, `compute_ocr_metrics`
│       │   ├── runner.py                        # Manifest-driven FP32/INT8 ONNX Runtime CPU evaluator (`NaN`/`Inf` checks, box un-letterboxing, role metrics)
│       │   └── benchmark.py                     # Host CPU ORT single-threaded latency benchmarking (`mean`, `median`, `p95`, `min`, `speedup_ratio`)
│       └── report/
│           ├── __init__.py
│           ├── gate.py                          # Configurable accuracy-drop gate (`<= 0.02` detector `map_50`, `<= 0.03` OCR `plate_exact_match`)
│           └── generator.py                     # `AccuracyReport` builder, schema validation, deterministic JSON serializer, human-readable CLI formatter
└── tests/
    ├── conftest.py                              # Shared deterministic synthetic FP32 detector/OCR ONNX + disjoint calib/eval dataset fixtures
    ├── unit/
    │   ├── test_datasets.py                     # Content-based hashing, relocation invariance, renamed-copy overlap rejection (exit 3), labels validation
    │   ├── test_metrics.py                      # Pure-NumPy IoU, NMS, AP@0.5, mAP@0.5, CTC greedy decode, edit distance, OCR exact-match & char accuracy
    │   ├── test_quantizer.py                    # QDQ S8S8 per-channel quantization, standard Q/DQ ops check, CPU ORT inference, NaN/Inf rejection
    │   ├── test_gate_and_report.py              # Inclusive boundary (`drop == max`), negative drop (improvement), gate failure (`releasable: false`), latency stats
    │   └── test_int8_manifest.py                # Loading Feature 001 fragment, Contract A 0.1.0 INT8 `modelEntry` rules, schema validation
    ├── contract/
    │   └── test_int8_contract.py                # Validates emitted `model` directly against monorepo `contracts/model-package/manifest.schema.json`
    └── integration/
        ├── test_quantize_cli.py                 # End-to-end `edgealpr-export quantize` for detector & OCR, overlap exit 3, gate fail exit 4 + stale cleanup
        └── test_quantize_determinism.py         # Double-run & different-PYTHONHASHSEED determinism -> identical `.int8.onnx` SHA-256 & byte-identical `manifest.int8.fragment.json`
```

**Structure Decision**: Extend the existing `toolkit/src/edgealpr_export/` `src/`-layout package with sibling subpackages `quantize/`, `evaluate/`, and `report/` alongside `export/`, `parity/`, and `manifest_fragment/`, reusing `preprocess_image`, `compute_sha256`, `provenance`, `types`, `errors`, and `validator` cleanly without duplicating preprocessing or schema logic.

## Complexity Tracking

> Zero Constitution violations exist. Zero new third-party dependencies are added beyond the dependencies already pinned and justified in Feature `001-onnx-export` (`toolkit/pyproject.toml`).

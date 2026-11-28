# Implementation Plan: Model Packaging, Validation & Golden Test Fixture

**Branch**: `003-packaging-validation` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/003-packaging-validation/spec.md`

## Summary

Extend the existing `edgealpr-export` CLI toolkit with three cohesive subpackages—`edgealpr_export/package/`, `edgealpr_export/validate/`, and `edgealpr_export/golden/`—and three CLI subcommands (`package`, `validate`, `golden`). Based on Phase 0 research ([research.md](research.md)), packaging reuses Feature 001 (`manifest.fragment.json`, `load_fp32_fragment`, `write_charset_file`) and Feature 002 (`manifest.int8.fragment.json`, `accuracy-report.json`, `validate_accuracy_report`, `AccuracyGateError`) domain models and validators directly without duplication, computes SHA-256 digests with stdlib `hashlib` (`compute_sha256`), and validates the assembled package in an isolated temporary staging directory against `../contracts/model-package/manifest.schema.json` (with bundled fallback) via `jsonschema.Draft202012Validator` BEFORE atomically committing to `--out`. `edgealpr-export validate <dir>` exposes the same full validation pipeline (JSON syntax, schema, semantics, checksums, charset bounds, ONNX graph tensor contracts, forbidden `.engine`/`.plan` check, and optional `golden/suite.json` `.npy` + live CPU ORT tolerance verification) for standalone inspection. `edgealpr-export golden` programmatically constructs tiny, deterministic toy detector and OCR ONNX models (FP32 and QDQ INT8) via `onnx.helper`, evaluates reference inputs/outputs into C-contiguous little-endian NumPy `.npy` tensors, emits `golden/suite.json` with Contract A `0.1.0` tolerances, and validates before emit.

## Technical Context

**Language/Version**: Python 3.11+ (`requires-python = ">=3.11,<3.14"`)

**Primary Dependencies**: Existing pinned dependencies in `toolkit/pyproject.toml` (**zero new third-party dependencies**): `jsonschema==4.24.0`, `onnx==1.18.0`, `onnxruntime==1.22.0`, `numpy==2.2.6`, `typer==0.16.0`, `pillow==11.2.1`, `torch==2.7.1`, plus Python stdlib `hashlib` (dev: `pytest==8.4.0`, `ruff==0.12.0`, `mypy==1.15.0`, `types-jsonschema==4.23.0.20241208`)

**Storage**: Local filesystem only (`manifest.json`, `.onnx` model artifacts, `charset.txt`, `golden/suite.json`, `.npy` tensors; temporary staging directory with atomic `os.replace` commit)

**Testing**: `pytest==8.4.0` (unit, Contract A `0.1.0` schema, determinism, and CLI integration tests—explicitly testing hash corruption and removed required manifest fields) + `mypy --strict` + `ruff check` + `ruff format --check`

**Target Platform**: Linux host for packaging/validation/golden generation; emitted packages and golden fixtures conform strictly to Contract A `0.1.0` and Contract B `CONF-09`/`CONF-10` for the C++ inference engine

**Project Type**: CLI (`edgealpr-export` single entry point extended with `package`, `validate`, and `golden` subcommands)

**Performance Goals**: Instantaneous validation and golden fixture generation (`< 2s`), compact golden fixture (`< 1 MB` total, ~15–25 KB)

**Constraints**:
- Validate before emit: `package` and `golden` stage and run full `validate_package()` before writing to `--out`
- Reuse Feature 001/002 manifest fragment loaders, dataclasses, and `accuracy-report.json` validation without duplicating schemas or parsers
- Validate manifests against `../contracts/model-package/manifest.schema.json` (canonical monorepo contract, with byte-identical bundled fallback)
- Zero TensorRT `.engine`/`.plan` files, zero signing, zero remote distribution

**Scale/Scope**: Complete Contract A `0.1.0` packages (`detector` + `ocr` across `fp32` and/or `int8`) plus self-contained golden conformance fixture

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design against all eight principles in `.specify/memory/constitution.md` (v1.0.0).*

| Principle | Pre-Research Status | Post-Design Status | Compliance Evidence & Justification |
| --- | --- | --- | --- |
| **I. Reproducibility** | PASS | PASS | Uses exact pinned `pyproject.toml` dependencies; `package` orders `models[]` canonically by `(role, precision)` and serializes JSON deterministically (`sort_keys=True`, LF endings), producing identical artifact SHA-256s and byte-identical `manifest.json` when `created_utc` is excluded; `golden` uses fixed `np.random.default_rng(42)`, canonicalized `ModelProto`s, and deterministic `.npy` tensors so `golden/suite.json`, `.npy` files, and `.onnx` hashes are bit-identical across runs. |
| **II. Validate Before Emit** | PASS | PASS | Both `package` and `golden` assemble all files in `tempfile.TemporaryDirectory` and execute full `validate_package(staging_dir)`—`jsonschema` Draft 2020-12 check against `../contracts/model-package/manifest.schema.json`, semantic rules, `hashlib.sha256` checksum verification, charset check, ONNX graph I/O check, forbidden-file scan, and golden tolerance checks—BEFORE committing atomically to `--out`. Invalid packages are never emitted. |
| **III. Accuracy Gates** | PASS | PASS | `package` consumes validated `accuracy-report.json` files from Feature 002 (`validate_accuracy_report`), rejects any included INT8 model whose `releasable` or `gate.passed` is `False` with `AccuracyGateError` (exit `4`), and records validated `map_50`, `plate_exact_match`, and `char_accuracy` metrics verbatim into `manifest.json`. |
| **IV. Data Hygiene** | PASS | PASS | `package` enforces and preserves `calibration_dataset_hash` on every `int8` entry and `metrics.eval_dataset_hash` at top level, verifying exact hash consistency between `manifest.int8.fragment.json` and `accuracy-report.json` (combining distinct role eval hashes deterministically when detector and OCR use separate eval sets). |
| **V. Manifest as Single Source of Truth** | PASS | PASS | All `input` (tensor name, shape, dtype, layout, color order, normalization, resize policy), `output` (names, shapes, semantics), and `postprocess` (`conf_threshold`, `nms_iou_threshold`, `charset_file`, `blank_token_index`, `decoding`) parameters are copied faithfully from upstream fragments without hardcoding; `validate` verifies packaged ONNX graphs match `manifest.json` tensor signatures. |
| **VI. Engineering Quality** | PASS | PASS | All new modules under `edgealpr_export/{package,validate,golden}/` and tests target Python 3.11+, full `mypy --strict` typing, `ruff check`, `ruff format --check`, and `pytest`. All commands are exposed under the single `edgealpr-export` CLI entry point; zero notebooks. |
| **VII. Boundary Discipline** | PASS | PASS | Depends solely on Contract A (`../contracts/model-package/manifest.schema.json` & `SPEC.md` `0.1.0`) and Contract B golden suite schema (`golden/suite.json` + `.npy`). Never couples to `engine/` C++ internals and actively rejects `.engine`/`.plan` files in both `package` and `validate`. |
| **VIII. Simplicity** | PASS | PASS | Uses `jsonschema`, stdlib `hashlib`, `onnx`, `onnxruntime`, and `numpy` directly; reuses Feature 001/002 `types.py`, `errors.py`, `provenance.py`, and `manifest_fragment/` without duplication; builds tiny toy golden models directly with `onnx.helper`. **Zero new third-party dependencies** added. |

**Gate Decision**: **ALL GATES PASS (8/8)** — zero Constitution violations.

## Project Structure

### Documentation (this feature)

```text
toolkit/specs/003-packaging-validation/
├── plan.md                                      # This file (/speckit-plan output)
├── research.md                                  # Phase 0 design decisions
├── data-model.md                                # Phase 1 entity definitions, reuse map & state flows
├── quickstart.md                                # Phase 1 runnable validation & negative test guide
├── contracts/
│   ├── cli-package-validate-contract.md         # CLI contract for `package`, `validate`, and `golden`
│   └── golden-suite.schema.json                 # Draft 2020-12 schema for `golden/suite.json`
├── checklists/
│   └── requirements.md                          # Spec quality checklist
└── tasks.md                                     # Phase 2 output (/speckit-tasks — not created by /speckit-plan)
```

### Source Code (repository root: `toolkit/`)

```text
toolkit/
├── pyproject.toml                               # Existing pinned deps (package-data includes golden-suite.schema.json)
├── src/
│   └── edgealpr_export/
│       ├── __init__.py
│       ├── cli.py                               # Extended with `package`, `validate`, and `golden` subcommands
│       ├── errors.py                            # Extended with PackageValidationError (exit 1) & GoldenGenerationError (exit 1)
│       ├── types.py                             # Extended with PackageRequest, PackageManifest, PackageMetrics, ValidationReport, GoldenSuite, GoldenRequest
│       ├── export/                              # Existing Feature 001 (unchanged)
│       ├── parity/                              # Existing Feature 001 (unchanged)
│       ├── quantize/                            # Existing Feature 002 (unchanged)
│       ├── evaluate/                            # Existing Feature 002 (unchanged)
│       ├── report/                              # Existing Feature 002 (unchanged)
│       ├── manifest_fragment/
│       │   ├── provenance.py                    # Reused (`compute_sha256`, `detect_git_state`)
│       │   ├── builder.py                       # Extended with `load_int8_fragment` & `load_accuracy_report` (reuses parsing/schemas)
│       │   ├── validator.py                     # Reused (`validate_schema_payload`, `validate_accuracy_report`)
│       │   └── schemas/
│       │       ├── manifest.schema.json         # Existing Contract A 0.1.0 bundled fallback
│       │       └── golden-suite.schema.json     # Bundled golden/suite.json Draft 2020-12 schema
│       ├── package/
│       │   ├── __init__.py
│       │   ├── inputs.py                        # Load & cross-check upstream FP32/INT8 fragments, accuracy reports, charset & git hash
│       │   └── assembler.py                     # Build PackageManifest, stage package, run validate-before-emit, atomic commit
│       ├── validate/
│       │   ├── __init__.py
│       │   ├── schema.py                        # Resolve `../contracts/model-package/manifest.schema.json` (fallback bundled) & run jsonschema checks
│       │   ├── onnx_checker.py                  # Verify ONNX structural validity and graph I/O names, shapes (null=dynamic), dtypes vs manifest
│       │   └── validator.py                     # Full package validator: JSON, schema, semantics, hashlib sha256, charset, ONNX, .engine ban, golden .npy + tolerances
│       └── golden/
│           ├── __init__.py
│           ├── toy_models.py                    # Programmatic `onnx.helper` tiny FP32 & QDQ INT8 detector and OCR toy models
│           └── generator.py                     # Generate `.npy` reference tensors, `golden/suite.json`, `manifest.json`, validate-before-emit & atomic commit
└── tests/
    ├── conftest.py                              # Extended with packaged-dir & upstream artifact helper fixtures if needed
    ├── unit/
    │   ├── test_package_assembler.py            # Role/precision assembly, gate-fail rejection, hash cross-checks, validate-before-emit
    │   ├── test_package_validator.py            # Corrupt SHA-256, removed required fields, extra props, bad major, ONNX mismatch, symlink escape, .engine ban
    │   └── test_golden_generator.py             # Toy ONNX build, .npy header/endianness/contiguity, tolerance failures, <1MB size
    ├── contract/
    │   └── test_package_contract.py             # Direct validation against `../contracts/model-package/manifest.schema.json` & `validate_manifest.py`
    └── integration/
        └── test_package_validate_cli.py         # End-to-end `package`, `validate`, `golden` CLI runs, corrupt-hash & removed-field CLI tests, determinism
```

**Structure Decision**: Extend `toolkit/src/edgealpr_export/` with three sibling subpackages—`package/`, `validate/`, and `golden/`—matching the existing modular architecture (`export/`, `parity/`, `quantize/`, `evaluate/`, `report/`, `manifest_fragment/`). All upstream manifest fragment parsing, `accuracy-report.json` validation, domain dataclasses, and `hashlib` SHA-256 helpers are reused directly from `manifest_fragment/`, `types.py`, and `errors.py`.

## Complexity Tracking

> Zero Constitution violations exist. Zero new third-party dependencies are added beyond `toolkit/pyproject.toml`.

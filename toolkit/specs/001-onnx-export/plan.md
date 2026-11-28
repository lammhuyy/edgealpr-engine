# Implementation Plan: ONNX Export Capability

**Branch**: `001-onnx-export` | **Date**: 2026-11-28 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `specs/001-onnx-export/spec.md`

## Summary

Implement the deterministic FP32 ONNX export capability for `edgealpr-toolkit` exposed via `edgealpr-export export --role detector|ocr --weights <path> --out <dir>`. Based on Phase 0 research ([research.md](research.md)), the toolkit supports two lightweight, pure-CNN, ARM64/TensorRT INT8-friendly PyTorch architectures with zero heavy ML framework dependencies: **YOLOX-Tiny** (`act="relu"` edge profile, Apache-2.0, **NMS outside the graph**) for license-plate detection and **LPRNet** (STN-free CTC network, Apache-2.0/MIT) for plate OCR. Every export stages outputs in a temporary directory, runs deterministic PyTorch-vs-ONNX Runtime numerical parity verification on sample images (`atol=1e-4, rtol=1e-3` per Contract A `SPEC.md`), emits a Contract A `0.1.0`-aligned `manifest.fragment.json` (plus `charset.txt` for OCR) validated via `jsonschema` Draft 2020-12 against `contracts/model-package/manifest.schema.json#/$defs/modelEntry`, and commits finalized artifacts to `--out` only when all checks pass.

## Technical Context

**Language/Version**: Python 3.11+ (`requires-python = ">=3.11,<3.14"`)

**Primary Dependencies**: Pinned versions — `torch==2.7.1`, `onnx==1.18.0`, `onnxruntime==1.22.0`, `numpy==2.2.6`, `typer==0.16.0`, `pillow==11.2.1`, `jsonschema==4.24.0` (dev: `pytest==8.4.0`, `ruff==0.12.0`, `mypy==1.15.0`, `types-jsonschema==4.23.0.20241208`)

**Storage**: Local filesystem only (`--weights` input checkpoint, optional `--config`/`--samples`, staged temporary directory, atomic commit to `--out`)

**Testing**: `pytest==8.4.0` (unit, Contract A `0.1.0` schema conformance, determinism double-run hash/byte-identity, and CLI end-to-end tests) + `mypy --strict` + `ruff check` + `ruff format --check`

**Target Platform**: Linux host (CPU deterministic export) producing portable FP32 ONNX models targeting Raspberry Pi 5 (ARM64 ONNX Runtime) and NVIDIA RTX 5000 (TensorRT)

**Project Type**: CLI (`edgealpr-export` single entry point with `export` subcommand)

**Performance Goals**: Deterministic single-threaded CPU export and 3-sample parity check completing in seconds per model on a standard developer host, with zero GPU requirement for export or CI testing

**Constraints**:
- Byte-identical `manifest.fragment.json` and identical `.onnx` SHA-256 across repeated runs with identical inputs
- NMS strictly outside the detector ONNX graph (`nms_applied: false`)
- Exact field-name and schema conformance to `contracts/model-package/manifest.schema.json` (`0.1.0`)
- Validate before emit: zero finalized artifacts written to `--out` if ONNX validation, parity check, or schema validation fails
- No quantization, no full packaging, no training, no TensorRT `.engine`/`.plan` files

**Scale/Scope**: Single-model FP32 export per invocation (`detector` or `ocr`), two supported reference architectures (`yolox_tiny`, `lprnet`), three default deterministic parity samples (overridable via `--samples`)

## Constitution Check

*GATE: Evaluated before Phase 0 research and re-checked after Phase 1 design against all eight principles in `.specify/memory/constitution.md` (v1.0.0).*

| Principle | Pre-Research Status | Post-Design Status | Compliance Evidence & Justification |
| --- | --- | --- | --- |
| **I. Reproducibility** | PASS | PASS | All runtime/dev dependencies are pinned to exact versions; export fixes `random`/`numpy`/`torch` seeds, enables `torch.use_deterministic_algorithms(True)`, runs single-threaded CPU export/inference, canonicalizes ONNX metadata, omits wall-clock timestamps from `manifest.fragment.json`, and sorts JSON keys. Automated tests assert identical `.onnx` SHA-256 and byte-identical `manifest.fragment.json` across repeated runs. (`calibration_dataset_hash` applies only to INT8 models per Contract A `0.1.0`.) |
| **II. Validate Before Emit** | PASS | PASS | Export runs inside a temporary staging directory. `onnx.checker.check_model`, PyTorch-vs-ONNX Runtime numerical parity (`atol=1e-4, rtol=1e-3`, finite checks), SHA-256 computation, and `jsonschema` Draft 2020-12 validation of `model` against `contracts/model-package/manifest.schema.json#/$defs/modelEntry` (and the full fragment schema) MUST all pass before files are committed into `--out`. Any failure cleans up staging and exits non-zero. |
| **III. Accuracy Gates** | N/A (Scoped Out) | N/A (Scoped Out) | INT8 quantization and held-out mAP@0.5 / OCR exact-match delta gating are explicitly out of scope for `001-onnx-export` (non-goal: quantization). This feature enforces the FP32 numerical parity gate (`atol=1e-4, rtol=1e-3`, non-zero exit + clear report on failure) required by `spec.md` and Contract A `SPEC.md` Section 4. |
| **IV. Data Hygiene** | N/A (Scoped Out) | N/A (Scoped Out) | No calibration or evaluation datasets are consumed in FP32-only export. Sample images used for numerical parity verification are purely smoke-test inputs for graph equivalence and are never recorded as calibration or evaluation datasets. |
| **V. Manifest as Single Source of Truth** | PASS | PASS | `manifest.fragment.json` populates every `input`, `output`, and `postprocess` field defined in Contract A `0.1.0` (`tensor_name`, `shape` with `null` dynamic dims, `dtype`, `layout`, `color_order`, `normalization`, `resize_policy`, `box_format`, `coords_normalized`, `nms_applied`, `score_semantics`, `conf_threshold`, `nms_iou_threshold`, `charset_file`, `blank_token_index`, `decoding`). Parity preprocessing reads directly from this spec. Missing required spec metadata fails hard rather than inventing defaults. |
| **VI. Engineering Quality** | PASS | PASS | Python 3.11+, `mypy --strict`, `ruff check`, `ruff format --check`, and `pytest` configured in `toolkit/pyproject.toml`. Single CLI entry point `edgealpr-export` with `export` subcommand via Typer. Zero notebooks. |
| **VII. Boundary Discipline** | PASS | PASS | Toolkit depends solely on `contracts/model-package/` (`0.1.0`); zero coupling to `engine/` C++ internals; never emits `.engine` or `.plan` files. |
| **VIII. Simplicity** | PASS (with documented deps) | PASS (with documented deps) | Pure PyTorch (`torch`), `onnx`, `onnxruntime`, and `numpy` handle all modeling, export, and parity math—avoiding heavy frameworks (`ultralytics`, `paddleocr`, `opencv-python`). Every added third-party dependency (`typer`, `pillow`, `jsonschema`, plus Principle VI dev tools) has an explicit one-line justification in [research.md](research.md#7-pinned-dependency-matrix--principle-viii-justifications) and the Complexity Tracking section below. |

**Gate Decision**: **ALL GATES PASS** (zero unjustified constitution violations).

## Project Structure

### Documentation (this feature)

```text
toolkit/specs/001-onnx-export/
├── plan.md                                      # This file (/speckit-plan output)
├── research.md                                  # Phase 0 architecture, determinism, and dependency research
├── data-model.md                                # Phase 1 entities, Contract 0.1.0 mappings, and state machine
├── quickstart.md                                # Phase 1 end-to-end validation guide
├── contracts/
│   ├── cli-export-contract.md                   # CLI interface, exit codes, and checkpoint envelope contract
│   └── draft-manifest-fragment.schema.json      # Draft 2020-12 schema aligned with Contract A 0.1.0
├── checklists/
│   └── requirements.md                          # Spec quality checklist
└── tasks.md                                     # Phase 2 output (/speckit-tasks — not created here)
```

### Source Code (repository root: `toolkit/`)

```text
toolkit/
├── pyproject.toml                               # Pinned Python 3.11+ deps, edgealpr-export script, package-data for manifest_fragment/schemas/*.json, ruff/mypy/pytest config
├── src/
│   └── edgealpr_export/
│       ├── __init__.py                          # Package version and public metadata
│       ├── cli.py                               # Typer CLI entry point (`edgealpr-export export`)
│       ├── errors.py                            # Typed domain/validation exception hierarchy mapped to exit codes
│       ├── types.py                             # Frozen dataclasses for ExportRequest, Input/Output/Postprocess specs, ParityReport
│       ├── export/
│       │   ├── __init__.py
│       │   ├── models.py                        # Pure-PyTorch YOLOX-Tiny (detector) and LPRNet (CTC OCR) modules
│       │   ├── checkpoints.py                   # Safe `weights_only=True` loader, role/arch/spec validation, sidecar config support
│       │   └── exporter.py                      # Deterministic seeding, `torch.onnx.export` FP32, ONNX canonicalization & checker
│       ├── parity/
│       │   ├── __init__.py
│       │   ├── samples.py                       # Built-in deterministic sample image generator + `--samples` image directory loader
│       │   ├── preprocess.py                    # Contract A `0.1.0` color_order, letterbox/stretch resize, mean-std/scale normalization
│       │   └── verifier.py                      # Deterministic PyTorch CPU vs ONNX Runtime CPU comparison (`atol`/`rtol`, NaN/Inf check)
│       └── manifest_fragment/
│           ├── __init__.py
│           ├── provenance.py                    # SHA-256 hashing, git hash/dirty detection (safe outside git), pinned library versions
│           ├── builder.py                       # Builds Contract A `0.1.0` `modelEntry` + `manifest.fragment.json` + OCR `charset.txt`
│           ├── validator.py                     # Loads bundled schemas via `importlib.resources` for CWD-independent validation (including outside git repos) against Contract A `0.1.0` `#/$defs/modelEntry` & fragment schema
│           └── schemas/                         # Packaged JSON schemas (draft-manifest-fragment.schema.json & Contract A 0.1.0 manifest.schema.json)
└── tests/
    ├── conftest.py                              # Deterministic synthetic YOLOX-Tiny & LPRNet checkpoint fixtures
    ├── unit/
    │   ├── test_checkpoints.py                  # Missing/empty/corrupt/unsupported/role-mismatch/missing-spec error handling
    │   ├── test_exporter.py                     # YOLOX-Tiny NMS-free and LPRNet CTC FP32 ONNX export + `onnx.checker` tests
    │   ├── test_preprocess.py                   # Letterbox, stretch, RGB/BGR, scale & mean/std Contract A normalization math
    │   ├── test_provenance.py                   # SHA-256, library versions, git clean/dirty/outside-repo handling
    │   └── test_parity_verifier.py              # Passing parity, tolerance failure, NaN/Inf rejection, zero-detection tensor handling
    ├── contract/
    │   └── test_manifest_fragment_contract.py   # Validates emitted `model` directly against monorepo `contracts/model-package/manifest.schema.json`
    └── integration/
        ├── test_export_cli.py                   # End-to-end `edgealpr-export export` for detector & OCR, atomic rollback on failure, error exit codes
        └── test_determinism.py                  # Repeated detector & OCR runs -> identical `.onnx` SHA-256 & byte-identical `manifest.fragment.json`
```

**Structure Decision**: Use a `src/`-layout single Python package rooted at `toolkit/` (`toolkit/src/edgealpr_export/{export,parity,manifest_fragment}/` and `toolkit/tests/`), matching the requested package structure cleanly and keeping future `quantize`, `evaluate`, and `package` subcommands trivial to add as sibling subpackages under `edgealpr_export/` without reorganizing code.

## Complexity Tracking

> No Constitution violations exist. Per **Principle VIII (Simplicity)**, the table below records the one-line justification for every third-party runtime dependency added beyond the four core standard libraries (`torch`, `onnx`, `onnxruntime`, `numpy`).

| Added Dependency | Pinned Version | One-Line Justification | Simpler Alternative Rejected Because |
| --- | --- | --- | --- |
| `typer` | `0.16.0` | Type-annotated CLI entry point (`edgealpr-export export`) with strict enum/path parsing and subcommand extensibility. | `argparse` lacks native type-hint validation and scales poorly across future `export`/`quantize`/`package` subcommands (and `typer` was explicitly requested). |
| `pillow` | `11.2.1` | Lightweight PNG/JPEG decoding and deterministic `letterbox`/`stretch` image resizing for parity samples. | Pure-stdlib has no PNG/JPEG decoder or bilinear image resizer, and `opencv-python` is a heavy binary dependency avoided by Principle VIII. |
| `jsonschema` | `4.24.0` | Draft 2020-12 validation of emitted fragments against `contracts/model-package/manifest.schema.json#/$defs/modelEntry` before commit. | Hand-rolled dict checks risk drifting from the authoritative Contract A `0.1.0` JSON Schema (which already uses `jsonschema` in `validate_manifest.py`). |

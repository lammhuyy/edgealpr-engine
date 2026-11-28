<!--
Sync Impact Report
- Version change: unratified template -> 1.0.0
- Modified principles:
  - [PRINCIPLE_1_NAME] -> I. Reproducibility
  - [PRINCIPLE_2_NAME] -> II. Validate Before Emit
  - [PRINCIPLE_3_NAME] -> III. Accuracy Gates
  - [PRINCIPLE_4_NAME] -> IV. Data Hygiene
  - [PRINCIPLE_5_NAME] -> V. Manifest as Single Source of Truth
  - [PRINCIPLE_6_NAME] -> VI. Engineering Quality
  - [PRINCIPLE_7_NAME] -> VII. Boundary Discipline
  - [PRINCIPLE_8_NAME] -> VIII. Simplicity
- Added sections: Technical & Runtime Constraints, Verification & Quality Gates
- Removed sections: None
- Follow-up TODOs: None
-->

# edgealpr-toolkit Constitution

`edgealpr-toolkit` is a Python 3.11+ CLI that exports a license-plate detector and a plate OCR
model to ONNX, INT8-quantizes them, validates accuracy, and emits a model package consumed by a
separate C++ inference engine.

## Core Principles

### I. Reproducibility
Every export MUST be deterministic given pinned dependency versions, fixed random seeds, and a
recorded calibration-dataset hash. Re-running an export with identical inputs MUST produce
byte-identical manifests when timestamp fields are excluded.

### II. Validate Before Emit
The toolkit MUST NOT write a model package that fails validation against the model-package
contract (version `0.1.0`) JSON Schema or artifact checksum checks. Validation MUST pass in full
before any package files are written to the final output path.

### III. Accuracy Gates
Every INT8 model MUST stay within a configured delta of its FP32 baseline on the held-out
evaluation set, measured by detector mAP@0.5 and OCR plate exact-match rate. If a gate fails, the
export MUST exit with a non-zero status code and emit a clear report of baseline, INT8, delta, and
threshold values.

### IV. Data Hygiene
Calibration and evaluation datasets MUST be strictly disjoint (zero shared samples). The toolkit
MUST enforce disjointness before quantization or evaluation, fail immediately on overlap, and
record hashes for both datasets in the manifest.

### V. Manifest as Single Source of Truth
The manifest MUST explicitly specify all preprocessing and postprocessing parameters: input
layout, color order, normalization, resize policy, output box format, NMS applied or not, charset,
and CTC blank index. Preprocessing and postprocessing assumptions MUST NOT be implied or hardcoded
elsewhere.

### VI. Engineering Quality
All code MUST be fully type-hinted (`mypy --strict`), formatted and linted with `ruff`, and tested
with `pytest`. All functionality MUST be exposed through the single CLI entry point
`edgealpr-export` with subcommands. Production and export logic MUST NOT live in notebooks.

### VII. Boundary Discipline
The toolkit MUST depend only on the model-package contract and MUST NOT encode or depend on C++
engine internals. The toolkit MUST NOT emit TensorRT `.engine` files, as serialized engines are
device-specific and outside the toolkit's scope.

### VIII. Simplicity
Implementations MUST prefer standard libraries (`onnx`, `onnxruntime`, `numpy`, and PyTorch export
APIs) over custom frameworks. Any added third-party dependency MUST carry a one-line justification
in the feature plan.

## Technical & Runtime Constraints

- **Runtime & CLI**: Python 3.11+, single entry point `edgealpr-export` with subcommands.
- **Package Contract**: Conforms to model-package contract `0.1.0` (ONNX FP32/INT8 artifacts and
  validated manifest); never emits TensorRT `.engine` files.
- **Determinism Inputs**: Pinned dependencies, fixed RNG seeds, and recorded hashes for both
  calibration and evaluation datasets.

## Verification & Quality Gates

- **Code Gates**: `mypy --strict`, `ruff check`, `ruff format --check`, and `pytest` MUST pass
  with zero errors.
- **Export Gates**: Every export MUST verify dataset disjointness, FP32-vs-INT8 accuracy deltas,
  contract `0.1.0` JSON Schema conformance, and artifact checksums before package emission.
- **Determinism Gate**: Automated tests MUST verify byte-identical manifests across repeated runs
  with identical inputs (excluding timestamps).

## Governance

This constitution supersedes ad-hoc practices for `edgealpr-toolkit`. Every feature plan, pull
request, and review MUST verify compliance with Principles I–VIII. Any deviation from a principle
MUST be recorded in the plan's complexity/justification section before implementation.

Amendments require a documented rationale and MUST bump the constitution version per semantic
versioning: MAJOR for principle removals or incompatible redefinitions, MINOR for added principles
or materially expanded rules, and PATCH for non-semantic clarifications.

**Version**: 1.0.0 | **Ratified**: 2026-11-28 | **Last Amended**: 2026-11-28

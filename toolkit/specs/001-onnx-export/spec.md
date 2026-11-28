# Feature Specification: ONNX Export Capability

**Feature Branch**: `001-onnx-export`

**Created**: 2026-11-28

**Status**: Draft

**Input**: User description: "Build the ONNX export capability of the toolkit. A user runs `edgealpr-export export --role detector|ocr --weights <path> --out <dir>` and gets an FP32 ONNX model for either a license-plate detector or a plate OCR (character recognition) model. Requirements: - Export is deterministic and records its inputs (weights hash, library versions, git hash). - The export step records, in a draft manifest fragment, the input tensor spec (name, shape with dynamic dims as null, dtype, layout, color order, normalization, resize policy) and output tensor spec (names, shapes, box format, whether NMS is applied, score semantics; for OCR, charset and CTC blank index). - After export, the toolkit runs the ONNX model through ONNX Runtime on a few sample images and checks it matches the original framework's output within a tolerance; failure is a non-zero exit code. - Success criteria: both roles export; parity check passes; running twice gives identical model hashes; clear error messages for bad paths or unsupported weights. - Non-goals: quantization, packaging, training, TensorRT engines. Do not decide the model architecture or libraries in this spec."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Export Detector or OCR Model to FP32 ONNX (Priority: P1)

An ML engineer runs `edgealpr-export export --role detector|ocr --weights <path> --out <dir>` to convert trained model weights for either a license-plate detector (`detector`) or a license-plate character recognition model (`ocr`) into a standalone FP32 ONNX model stored in the specified output directory.

**Why this priority**: Exporting both model roles to a standard FP32 ONNX representation is the foundational capability of the toolkit; every downstream workflow (manifest drafting, parity verification, future quantization, and packaging) depends on it.

**Independent Test**: Invoke `edgealpr-export export` once with valid detector weights (`--role detector`) and once with valid OCR weights (`--role ocr`), verifying each run exits with status 0 and writes a valid FP32 ONNX model artifact to its `--out` directory.

**Acceptance Scenarios**:

1. **Given** a valid license-plate detector weights file and a target output directory, **When** the user runs `edgealpr-export export --role detector --weights <path> --out <dir>`, **Then** the command succeeds with exit code 0 and produces a standalone FP32 ONNX detector model inside `<dir>`.
2. **Given** a valid plate OCR weights file and a target output directory, **When** the user runs `edgealpr-export export --role ocr --weights <path> --out <dir>`, **Then** the command succeeds with exit code 0 and produces a standalone FP32 ONNX OCR model inside `<dir>`.
3. **Given** a `--out` path whose directory does not yet exist under a writable parent path, **When** the user runs the export command with valid weights, **Then** the system creates the output directory automatically and writes the export outputs there.

---

### User Story 2 - Verify Numerical Parity After Export (Priority: P1)

Immediately after generating the FP32 ONNX model, the toolkit automatically evaluates both the original model framework and the exported ONNX model through ONNX Runtime on a small set of sample images, confirming that outputs match within an acceptable numerical tolerance before treating the export as successful.

**Why this priority**: Silent numerical divergence during export would invalidate downstream accuracy and edge inference results. Automatic post-export parity verification acts as a mandatory quality gate so broken exports are caught immediately rather than discovered later in deployment.

**Independent Test**: Run `edgealpr-export export` on a valid model and observe that parity verification executes automatically and passes with exit code 0; then trigger or simulate an output discrepancy exceeding tolerance and confirm the command exits with a non-zero code, prints a clear diagnostic summary, and does not commit finalized artifacts to `--out`.

**Acceptance Scenarios**:

1. **Given** a newly exported FP32 ONNX model whose ONNX Runtime outputs match the source framework's outputs across all sample images within tolerance, **When** post-export parity verification runs, **Then** verification succeeds, reports the parity result, commits finalized artifacts to `--out`, and exits with code 0.
2. **Given** an exported FP32 ONNX model whose ONNX Runtime outputs deviate from the source framework's outputs beyond the configured tolerance on one or more sample images, **When** post-export parity verification runs, **Then** verification fails, reports the failing output and observed discrepancy versus tolerance, exits with a non-zero status code, and leaves no finalized export artifacts in `--out`.
3. **Given** either the source framework or ONNX Runtime produces non-finite values (`NaN` or `Inf`) during parity verification, **When** outputs are compared, **Then** parity verification fails immediately with a clear error message and a non-zero exit code.

---

### User Story 3 - Emit Draft Manifest Fragment with Provenance and Tensor Specs (Priority: P2)

Alongside the FP32 ONNX model, the export step emits a draft manifest fragment that explicitly documents export provenance and all input/output tensor preprocessing and postprocessing contracts so downstream consumers never rely on implicit or hardcoded assumptions.

**Why this priority**: Downstream packaging and inference pipelines depend on an explicit, self-describing contract for every model artifact. Recording tensor contracts and provenance at export time prevents configuration drift and supports full auditability.

**Independent Test**: Run `edgealpr-export export` for both `detector` and `ocr` roles and inspect each generated draft manifest fragment to confirm every required provenance, input tensor spec, and role-specific output tensor spec field is populated accurately.

**Acceptance Scenarios**:

1. **Given** a successful `detector` export, **When** the user inspects the draft manifest fragment in `<dir>`, **Then** it records provenance (input weights cryptographic hash, relevant library versions, git commit hash), the full input tensor spec (name, shape with dynamic dimensions as `null`, dtype, layout, color order, normalization, resize policy), and the detector output tensor spec (names, shapes with dynamic dimensions as `null`, box format, whether NMS is applied, and score semantics).
2. **Given** a successful `ocr` export, **When** the user inspects the draft manifest fragment in `<dir>`, **Then** it records provenance, the full input tensor spec, and the OCR output tensor spec (names, shapes with dynamic dimensions as `null`, score semantics, character set / `charset`, and CTC blank index).
3. **Given** an export executed outside a version-controlled repository, **When** provenance is recorded in the draft manifest fragment, **Then** the export still succeeds and records the git hash field explicitly as unavailable rather than crashing or omitting the provenance structure.
4. **Given** weights or export inputs missing mandatory preprocessing or postprocessing specification parameters (such as color order, normalization, box format, NMS status, charset, or CTC blank index), **When** the export runs, **Then** the system fails with a clear error identifying the missing parameter instead of silently emitting an incomplete or guessed manifest fragment.

---

### User Story 4 - Produce Deterministic, Reproducible Exports (Priority: P2)

An ML engineer or automated pipeline runs the exact same export command multiple times with identical inputs in the same environment and receives identical ONNX model hashes and consistent draft manifest fragments every time.

**Why this priority**: Reproducibility is required for trustworthy model auditing, regression debugging, and continuous integration checks. Non-deterministic exports undermine artifact integrity tracking.

**Independent Test**: Run `edgealpr-export export` twice with the same `--role` and `--weights` into two distinct output directories and compare the cryptographic hashes of both exported ONNX model files and the contents of both draft manifest fragments (excluding any timestamp fields).

**Acceptance Scenarios**:

1. **Given** identical `--role`, `--weights`, and environment, **When** the user runs `edgealpr-export export` twice into two separate output directories, **Then** the two exported FP32 ONNX model files have identical cryptographic hashes.
2. **Given** identical `--role`, `--weights`, and environment, **When** the user compares the draft manifest fragments from both runs (excluding any timestamp fields), **Then** the two draft manifest fragments are byte-identical.

---

### User Story 5 - Report Clear Errors for Invalid Inputs and Unsupported Weights (Priority: P3)

When a user supplies a bad file path, an invalid output location, an unsupported role, a corrupted weight file, or weights that do not match the requested role, the toolkit fails fast with a human-readable diagnostic message and a non-zero exit code.

**Why this priority**: Clear error handling reduces troubleshooting time and prevents invalid or misclassified models from propagating into downstream stages.

**Independent Test**: Invoke `edgealpr-export export` across each invalid input case (missing weights file, unsupported/corrupted weights, detector weights with `--role ocr`, invalid `--role`, unwritable `--out`) and verify every invocation exits with a non-zero code and prints a clear, specific explanation.

**Acceptance Scenarios**:

1. **Given** a `--weights` path that does not exist, points to a directory, or cannot be read, **When** the user runs the export command, **Then** the command exits with a non-zero status code and prints an error message naming the problematic path and reason.
2. **Given** a `--weights` file that is empty, corrupted, or in an unsupported format, **When** the user runs the export command, **Then** the command exits with a non-zero status code and prints a clear error message stating that the weights file is invalid or unsupported.
3. **Given** valid weights belonging to one role passed with the other role (e.g., OCR weights passed with `--role detector`), **When** the user runs the export command, **Then** the command exits with a non-zero status code and prints an error message clearly explaining the role mismatch.
4. **Given** a `--out` path that points to an existing regular file or an unwritable location, **When** the user runs the export command, **Then** the command exits with a non-zero status code and prints a clear filesystem error message.

---

### Edge Cases

- What happens when required CLI arguments (`--role`, `--weights`, `--out`) are omitted or `--role` is given an unrecognized value? The CLI fails immediately with usage guidance and a non-zero exit code.
- What happens when `--out` already exists and contains files from a previous export? A successful run atomically replaces or updates the export outputs cleanly; a failed run does not leave partially written or unvalidated artifacts in `--out`.
- What happens when an exported model has dynamic dimensions (such as variable batch size or variable image width for plate OCR)? Dynamic dimensions are serialized explicitly as `null` in the draft manifest fragment's input and output shape arrays rather than negative integers or symbolic strings, and parity verification validates concrete sample inputs conforming to those shapes.
- What happens when a sample image yields zero license-plate detections during detector parity verification? Parity verification compares the raw output tensors cleanly without crashing on empty detections or division by zero.
- What happens when the toolkit is executed inside a git repository with uncommitted local changes? Provenance records the current git commit hash along with an explicit indicator that the working tree is dirty, keeping the provenance record accurate and honest.
- What happens when sample images provided for parity verification are unreadable, empty, or not valid images? The command fails with a clear error message identifying the invalid sample input and exits with a non-zero status code.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The system MUST provide the CLI command `edgealpr-export export --role detector|ocr --weights <path> --out <dir>` accepting a model role (`detector` or `ocr`), a weights file path, and an output directory path.
- **FR-002**: When `--role detector` is specified with valid license-plate detector weights, the system MUST export a standalone FP32 ONNX model artifact representing that detector.
- **FR-003**: When `--role ocr` is specified with valid plate OCR weights, the system MUST export a standalone FP32 ONNX model artifact representing that OCR model.
- **FR-004**: The export process MUST be deterministic: given identical weights, role, and runtime environment, repeated runs MUST produce exported FP32 ONNX model files with identical cryptographic hashes.
- **FR-005**: Every successful export MUST emit a draft manifest fragment alongside the exported ONNX model that records the model role (`detector` or `ocr`), the exported ONNX model's cryptographic hash, and export provenance:
  - cryptographic hash of the input weights file,
  - versions of the relevant export and inference libraries used during export, and
  - git commit hash of the source repository (including a dirty working-tree indicator when uncommitted changes exist, or an explicit unavailable marker when executed outside a git repository).
- **FR-006**: The draft manifest fragment MUST record the complete input tensor specification:
  - tensor name,
  - tensor shape (encoding dynamic dimensions as `null`),
  - data type (`dtype`),
  - memory/axis layout (e.g., channels-first or channels-last),
  - color channel order (e.g., RGB or BGR),
  - normalization parameters, and
  - resize policy.
- **FR-007**: The draft manifest fragment MUST record the complete output tensor specification:
  - output tensor names,
  - output tensor shapes (encoding dynamic dimensions as `null`),
  - score semantics,
  - for `detector` exports: bounding-box format and whether Non-Maximum Suppression (NMS) is applied inside the exported model, and
  - for `ocr` exports: the character set (`charset`) and the CTC blank token index.
- **FR-008**: The system MUST NOT emit an incomplete draft manifest fragment or silently invent missing preprocessing/postprocessing parameters; if required tensor specification metadata cannot be determined, the export MUST fail with a clear diagnostic message and a non-zero exit code.
- **FR-009**: Repeated export runs with identical inputs and environment MUST produce byte-identical draft manifest fragments when timestamp fields (if any) are excluded.
- **FR-010**: After producing the FP32 ONNX model, the system MUST automatically run numerical parity verification by executing both the original model framework and the exported ONNX model via ONNX Runtime on a set of sample images.
- **FR-011**: Parity verification MUST compare outputs from both runtimes across every sample image against a defined numerical tolerance and MUST reject any non-finite output values (`NaN` or `Inf`).
- **FR-012**: If parity verification fails, the system MUST print a clear report detailing the discrepancy versus tolerance, exit with a non-zero status code, and MUST NOT leave finalized export artifacts in `--out`.
- **FR-013**: Before executing export, the system MUST validate all CLI arguments and filesystem paths, returning a clear, human-readable error message and a non-zero exit code for missing arguments, unsupported roles, missing or unreadable `--weights` paths, or invalid/unwritable `--out` paths.
- **FR-014**: The system MUST reject empty, corrupted, unsupported, or role-mismatched weight files with a clear, human-readable error message and a non-zero exit code.
- **FR-015**: The system MUST automatically create `--out` when it does not exist (provided its parent is writable) and MUST finalize outputs in `--out` only after export, manifest generation, and parity verification all succeed.

### Scope Boundaries (Non-Goals)

- **Out of Scope — Quantization**: INT8 or other quantization workflows, calibration dataset handling, and FP32-vs-INT8 accuracy gating are excluded from this feature.
- **Out of Scope — Packaging**: Assembling complete, versioned model packages beyond the draft manifest fragment and FP32 ONNX artifact is excluded from this feature.
- **Out of Scope — Training**: Model training, fine-tuning, hyperparameter tuning, and dataset preparation are excluded from this feature.
- **Out of Scope — TensorRT Engines**: Building or serializing TensorRT `.engine` files or any other device-specific compiled runtime artifacts is excluded from this feature.
- **Deferred Decisions**: Selecting specific neural network architectures, training frameworks, or internal export libraries is explicitly deferred to the technical planning phase and MUST NOT be locked in by this specification.

### Key Entities *(include if feature involves data)*

- **Export Invocation**: Represents a single user request to export a model, capturing the target role (`detector` or `ocr`), input weights path, output directory, and any optional verification overrides (such as custom sample images or numerical tolerance).
- **Exported FP32 ONNX Model**: The standalone floating-point ONNX model artifact produced for either the `detector` or `ocr` role, uniquely identified by its cryptographic hash.
- **Draft Manifest Fragment**: A structured metadata document emitted alongside the exported model that serves as the explicit contract for downstream packaging and inference. It consists of:
  - **Artifact Identity & Provenance Record**: Model role (`detector` or `ocr`), exported ONNX model cryptographic hash, input weights hash, relevant library versions, and repository git hash (with dirty/unavailable state).
  - **Input Tensor Specification**: Tensor name, shape (`null` for dynamic dimensions), data type, layout, color order, normalization parameters, and resize policy.
  - **Output Tensor Specification**: Output tensor names, shapes (`null` for dynamic dimensions), score semantics, plus role-specific attributes (`box format` and `NMS applied` for `detector`; `charset` and `CTC blank index` for `ocr`).
- **Parity Verification Result**: The outcome of comparing source-framework inference against ONNX Runtime inference across sample images, capturing pass/fail status, number of evaluated sample images, maximum observed numerical discrepancy, and configured tolerance threshold.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Users can successfully export both supported roles (`detector` and `ocr`) to standalone FP32 ONNX models via a single command invocation, achieving a 100% export success rate on valid weights for both roles.
- **SC-002**: 100% of valid exported models pass post-export numerical parity verification against the source framework across all evaluated sample images within the configured tolerance, while 100% of models with output discrepancies exceeding tolerance fail with a non-zero exit code and no finalized output artifacts written.
- **SC-003**: Running an identical export command twice in the same environment yields matching cryptographic hashes for the exported FP32 ONNX models and byte-identical draft manifest fragments (excluding timestamp fields) on 100% of repeated runs.
- **SC-004**: 100% of generated draft manifest fragments contain complete provenance records, complete input tensor specifications, and complete role-appropriate output tensor specifications, with all dynamic dimensions represented as `null` and zero omitted mandatory fields.
- **SC-005**: 100% of invalid input scenarios (nonexistent or unreadable weights paths, unsupported or corrupted weights, role-mismatched weights, invalid roles, and invalid or unwritable output paths) terminate with a non-zero exit code and a clear, human-readable error message naming the failure cause.
- **SC-006**: 0 out-of-scope artifacts (quantized models, assembled model packages, training artifacts, or serialized device engines) are created by the export command.

## Assumptions

- **Default Sample Images for Parity Verification**: Because the primary CLI invocation `edgealpr-export export --role detector|ocr --weights <path> --out <dir>` does not require a mandatory sample-image argument, the toolkit provides deterministic built-in sample images (suitable for detector and plate OCR inputs) used automatically for parity verification, while optionally allowing users to override them with custom sample images.
- **Default Numerical Parity Tolerance**: A standard FP32 numerical parity tolerance (for example, absolute and relative floating-point tolerances appropriate for FP32 graph equivalence) is applied by default and may be overridden via optional configuration or CLI flags; the active tolerance is always surfaced when a parity check fails.
- **Atomic / Validated Output Emission**: Export outputs are staged during export and parity verification and moved/committed into `--out` only after all checks pass, ensuring a failed run never leaves misleading finalized artifacts in `--out`.
- **Single Model per Invocation**: Each invocation of `edgealpr-export export` exports one model for one role (`detector` or `ocr`) into `--out`; exporting both roles requires two separate invocations (typically to distinct output directories or distinct role-named artifacts).
- **Model Metadata Availability**: Supported weight artifacts either embed their required preprocessing/postprocessing metadata (such as input layout, color order, normalization, resize policy, box format, NMS flag, charset, and CTC blank index) or pair with an explicit role/model metadata input resolved during technical planning, so the exporter can populate the draft manifest fragment without guesswork.
- **Downstream Contract Alignment**: The draft manifest fragment's field semantics are designed to integrate cleanly into the toolkit's downstream model-package manifest contract in later features without requiring manual re-specification of tensor contracts.

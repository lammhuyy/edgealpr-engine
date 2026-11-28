# Feature Specification: Model Packaging, Validation & Golden Test Fixture

**Feature Branch**: `003-packaging-validation`

**Created**: 2026-11-28

**Status**: Draft

**Input**: User description: "Add packaging and validation. `edgealpr-export package` assembles a "model package" directory containing manifest.json, the ONNX files (FP32 and/or INT8 for the detector and OCR), and charset.txt. Requirements: - manifest.json conforms to the model-package contract (version 0.1.0): contract version, package name/version, creation time, source git hash; per model: role, file, sha256, precision, calibration dataset hash, input spec, output spec, postprocess parameters; and the validated accuracy metrics from the quantization report. - The toolkit validates the manifest against the JSON Schema and verifies all checksums BEFORE writing the final package; an invalid package is never emitted. - The toolkit can also validate an existing package: `edgealpr-export validate <dir>`. - The toolkit generates a GOLDEN TEST fixture: a tiny package plus reference input/output tensors (.npy) and tolerances, so the C++ engine's backend conformance tests can load it without needing real weights or datasets (a minimal toy model is acceptable for the fixture). - Success criteria: a valid package passes `validate`; deliberately corrupting a file hash or removing a required field makes `validate` fail with a specific message. - Non-goals: signing, remote distribution, TensorRT engine files."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Assemble Validated Model Package (Priority: P1)

An ML engineer runs `edgealpr-export package` supplying exported detector and OCR model artifacts (FP32 and/or INT8 ONNX models paired with their upstream manifest fragments), the OCR character set file (`charset.txt`), validated accuracy reports from quantization/evaluation, package identity metadata (`package_name`, `package_version`, and source git hash), and a target output directory. The toolkit assembles a complete model package directory containing `manifest.json` (conforming to model-package contract `0.1.0`), the referenced ONNX model files, and `charset.txt`, and performs full schema, semantic, checksum, and model-contract validation before committing anything to the final output directory so an invalid package is never emitted.

**Why this priority**: Assembling a contract-compliant, integrity-verified model package is the primary release deliverable of the toolkit and the handoff boundary between model export/quantization and the inference engine.

**Independent Test**: Run `edgealpr-export package` with valid detector and OCR artifacts (FP32+INT8, FP32-only, and INT8-only combinations) and verify each run exits with code 0, emits a complete directory passing `edgealpr-export validate <dir>`, and never writes to the target output directory if any validation check fails.

**Acceptance Scenarios**:

1. **Given** valid FP32 and INT8 detector and OCR ONNX models, their upstream manifest fragments, `charset.txt`, passing accuracy reports, and valid package metadata, **When** the user runs `edgealpr-export package`, **Then** the command validates the assembled package in staging, writes `manifest.json` (contract `0.1.0`), all four ONNX files, and `charset.txt` to the output directory, and exits with code 0.
2. **Given** valid FP32-only or INT8-only artifacts covering both `detector` and `ocr` roles (or mixed precisions across roles) alongside validated accuracy reports, **When** the user runs `edgealpr-export package`, **Then** the command assembles a package containing the supplied precision variants, records matching model entries and metrics in `manifest.json`, validates the package completely, and exits with code 0.
3. **Given** a target output directory that does not yet exist under a writable parent path, **When** the user runs `edgealpr-export package` with valid inputs, **Then** the toolkit creates the output directory only after all validation checks pass and writes the complete package there.
4. **Given** any packaging input that causes schema validation, semantic validation, checksum verification, or model-contract verification to fail during staging, **When** `edgealpr-export package` runs, **Then** the command exits with a non-zero status code, prints a specific diagnostic identifying the failure, and leaves the final output directory uncreated or untouched with no partial or invalid package emitted.

---

### User Story 2 - Validate an Existing Model Package (Priority: P1)

An engineer or automated release pipeline runs `edgealpr-export validate <dir>` on an existing model package directory to verify that `manifest.json` conforms to model-package contract `0.1.0` (schema and semantic rules), every referenced ONNX file exists and matches its recorded SHA-256 checksum, `charset.txt` is valid and aligned with OCR postprocessing metadata, each ONNX model graph matches the tensor names, shapes, and data types declared in `manifest.json`, no forbidden TensorRT engine files are present, and—if a golden test suite is present—its reference tensors and tolerances validate cleanly.

**Why this priority**: Independent package validation prevents corrupted, tampered, or contract-noncompliant packages from reaching deployment and provides rapid diagnostics during CI and manual inspection.

**Independent Test**: Run `edgealpr-export validate <dir>` on a valid package and observe exit code 0; then deliberately corrupt an ONNX file's bytes, remove a required field from `manifest.json`, omit a referenced file, or drop a `.engine` file into `<dir>` and confirm each defective package fails with a non-zero exit code and a specific message naming the defect.

**Acceptance Scenarios**:

1. **Given** a valid model package directory whose `manifest.json`, ONNX files, checksums, tensor signatures, and `charset.txt` all conform to contract `0.1.0`, **When** the user runs `edgealpr-export validate <dir>`, **Then** the command exits with code 0 and prints a clear validation pass summary.
2. **Given** an existing package where an ONNX file has been modified or corrupted so its SHA-256 digest no longer matches `manifest.json`, **When** the user runs `edgealpr-export validate <dir>`, **Then** the command exits with a non-zero status code and prints a specific error identifying the offending model file path, expected SHA-256, and actual SHA-256.
3. **Given** an existing package whose `manifest.json` is missing a required field (such as `source_git_hash`, `calibration_dataset_hash` on an `int8` entry, or `metrics.ocr.fp32`), **When** the user runs `edgealpr-export validate <dir>`, **Then** the command exits with a non-zero status code and prints a specific schema or semantic error naming the missing field path.
4. **Given** an existing package with a missing referenced file, an ONNX tensor name/shape/dtype mismatch against `manifest.json`, an out-of-range OCR blank token index, or a forbidden `.engine`/`.plan` file inside `<dir>`, **When** the user runs `edgealpr-export validate <dir>`, **Then** the command exits with a non-zero status code and prints a specific diagnostic identifying the failing check and affected path or tensor.

---

### User Story 3 - Generate Self-Contained Golden Test Fixture for Engine Conformance (Priority: P1)

An engineer runs a golden-fixture generation subcommand under `edgealpr-export` to emit a tiny, self-contained golden test package containing `manifest.json`, minimal toy detector and OCR ONNX models (covering FP32 and INT8 precisions), `charset.txt`, `golden/suite.json` (with per-precision tolerances and test cases), and `.npy` reference input and output tensors—without requiring any real trained weights or external datasets. The generated fixture is validated before emission, passes `edgealpr-export validate`, and gives the C++ inference engine's backend conformance tests deterministic reference inputs, outputs, and tolerances to verify execution parity.

**Why this priority**: Backend conformance testing in the inference engine requires a lightweight, deterministic, contract-compliant golden package that can live in CI and execute quickly without large production weights or datasets.

**Independent Test**: Run the golden-fixture generation subcommand into a target directory without supplying any weights or datasets, verify it exits with code 0, confirm `edgealpr-export validate <dir>` passes (including verifying golden `.npy` reference tensors against toy model execution), and inspect `golden/suite.json` and `.npy` headers to confirm conformance with the golden test package contract.

**Acceptance Scenarios**:

1. **Given** only a target output directory (no external weights or datasets), **When** the user invokes the toolkit's golden-fixture subcommand, **Then** the command emits a tiny, self-contained package containing `manifest.json`, toy `detector` and `ocr` ONNX models (FP32 and INT8), `charset.txt`, `golden/suite.json` with `fp32` and `int8` numerical tolerances, and matching `.npy` reference input/output tensors, and exits with code 0.
2. **Given** a freshly generated golden test package, **When** the user runs `edgealpr-export validate <dir>`, **Then** validation succeeds (exit code 0), confirming contract `0.1.0` compliance, valid `.npy` tensor formats/shapes/dtypes, absence of non-finite values, and live toy-model output agreement with every reference output within `golden/suite.json` tolerances.
3. **Given** a golden test package whose `.npy` reference output tensor is deliberately perturbed beyond its declared tolerance, **When** the user runs `edgealpr-export validate <dir>`, **Then** validation fails with a non-zero exit code and reports the failing golden test case and observed discrepancy versus tolerance.

---

### User Story 4 - Produce Deterministic, Reproducible Model Packages (Priority: P2)

Running `edgealpr-export package` or the golden-fixture generator twice with identical inputs in the same environment produces identical cryptographic hashes for all ONNX, charset, and reference tensor files, byte-identical `golden/suite.json`, and byte-identical `manifest.json` when the UTC creation timestamp (`created_utc`) is excluded.

**Why this priority**: Deterministic packaging ensures reliable release auditing, reproducible CI builds, and trustworthy change detection across releases.

**Independent Test**: Run `edgealpr-export package` twice with identical inputs into two separate output directories (and likewise run the golden-fixture generator twice) and compare the SHA-256 hashes of all emitted artifacts plus the parsed/serialized manifests excluding `created_utc`.

**Acceptance Scenarios**:

1. **Given** identical upstream artifacts, reports, and package metadata, **When** `edgealpr-export package` is executed twice into two separate directories, **Then** every ONNX and charset file has identical SHA-256 hashes across both packages and `manifest.json` is byte-identical when `created_utc` is excluded.
2. **Given** identical parameters, **When** the golden-fixture generator is executed twice into two separate directories, **Then** all toy ONNX models, `charset.txt`, `.npy` reference tensors, and `golden/suite.json` are byte-identical across both runs, and `manifest.json` is byte-identical excluding `created_utc`.

---

### User Story 5 - Enforce Accuracy Gate, Provenance, and Boundary Hygiene (Priority: P2)

Packaging acts as a strict release gate: it refuses to include any INT8 model whose quantization accuracy report did not pass the accuracy gate (`releasable: false`), refuses mismatched hashes between supplied ONNX files and their fragments or accuracy reports, rejects invalid package names, invalid semantic versions, or unavailable/malformed `source_git_hash`, blocks path traversal or symlink escapes, and never permits non-goal artifacts such as TensorRT `.engine` files inside a package.

**Why this priority**: Enforcing provenance, accuracy gating, and boundary rules at packaging time prevents unverified or device-coupled artifacts from bypassing earlier quality checks.

**Independent Test**: Invoke `edgealpr-export package` with a non-releasable INT8 report, mismatched ONNX hash vs report, invalid package version, missing git hash outside a repository, or path traversal in `charset_file`, and confirm every invocation fails before emission with a clear error message and non-zero exit code.

**Acceptance Scenarios**:

1. **Given** an INT8 ONNX model paired with an accuracy report showing `releasable: false` or `gate.passed: false`, **When** the user runs `edgealpr-export package`, **Then** the command refuses to package the model, prints a clear accuracy-gate rejection message, emits nothing to the output directory, and exits non-zero.
2. **Given** an ONNX model file whose SHA-256 does not match the hash recorded in its upstream manifest fragment or accuracy report, **When** the user runs `edgealpr-export package`, **Then** the command fails immediately with a specific hash mismatch error and emits nothing.
3. **Given** an invalid `package_name`, invalid semantic `package_version`, or execution outside a git repository without an explicit valid `source_git_hash`, **When** the user runs `edgealpr-export package`, **Then** the command fails fast with a specific validation error and exits non-zero.
4. **Given** a path traversal or symlink escaping the package root, or any TensorRT `.engine` or `.plan` file, **When** packaging or validation inspects the directory, **Then** it fails immediately with a clear security/boundary error and non-zero exit code.

---

### Edge Cases

- What happens when `manifest.json` contains an unknown extra property or omits a required top-level or nested field? Schema validation (`additionalProperties: false`) rejects it and reports the exact field path and violation.
- What happens when `manifest.json` declares an unsupported `contract_version` major version (such as `1.0.0` instead of `0.x.y`)? Validation fails immediately with a clear unsupported-contract-version message.
- What happens when `models[]` contains only `detector` or only `ocr`, or contains two `detector` entries both with `precision: "fp32"`? Semantic validation rejects missing required roles and duplicate `(role, precision)` pairs with specific diagnostics.
- What happens when an `int8` model entry omits `calibration_dataset_hash`, or when `metrics.<role>.int8` is missing despite an `int8` model for `<role>` being present in `models[]`? Validation fails with a specific message identifying the missing INT8 provenance or metrics field.
- What happens when an ONNX model's internal graph input/output tensor names, static dimensions, or element data types differ from `manifest.json` (while dynamic dimensions are declared as `null` in `manifest.json`)? Declared `null` dimensions accept any corresponding dynamic or static dimension in the ONNX graph, while any mismatch in tensor name, rank, static dimension, or dtype fails validation with the expected vs actual tensor signature.
- What happens when `charset.txt` is empty, unreadable, invalid UTF-8, or has fewer lines than `blank_token_index + 1` (or mismatches a static OCR output class dimension)? Both `package` and `validate` detect the mismatch and fail with a clear diagnostic.
- What happens when a package contains a relative file path using `..` or a symlink resolving outside `<dir>`? Validation rejects the path escape before reading outside the package boundary.
- What happens when `edgealpr-export package` targets a pre-existing directory from an earlier successful run and the new packaging run fails validation? Because assembly and validation happen in an isolated staging area before commit, the existing directory is left untouched and no partial or invalid files are written.
- What happens when `edgealpr-export package` is run with FP32-only models for both roles (`detector` and `ocr`) where contract `0.1.0` still requires `metrics.eval_dataset_hash`, `metrics.detector.fp32`, and `metrics.ocr.fp32`? The user provides validated evaluation/accuracy reports for both roles; if their `eval_dataset_hash` values match, that hash is recorded directly, and if they differ, a deterministic combined cryptographic hash of both role evaluation dataset hashes is recorded.
- What happens when `edgealpr-export validate <dir>` is invoked on a nonexistent path, a regular file instead of a directory, a directory missing `manifest.json`, or a `manifest.json` containing malformed JSON? It fails immediately with a human-readable error and a non-zero exit code.
- What happens when a `golden/` directory exists in a package with malformed `suite.json`, missing `.npy` files, wrong `.npy` endianness/contiguity/shape/dtype, or `NaN`/`Inf` values? Validation detects the defect and exits non-zero with a clear diagnostic naming the golden case and file.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The toolkit MUST provide an `edgealpr-export package` subcommand that assembles a model package directory containing `manifest.json`, the referenced detector and OCR ONNX files (FP32 and/or INT8), and `charset.txt`.
- **FR-002**: The generated `manifest.json` MUST conform strictly to model-package contract `0.1.0` JSON Schema, including `contract_version` (`"0.1.0"`), `package_name`, `package_version` (semver), `created_utc` (ISO-8601 UTC timestamp), `source_git_hash`, `models`, and `metrics`.
- **FR-003**: Each entry in `models` MUST record `role` (`detector` or `ocr`), relative `file` path, computed `sha256` checksum, `precision` (`fp32` or `int8`), `calibration_dataset_hash` (required when `precision` is `int8`), complete `input` specification, role-specific `output` specification (representing dynamic dimensions as `null`), and role-specific `postprocess` parameters, sourced exclusively from upstream manifest fragments without inventing or hardcoding model parameters.
- **FR-004**: Every packaged `models` array MUST include at least one `detector` model and at least one `ocr` model, MUST support FP32-only, INT8-only, or combined FP32+INT8 per role, and MUST forbid duplicate `(role, precision)` entries.
- **FR-005**: The `metrics` section of `manifest.json` MUST record `eval_dataset_hash`, `detector.fp32` (`map_50`), `ocr.fp32` (`plate_exact_match`, `char_accuracy`), and—for each role with an included `int8` model—the corresponding `detector.int8` and/or `ocr.int8` metrics extracted from validated quantization accuracy reports.
- **FR-006**: During packaging, the toolkit MUST validate all supplied upstream manifest fragments and accuracy reports, verify that every supplied ONNX file hash matches its fragment and report, and reject any INT8 model whose accuracy report is not marked passed/releasable (`releasable: true`).
- **FR-007**: During packaging, the toolkit MUST validate the OCR character set file (`charset.txt` as readable, non-empty UTF-8 with one token per line, consistent with `blank_token_index` and any static OCR output class dimension) and include it at the relative path specified by the OCR model's `postprocess.charset_file`.
- **FR-008**: **Validate Before Emit**: `edgealpr-export package` MUST assemble the package in an isolated staging area and complete full schema validation, semantic validation, SHA-256 checksum verification, charset validation, ONNX graph contract verification, and forbidden-file checks BEFORE writing any files to the final destination directory; if any check fails, no invalid or partial package may be emitted.
- **FR-009**: Packaging MUST be deterministic: given identical inputs and environment, repeated `edgealpr-export package` runs MUST produce identical SHA-256 hashes for all model and charset files and byte-identical `manifest.json` when `created_utc` is excluded.
- **FR-010**: The toolkit MUST provide an `edgealpr-export validate <dir>` subcommand that validates an existing model package directory.
- **FR-011**: `edgealpr-export validate <dir>` MUST verify JSON syntax, strict conformance to model-package contract `0.1.0` JSON Schema (rejecting missing required fields, type/pattern violations, and unknown fields), and supported contract major version (`0`).
- **FR-012**: `edgealpr-export validate <dir>` MUST enforce all contract semantic rules: presence of both `detector` and `ocr` roles, uniqueness of `(role, precision)` pairs, equal lengths of normalization `mean` and `std` arrays, presence of `calibration_dataset_hash` and `metrics.<role>.int8` for every `int8` model, and containment of all referenced relative paths within `<dir>` without `..` traversal or symlink escape.
- **FR-013**: `edgealpr-export validate <dir>` MUST recompute the SHA-256 checksum of every ONNX file referenced in `manifest.json` and fail if any referenced file is missing or its checksum differs from `manifest.json`, and MUST verify that every referenced `charset_file` exists, is non-empty valid UTF-8, and accommodates `blank_token_index`.
- **FR-014**: `edgealpr-export validate <dir>` MUST inspect each referenced ONNX model's input and output tensors and verify that tensor names, ranks, static dimensions (allowing declared dynamic `null` dimensions), and data types match `manifest.json`.
- **FR-015**: `edgealpr-export validate <dir>` MUST scan `<dir>` recursively and reject any package containing TensorRT engine artifacts (`.engine` or `.plan` files).
- **FR-016**: `edgealpr-export validate <dir>` MUST exit with status code `0` and a clear pass summary for valid packages, and exit with a non-zero status code and specific, actionable diagnostics naming every failed check (such as the missing field path, mismatched file with expected vs actual hash, tensor contract mismatch, or forbidden file path) for invalid packages.
- **FR-017**: The toolkit MUST provide a golden test fixture subcommand under `edgealpr-export` that generates a tiny, self-contained golden test package without requiring external trained weights or datasets, using minimal toy `detector` and `ocr` ONNX models (covering both FP32 and INT8 precisions), a contract-valid `manifest.json`, and `charset.txt`.
- **FR-018**: The golden test fixture MUST include a `golden/` directory containing `suite.json` (recording `contract_version: "0.1.0"`, per-precision `fp32` and `int8` tolerances `atol` and `rtol`, and test case definitions mapping each case to its `role`, `precision`, input `.npy` file, and output `.npy` files) along with standard NumPy `.npy` (format v1.0+, C-contiguous, little-endian) reference input and output tensors.
- **FR-019**: Golden reference `.npy` tensors MUST match the exact `dtype` and concrete `shape` declared in `manifest.json` (using concrete positive integers for any `null` dynamic dimensions), MUST contain zero unexpected `NaN` or `Inf` values, and MUST match live execution outputs of the packaged toy ONNX models within `suite.json` tolerances before the golden fixture is emitted.
- **FR-020**: Golden fixture generation MUST follow the same validate-before-emit atomicity and determinism guarantees as `package` (identical artifacts and byte-identical `manifest.json` excluding `created_utc` across repeated runs) and MUST pass `edgealpr-export validate <dir>`.
- **FR-021**: When `edgealpr-export validate <dir>` runs on a package containing `golden/suite.json`, it MUST additionally validate `suite.json`, verify every referenced `.npy` tensor's existence, format, shape, dtype, and finiteness, and verify that running the packaged models on each golden input produces outputs matching the reference `.npy` outputs within the declared precision tolerance.
- **FR-022**: Before running `package`, `validate`, or golden fixture generation, the toolkit MUST validate CLI options, `package_name` and `package_version` formats, `source_git_hash` validity, and path readability/writability, failing fast with clear diagnostics and non-zero exit codes.

### Scope Boundaries (Non-Goals)

- **Out of Scope — Cryptographic Signing**: Package signing, detached signature generation/verification, certificates, and key management are excluded from this feature.
- **Out of Scope — Remote Distribution**: Uploading, downloading, publishing to model registries, and remote artifact hosting are excluded from this feature.
- **Out of Scope — TensorRT Engine Files**: Generating, bundling, or permitting serialized TensorRT `.engine` or `.plan` files in model packages is explicitly excluded and prohibited.
- **Out of Scope — Training & Quantization Execution**: Packaging consumes already exported and quantized models/reports; golden fixture generation uses minimal deterministic toy models rather than training or dataset-driven calibration.
- **Out of Scope — C++ Engine Internals**: The toolkit depends solely on the model-package and golden-suite contracts and does not couple to C++ inference engine source code or build systems.

### Key Entities *(include if feature involves data)*

- **Model Package**: An immutable, self-contained directory holding `manifest.json`, detector and OCR ONNX model files (`detector.onnx`, optional `detector.int8.onnx`, `ocr.onnx`, optional `ocr.int8.onnx`), `charset.txt`, and optionally a `golden/` conformance suite.
- **Package Manifest (`manifest.json`)**: The single-source-of-truth contract document conforming to model-package contract `0.1.0`, capturing contract version, package name/version, UTC creation timestamp, source git hash, packaged model entries, and validated accuracy metrics.
- **Packaged Model Entry**: A per-model record in `manifest.json` specifying `role`, relative `file` path, `sha256`, `precision`, optional/INT8-required `calibration_dataset_hash`, `input` specification, role-specific `output` specification, and role-specific `postprocess` parameters.
- **Validated Accuracy Metrics Record**: The `metrics` object in `manifest.json` recording `eval_dataset_hash` and validated `fp32` (and `int8` when packaged) accuracy figures (`map_50` for detector; `plate_exact_match` and `char_accuracy` for OCR).
- **Package Validation Result**: The structured outcome of validating a package directory against schema, semantic, file-checksum, charset, ONNX tensor-contract, forbidden-file, and optional golden-conformance rules, surfacing either a pass summary or specific per-defect error messages.
- **Golden Test Fixture & Conformance Suite**: A minimal, deterministic model package extended with `golden/suite.json` (tolerances and case definitions) and `.npy` reference input/output tensors used for cross-language backend numerical conformance testing.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of valid packaging runs across supported precision configurations (FP32-only, INT8-only, and combined FP32+INT8 for both detector and OCR) produce complete model packages that pass `validate` on the first run.
- **SC-002**: 100% of invalid packaging attempts (schema errors, missing files, hash mismatches, unapproved INT8 accuracy reports, or ONNX tensor contract mismatches) exit with a non-zero status code and emit 0 invalid or partial packages to the target output directory.
- **SC-003**: 100% of deliberately defective packages—including a modified file hash, a removed required manifest field, an invalid field value, a missing referenced file, a tensor signature mismatch, or a forbidden TensorRT engine file—fail `validate` with a non-zero exit code and a specific message naming the exact defect.
- **SC-004**: 100% of generated golden test fixtures require zero external weights or datasets, stay compact (total package size under 1 MB), pass `validate` including live model output checks within declared tolerances, and expose valid reference tensors for backend conformance tests.
- **SC-005**: Running identical packaging or golden-fixture generation commands twice in the same environment produces identical cryptographic hashes for all artifacts and byte-identical manifests (excluding the UTC creation timestamp) on 100% of repeated runs.
- **SC-006**: 0 out-of-scope artifacts (cryptographic signatures, remote distribution metadata, or TensorRT `.engine`/`.plan` files) are produced or accepted inside any emitted package.

## Assumptions

- **Upstream Inputs**: `edgealpr-export package` consumes the artifacts produced by feature 001 (`manifest.fragment.json`, FP32 `.onnx`, `charset.txt`) and feature 002 (`manifest.int8.fragment.json`, `accuracy-report.json`, INT8 `.onnx`), alongside validated FP32 evaluation/accuracy reports when packaging FP32-only models.
- **Evaluation Dataset Hash Across Roles**: Because contract `0.1.0` requires a single top-level `metrics.eval_dataset_hash` alongside both `metrics.detector.fp32` and `metrics.ocr.fp32`, when detector and OCR reports share the same `eval_dataset_hash` that hash is recorded verbatim; when they were evaluated on distinct role-specific evaluation sets, a deterministic combined cryptographic hash derived from both dataset hashes is recorded.
- **Source Git Hash Resolution**: Because contract `0.1.0` requires `source_git_hash` to be a 7–40 character lowercase hexadecimal commit hash, `edgealpr-export package` automatically reads `HEAD` from the current git repository when available and accepts an explicit CLI override for environments without `.git` metadata, failing clearly if neither yields a valid hash.
- **Golden Fixture Scope & Tolerances**: The golden test fixture subcommand (such as `edgealpr-export golden --out <dir>`) generates both FP32 and INT8 toy models for `detector` and `ocr` by default and sets `golden/suite.json` tolerances to `fp32: { atol: 1e-4, rtol: 1e-3 }` and `int8: { atol: 1e-2, rtol: 5e-2 }` matching the model-package contract.
- **Deferred Design Choices**: Concrete CLI flag names beyond `edgealpr-export package` and `edgealpr-export validate <dir>`, toy model layer structure for the golden fixture, and internal staging mechanics are deferred to `/speckit-plan`.

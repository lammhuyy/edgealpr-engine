# Feature Specification: INT8 Quantization & Accuracy Gating

**Feature Branch**: `002-int8-quantization`

**Created**: 2026-11-28

**Status**: Draft

**Input**: User description: "Add INT8 quantization to the toolkit. Given an FP32 ONNX model (from feature 001), a calibration image directory, and a separate held-out evaluation directory with labels, produce an INT8 ONNX model and an accuracy report. Requirements: - Calibration and evaluation sets must be disjoint; the toolkit detects overlap (by file hash) and refuses to proceed. - The calibration dataset hash and evaluation dataset hash are recorded. - The report compares FP32 vs INT8: detector mAP@0.5, OCR plate exact-match accuracy and character accuracy, plus model file size and measured CPU latency on the host. - An accuracy gate with configurable maximum allowed drop (defaults: detector mAP@0.5 drop <= 2 points, OCR exact-match drop <= 3 points). If exceeded, exit non-zero and do not mark the INT8 model as releasable. - Quantization is deterministic given the same inputs. - The quantization must be suitable for ARM CPU inference with ONNX Runtime (the Raspberry Pi 5 target). - Non-goals: quantization-aware training, TensorRT calibration caches."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Quantize FP32 Detector or OCR Model to ARM-Suitable INT8 ONNX (Priority: P1)

An ML engineer runs the toolkit's quantization subcommand (`edgealpr-export quantize`) providing an FP32 ONNX model and its accompanying draft manifest fragment from feature 001 (for either a license-plate `detector` or a plate `ocr` model), a calibration image directory, a separate held-out labeled evaluation directory, and an output directory, producing an INT8 ONNX model suitable for ARM CPU inference with ONNX Runtime (Raspberry Pi 5 target), an accuracy comparison report, and INT8 manifest metadata.

**Why this priority**: Quantizing both FP32 model roles into compact, ARM-CPU-ready INT8 models is the core deliverable of this feature and enables real-time edge deployment on Raspberry Pi 5.

**Independent Test**: Invoke `edgealpr-export quantize` once with a valid FP32 detector model and its draft manifest fragment, and once with a valid FP32 OCR model and its draft manifest fragment (and character set), each paired with disjoint calibration and labeled evaluation directories; verify both runs exit with code 0 and emit a valid INT8 ONNX model executable on CPU with ONNX Runtime, an accuracy comparison report, and releasable INT8 manifest metadata.

**Acceptance Scenarios**:

1. **Given** a valid FP32 detector ONNX model with its feature 001 draft manifest fragment, a calibration image directory, and a disjoint labeled evaluation directory, **When** the user runs `edgealpr-export quantize`, **Then** the command succeeds with exit code 0 and writes an ARM-CPU-suitable INT8 detector ONNX model, an FP32-vs-INT8 accuracy comparison report, and releasable INT8 manifest metadata to `--out`.
2. **Given** a valid FP32 OCR ONNX model with its feature 001 draft manifest fragment and character set, a calibration image directory, and a disjoint labeled evaluation directory, **When** the user runs `edgealpr-export quantize`, **Then** the command succeeds with exit code 0 and writes an ARM-CPU-suitable INT8 OCR ONNX model, an FP32-vs-INT8 accuracy comparison report, and releasable INT8 manifest metadata to `--out`.
3. **Given** any quantized INT8 ONNX model produced by the toolkit, **When** it is loaded and executed on CPU with ONNX Runtime, **Then** it runs cleanly using standard quantization operators without vendor-specific or GPU-only operators.
4. **Given** an `--out` directory path that does not yet exist under a writable parent directory, **When** the user runs the quantization command with valid inputs, **Then** the toolkit creates the output directory automatically and writes the outputs there.

---

### User Story 2 - Enforce Calibration and Evaluation Dataset Disjointness and Record Dataset Hashes (Priority: P1)

Before any quantization or evaluation begins, the toolkit hashes every image file in both the calibration directory and the held-out evaluation directory by file content, refuses to proceed if any image appears in both sets (even under different filenames or subdirectory paths), and when the sets are disjoint, deterministically computes and records both the calibration dataset hash and the evaluation dataset hash.

**Why this priority**: Data leakage between calibration and held-out evaluation sets invalidates accuracy gate decisions and deployment safety. Recording cryptographic dataset hashes also guarantees full auditability and provenance.

**Independent Test**: Run `edgealpr-export quantize` with two disjoint datasets and confirm both dataset hashes are recorded consistently; then copy and rename one calibration image into the evaluation directory and confirm the command aborts before quantization/evaluation with a non-zero exit code and writes no INT8 model or releasable output.

**Acceptance Scenarios**:

1. **Given** a calibration directory and an evaluation directory that share one or more identical image files (whether sharing the same filename or renamed/relocated into different subdirectories), **When** the user runs `edgealpr-export quantize`, **Then** the command refuses to proceed before quantization or evaluation begins, prints an error identifying the overlapping file paths and content hashes, exits with a non-zero status code, and emits no INT8 model or releasable output.
2. **Given** strictly disjoint calibration and held-out evaluation directories, **When** `edgealpr-export quantize` completes, **Then** both the calibration dataset hash and the evaluation dataset hash are deterministically computed and recorded in both the accuracy report and the INT8 manifest metadata.
3. **Given** identical calibration and evaluation datasets whose parent directory paths change or whose filesystem traversal order differs, **When** dataset hashes are computed, **Then** the resulting calibration and evaluation dataset hashes remain identical.

---

### User Story 3 - Generate FP32-vs-INT8 Accuracy Report and Enforce Accuracy Gates (Priority: P1)

The toolkit evaluates both the input FP32 ONNX model and the newly quantized INT8 ONNX model on the held-out evaluation set using the exact preprocessing and postprocessing parameters declared in the feature 001 draft manifest fragment, emits a structured comparison report (accuracy metrics, model file sizes, and measured host CPU latencies), and enforces configurable maximum allowed accuracy-drop gates (defaults: detector `mAP@0.5` drop <= 2 percentage points; OCR plate exact-match drop <= 3 percentage points).

**Why this priority**: Accuracy gating prevents degraded INT8 models from reaching production edge devices while giving engineers quantitative visibility into the accuracy, size, and latency trade-offs of quantization.

**Independent Test**: Run `edgealpr-export quantize` on models that stay within the accuracy-drop threshold and confirm exit code 0 with a passing, releasable report; then run on a case that exceeds either the default or a custom maximum-drop threshold and confirm a non-zero exit code, a failure report showing baseline, INT8, drop, and threshold, and no releasable designation on the INT8 model.

**Acceptance Scenarios**:

1. **Given** a detector model whose quantized INT8 `mAP@0.5` drops by no more than the configured maximum allowed drop (default 2 percentage points) relative to FP32, **When** evaluation and gating complete, **Then** the accuracy report records FP32 and INT8 `mAP@0.5`, observed drop, configured threshold, FP32 vs INT8 model file sizes, measured host CPU latencies, gate status `PASS`, and releasable status marked true, and the command exits with code 0.
2. **Given** an OCR model whose quantized INT8 plate exact-match accuracy drops by no more than the configured maximum allowed drop (default 3 percentage points) relative to FP32, **When** evaluation and gating complete, **Then** the accuracy report records FP32 and INT8 plate exact-match accuracy and character accuracy, observed drops, configured threshold, FP32 vs INT8 model file sizes, measured host CPU latencies, gate status `PASS`, and releasable status marked true, and the command exits with code 0.
3. **Given** a detector or OCR model whose accuracy drop exceeds the default or user-configured maximum allowed drop, **When** evaluation and gating complete, **Then** the toolkit writes the accuracy report detailing baseline, INT8, observed drop, configured threshold, gate status `FAIL`, and releasable status marked false, prints a clear failure summary, does NOT mark the INT8 model as releasable (and emits no releasable manifest metadata), and exits with a non-zero status code.
4. **Given** a user-specified maximum allowed accuracy drop override, **When** the gate is evaluated, **Then** the custom threshold governs the pass/fail decision and is recorded in the accuracy report.

---

### User Story 4 - Produce Deterministic, Reproducible INT8 Quantization (Priority: P2)

Running quantization twice with identical FP32 model, draft manifest fragment, calibration set, evaluation set, and environment produces INT8 ONNX model files with identical cryptographic hashes, identical dataset hashes, identical accuracy metrics and gate decisions, and byte-identical INT8 manifest metadata (excluding timestamp fields).

**Why this priority**: Reproducible quantization is essential for auditability, regression testing, and CI verification across builds.

**Independent Test**: Run `edgealpr-export quantize` twice with identical inputs into two separate output directories and compare the cryptographic hashes of both INT8 ONNX models, both sets of dataset hashes and accuracy metrics, and the contents of both INT8 manifest fragments (excluding timestamp fields).

**Acceptance Scenarios**:

1. **Given** identical FP32 ONNX model, draft manifest fragment, calibration dataset, evaluation dataset, and runtime environment, **When** `edgealpr-export quantize` is executed twice into two separate output directories, **Then** both runs produce INT8 ONNX model files with identical cryptographic hashes.
2. **Given** identical inputs across two runs, **When** the resulting INT8 manifest metadata and deterministic report metrics are compared (excluding timestamp fields and per-run host CPU latency measurements), **Then** the dataset hashes, accuracy metrics, model file sizes, gate outcomes, and INT8 manifest metadata are byte-identical.

---

### User Story 5 - Report Clear Errors for Invalid Inputs and Malformed Datasets (Priority: P3)

When a user provides missing or unreadable paths, missing feature 001 manifest metadata, corrupted ONNX files, empty calibration or evaluation sets, missing or malformed evaluation labels, unreadable images, invalid gate thresholds, or unwritable output locations, the toolkit fails fast with a human-readable diagnostic message and a non-zero exit code.

**Why this priority**: Early, specific diagnostics reduce debugging time and prevent corrupt inputs or misconfigured thresholds from producing misleading results.

**Independent Test**: Invoke `edgealpr-export quantize` across each invalid input scenario (missing FP32 model, missing draft manifest fragment, empty calibration directory, missing/malformed eval labels, negative or out-of-range gate threshold, unwritable `--out`) and confirm every invocation exits non-zero with a clear, specific error message.

**Acceptance Scenarios**:

1. **Given** a missing, unreadable, or corrupted FP32 ONNX model or a missing or invalid feature 001 draft manifest fragment, **When** `edgealpr-export quantize` runs, **Then** the command fails before quantization with a clear error message naming the problematic file and reason and exits non-zero.
2. **Given** an empty calibration directory or an empty held-out evaluation directory, **When** `edgealpr-export quantize` runs, **Then** the command fails immediately with a clear error message and exits non-zero.
3. **Given** an evaluation directory with missing, mismatched, or malformed ground-truth labels, **When** `edgealpr-export quantize` runs, **Then** the command fails before quantization with a clear diagnostic message identifying the label error and exits non-zero.
4. **Given** an invalid maximum accuracy-drop threshold (e.g., negative, non-finite, or exceeding 100 percentage points) or an unwritable `--out` path, **When** `edgealpr-export quantize` runs, **Then** the command fails immediately with a clear error message and exits non-zero.

---

### Edge Cases

- What happens when an image appears in both the calibration and evaluation sets under different filenames or inside nested subdirectories? Disjointness is checked by cryptographic content hash of every image file, so renamed or relocated duplicates are still detected and rejected before quantization or evaluation runs.
- What happens when duplicate image files exist *within* the calibration set alone or *within* the evaluation set alone? Intra-dataset duplicates do not falsely trigger cross-set overlap, and dataset hashing processes files deterministically in canonical sorted order.
- What happens when INT8 quantization achieves equal or higher accuracy than FP32 (a negative drop)? The observed drop is negative or zero, which satisfies `drop <= max_allowed_drop`, so the accuracy gate passes.
- What happens when the observed accuracy drop equals the configured maximum allowed drop (e.g., exactly 2.0 percentage points for detector or 3.0 percentage points for OCR)? The boundary is inclusive (`drop <= max_allowed_drop`), so the gate passes.
- What happens when a detector evaluation image contains zero ground-truth plates or yields zero predicted detections? Detector `mAP@0.5` computation handles empty ground-truth or empty prediction sets cleanly without division-by-zero or crashes.
- What happens when OCR ground-truth labels contain characters outside the declared character set or empty plate strings? Malformed or out-of-charset ground-truth labels are caught during pre-quantization validation with a clear error identifying the offending label; valid predictions yield well-defined exact-match and character-accuracy scores even on empty decoded strings.
- What happens when either the FP32 or INT8 model produces non-finite values (`NaN` or `Inf`) during calibration or evaluation? Inference fails immediately with a clear diagnostic error and a non-zero exit code, and no releasable output is emitted.
- What happens when `--out` already contains a previously releasable INT8 model or manifest from an earlier run and a subsequent run fails the accuracy gate? The toolkit must not leave a stale releasable marker or releasable manifest fragment claiming the newly failed INT8 model is releasable.
- What happens when the held-out evaluation directory contains non-image label/annotation files alongside images? Image discovery distinguishes image files from label files cleanly while validating that every discovered image file is readable and non-empty.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: The toolkit MUST provide a quantization subcommand under the `edgealpr-export` CLI (e.g., `edgealpr-export quantize`) accepting the FP32 ONNX model path (paired with its feature 001 draft manifest fragment), a calibration image directory, a held-out labeled evaluation directory, an output directory, and optional accuracy-gate threshold overrides.
- **FR-002**: The system MUST support both `detector` and `ocr` model roles exported by feature 001 and MUST read the model role and all input/output/postprocessing parameters exclusively from the feature 001 draft manifest fragment rather than hardcoding or guessing model assumptions.
- **FR-003**: Before executing quantization or evaluation, the system MUST compute cryptographic content hashes of all image files in the calibration directory and all image files in the held-out evaluation directory to check for overlap.
- **FR-004**: If any image content hash appears in both the calibration and held-out evaluation sets (regardless of filename or directory structure), the system MUST refuse to proceed, report the overlapping file paths and content hashes, exit with a non-zero status code, and emit no INT8 model or releasable output.
- **FR-005**: When datasets are disjoint, the system MUST deterministically compute and record both the calibration dataset hash (covering calibration image contents in canonical sorted order) and the evaluation dataset hash (covering evaluation image and label contents in canonical sorted order), independent of filesystem iteration order or parent directory paths.
- **FR-006**: The system MUST quantize the input FP32 ONNX model to an INT8 ONNX model calibrated using images from the calibration directory preprocessed according to the manifest's input tensor specification.
- **FR-007**: The produced INT8 ONNX model MUST be suitable for ARM64 CPU inference with ONNX Runtime (the Raspberry Pi 5 target): it MUST use standard ONNX quantization operators executable on CPU without vendor-specific or GPU-only operators, pass structural model validity checks, and execute inference cleanly via ONNX Runtime on CPU.
- **FR-008**: The quantization process MUST be deterministic: given identical FP32 ONNX model, draft manifest fragment, calibration dataset, and runtime environment, repeated runs MUST produce INT8 ONNX model files with identical cryptographic hashes.
- **FR-009**: The system MUST evaluate both the input FP32 ONNX model and the quantized INT8 ONNX model on the held-out evaluation dataset using the exact preprocessing and postprocessing specifications declared in the draft manifest fragment.
- **FR-010**: For `detector` models, evaluation MUST compute FP32 `mAP@0.5`, INT8 `mAP@0.5`, and the observed drop (`FP32 mAP@0.5 - INT8 mAP@0.5`) on the held-out evaluation dataset.
- **FR-011**: For `ocr` models, evaluation MUST compute FP32 and INT8 plate exact-match accuracy and character accuracy on the held-out evaluation dataset, along with the observed drops for both metrics.
- **FR-012**: The system MUST record FP32 vs INT8 model file sizes (in bytes and size change) and measured host CPU inference latency for both FP32 and INT8 models using identical input shapes, warmup, and timing methodology, clearly identifying latency figures as host CPU measurements.
- **FR-013**: The system MUST generate an accuracy comparison report containing the model role, FP32 and INT8 model cryptographic hashes, calibration dataset hash, evaluation dataset hash, FP32 vs INT8 accuracy metrics and observed drops, configured gate threshold, gate pass/fail outcome, releasable status, model file sizes, and measured host CPU latencies.
- **FR-014**: The system MUST enforce an accuracy gate with configurable maximum allowed drops and default limits of:
  - Detector `mAP@0.5` drop <= 2 percentage points (`0.02` on a `[0.0, 1.0]` scale), and
  - OCR plate exact-match drop <= 3 percentage points (`0.03` on a `[0.0, 1.0]` scale),
  passing when `baseline - int8 <= max_allowed_drop` (inclusive, so accuracy improvements also pass).
- **FR-015**: When the accuracy gate passes, the system MUST emit the INT8 ONNX model, the accuracy report marked as passed and releasable, and updated INT8 draft manifest metadata (recording the INT8 model cryptographic hash, calibration dataset hash, evaluation dataset hash, FP32 and INT8 accuracy metrics, and releasable status aligned with model-package contract `0.1.0`), and exit with code `0`.
- **FR-016**: When the accuracy gate fails, the system MUST emit the accuracy report detailing baseline, INT8, observed drop, configured threshold, gate failure status, and non-releasable status, print a clear failure summary, MUST NOT mark the INT8 model as releasable (and MUST NOT emit or leave any releasable INT8 manifest metadata), and MUST exit with a non-zero status code.
- **FR-017**: Repeated quantization runs with identical inputs and environment MUST produce byte-identical INT8 draft manifest metadata when timestamp fields are excluded (per-run host CPU latency measurements are captured in the comparison report rather than non-deterministic fields in manifest metadata).
- **FR-018**: If either the FP32 or INT8 model produces non-finite values (`NaN` or `Inf`) during calibration or evaluation, the system MUST fail immediately with a clear error message and a non-zero exit code without marking any model releasable.
- **FR-019**: Before quantization, the system MUST validate all CLI options, file/directory paths, dataset non-emptiness, image readability, evaluation label completeness/format, and gate threshold bounds, failing fast with clear human-readable diagnostics and non-zero exit codes.
- **FR-020**: The system MUST automatically create `--out` if it does not exist (provided its parent is writable) and commit finalized releasable artifacts atomically only after all required checks succeed.

### Scope Boundaries (Non-Goals)

- **Out of Scope — Quantization-Aware Training (QAT)**: Model training, fine-tuning, or modifying weights via quantization-aware training is excluded from this feature.
- **Out of Scope — TensorRT Calibration Caches & Engines**: Generating TensorRT calibration caches (`.cache`), `.engine`, or `.plan` files or any GPU-specific serialized runtime artifacts is excluded from this feature.
- **Out of Scope — Full Model Package Assembly**: Assembling complete, versioned release model packages bundling both detector and OCR models alongside golden test suites is deferred to the downstream packaging feature.
- **Out of Scope — On-Device Raspberry Pi 5 Benchmarking**: Automated remote execution or latency measurement on physical Raspberry Pi 5 hardware is excluded; latency is measured locally on the host CPU while ensuring the produced INT8 model format is suitable for ARM CPU ONNX Runtime inference.

### Key Entities *(include if feature involves data)*

- **Quantization Invocation**: Represents a single quantization request for one model role (`detector` or `ocr`), capturing the FP32 ONNX model path, feature 001 draft manifest fragment, calibration image directory, held-out labeled evaluation directory, output directory, and optional maximum accuracy-drop override.
- **Dataset Provenance & Disjointness Record**: The canonical inventory of calibration images and evaluation images/labels, per-file content hashes, disjointness verification outcome, and deterministic calibration and evaluation dataset hashes.
- **Quantized INT8 ONNX Model**: The standalone INT8 ONNX artifact suitable for ARM CPU ONNX Runtime inference, uniquely identified by its cryptographic hash and governed by an explicit releasability status.
- **Accuracy & Comparison Report**: A structured comparison of FP32 versus INT8 covering model role, model hashes, dataset hashes, role-specific accuracy metrics (`mAP@0.5` for detector; plate exact-match accuracy and character accuracy for OCR) and observed drops, configured gate threshold, pass/fail gate decision, releasability indicator, model file sizes, and measured host CPU latencies.
- **INT8 Draft Manifest Metadata**: Releasable manifest metadata emitted only when the accuracy gate passes, aligning with model-package contract `0.1.0` by recording the INT8 artifact hash, calibration dataset hash, evaluation dataset hash, and FP32/INT8 evaluation metrics.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: Users can quantize both supported model roles (`detector` and `ocr`) from FP32 models via a single command invocation, achieving a 100% completion rate on valid inputs with disjoint calibration and labeled evaluation sets.
- **SC-002**: 100% of invocations where calibration and evaluation sets share any image file (including renamed or relocated copies) are rejected before quantization or evaluation begins, exiting non-zero with zero quantized or releasable outputs written.
- **SC-003**: 100% of completed runs record deterministic calibration and evaluation dataset hashes that remain identical across repeated runs and directory relocations and change whenever any image or label byte changes.
- **SC-004**: 100% of generated comparison reports include complete FP32 vs INT8 accuracy metrics for the model's role, observed drops, configured thresholds, model file sizes, measured host CPU latencies, and an explicit releasability status.
- **SC-005**: 100% of quantized models whose accuracy drop is within the configured threshold pass the accuracy gate (exit code 0, marked releasable), and 100% of quantized models whose accuracy drop exceeds the threshold fail the gate (non-zero exit code, report emitted, not marked releasable).
- **SC-006**: Running an identical quantization command twice in the same environment produces identical quantized model cryptographic hashes, identical accuracy metrics, and byte-identical manifest metadata (excluding timestamp fields) on 100% of repeated runs.
- **SC-007**: 100% of releasable INT8 models load and execute CPU inference cleanly without vendor-specific operators and produce 0 out-of-scope artifacts (training checkpoints or device-specific calibration caches/engines).

## Assumptions

- **Single Model per Invocation**: Consistent with feature 001, each quantization invocation operates on one model role (`detector` or `ocr`); quantizing both models uses two invocations.
- **Feature 001 Metadata Availability**: The feature 001 draft manifest fragment (and character set file for OCR) accompanies or is passed alongside the FP32 ONNX model so all preprocessing and postprocessing parameters are sourced strictly from the manifest.
- **Percentage-Point Drop Scale**: Default accuracy-drop limits ("2 points" for detector `mAP@0.5` and "3 points" for OCR plate exact-match) denote percentage points (`0.02` and `0.03` respectively on the `[0.0, 1.0]` metric scale used in the model-package contract).
- **Diagnostic Report on Gate Failure**: When the accuracy gate fails, the comparison report is still written so engineers can inspect baseline, INT8, observed drop, and threshold values, while the INT8 model is explicitly marked non-releasable and no releasable manifest metadata is promoted for packaging.
- **Host CPU Latency Placement**: Because measured host CPU latency naturally varies slightly across runs, latency measurements live in the comparison report while deterministic INT8 manifest metadata excludes run-to-run timing measurements.
- **Deferred Technical Choices**: Specific calibration algorithms, operator quantization schemes, and concrete evaluation label file schemas are deferred to `/speckit-plan`.

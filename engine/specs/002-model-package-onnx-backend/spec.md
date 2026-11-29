# Feature Specification: Model Package Loading & ONNX Runtime Backend

**Feature Branch**: `002-model-package-onnx-backend`

**Created**: 2026-11-29

**Status**: Draft

**Input**: User description: "Add model-package loading and the ONNX Runtime backend. Requirements: - The engine loads a model package directory (manifest.json plus ONNX files), validates it at startup: rejects unknown contract major versions, verifies every sha256, and checks the ONNX model's actual input/output shapes against the manifest. Any failure aborts startup with a specific error message. - Preprocessing (resize/letterbox, color order, layout, normalization) and detector/OCR postprocessing (box format, thresholds, NMS if not in the graph, CTC greedy decode using the manifest's charset and blank index) are driven entirely by the manifest, never hardcoded. - The ONNX Runtime backend implements the InferenceBackend interface, runs on ARM CPU (Raspberry Pi 5) with configurable intra-op thread count, and performs no allocation inside infer() after load(). - A conformance test suite loads the golden package fixture, runs the reference inputs, and asserts outputs match the reference within tolerance. The same suite runs against FakeBackend where applicable. - Success criteria: conformance passes on x86 dev machine and on Pi 5; tampering with a model file or manifest field makes startup fail clearly. - Non-goals: TensorRT, camera."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - Model Package Loading & Fail-Loud Startup Validation (Priority: P1)

As an engine operator or system integrator, I want the engine to load a model package directory (`manifest.json`, ONNX model files, and auxiliary character-set files) and strictly validate its contract version, file integrity, and model graph metadata at startup so that corrupted, tampered, or mismatched model packages never silently produce wrong inference results.

**Why this priority**: Model package integrity and contract alignment are the foundation for trustworthy inference. Catching unsupported contract versions, tampered binaries, missing auxiliary files, or graph-to-manifest mismatches at startup prevents silent accuracy failures and unsafe runtime behavior.

**Independent Test**: Provide a valid model package directory and confirm startup succeeds and loads every declared model entry; then independently mutate the contract major version, flip a byte in a model file, alter a manifest SHA-256 digest, reference a traversal/missing path, corrupt the OCR character set or blank token index, and mismatch a model graph's input/output tensor name, shape, or data type—verifying each defect aborts startup immediately with a specific diagnostic message.

**Acceptance Scenarios**:

1. **Given** a valid model package directory whose `manifest.json` declares a supported contract major version, accurate SHA-256 digests for every listed model file, valid auxiliary files, and tensor specifications matching the actual ONNX model graphs, **When** the engine starts up, **Then** package validation succeeds and all required models and metadata are loaded cleanly.
2. **Given** a `manifest.json` whose `contract_version` specifies an unsupported major version or malformed version string, **When** the engine starts up, **Then** startup aborts immediately with a non-zero exit/error status and a specific diagnostic identifying the incompatible contract version.
3. **Given** any ONNX model file in the package whose actual SHA-256 digest differs from the checksum recorded in `manifest.json` (whether the model file was tampered with or the manifest checksum was altered), **When** the engine starts up, **Then** startup aborts immediately with a specific error message naming the offending model file and checksum mismatch.
4. **Given** an ONNX model whose actual graph input or output tensor names, ranks, static dimensions, or data types differ from those declared in `manifest.json`, **When** the engine starts up, **Then** startup aborts immediately with a specific error message identifying the mismatched tensor, expected specification, and actual graph metadata (while accepting declared dynamic dimensions).

---

### User Story 2 - ONNX Runtime CPU Backend Execution & Zero-Allocation Hot Path (Priority: P2)

As a deployment engineer, I want an ONNX Runtime CPU inference backend implementing the hardware-agnostic `InferenceBackend` interface that runs reliably on both x86 development hosts and ARM64 Raspberry Pi 5 devices with configurable intra-op thread parallelism and zero heap allocations during steady-state inference so that real detector and OCR models execute deterministically within edge latency budgets.

**Why this priority**: Real CPU inference behind the existing backend boundary is required to replace synthetic stubs on the Raspberry Pi 5 target while upholding strict hot-path zero-allocation and isolation guarantees.

**Independent Test**: Load detector and OCR ONNX models via the ONNX Runtime CPU backend on both an x86 host and a Raspberry Pi 5 host with a configured intra-op thread count, run repeated warm `infer()` calls under an active heap allocation counter, verify zero heap allocations occur after `load()`, verify bit-for-bit identical outputs across repeated calls, and verify invalid runtime inputs return clear errors without throwing.

**Acceptance Scenarios**:

1. **Given** a validated ONNX model loaded into the ONNX Runtime backend with a positive intra-op thread count configured for CPU execution, **When** `infer()` executes synchronously on either an x86 development workstation or an ARM64 Raspberry Pi 5 device, **Then** the backend executes on CPU using the configured thread count and returns valid output tensor views matching the declared shapes and data types.
2. **Given** a successfully loaded ONNX Runtime backend instance, **When** steady-state `infer()` invocations execute repeatedly with valid input tensors, **Then** zero heap allocations occur during `infer()`, outputs across identical inputs are bit-for-bit deterministic, and output buffer views remain valid and unaltered until the next `infer()` call or backend destruction.
3. **Given** an unloaded backend or an `infer()` call receiving a null buffer, mismatched byte size, wrong rank or static dimension, or wrong data type, **When** `infer()` is called, **Then** no exception is thrown and the backend returns an appropriate non-OK error status identifying the violation.

---

### User Story 3 - Manifest-Driven Preprocessing & Detector/OCR Postprocessing (Priority: P3)

As an ML or systems engineer, I want all image/crop preprocessing and all detector/OCR postprocessing rules to be driven entirely by `manifest.json` rather than hardcoded in the engine so that updated models with different resolutions, color orders, tensor layouts, normalization formulas, box formats, NMS behavior, or character sets can be deployed by swapping the model package alone.

**Why this priority**: Treating `manifest.json` as the single source of truth decouples model training/export evolution from engine code releases and prevents silent coordinate, scaling, or character-decoding bugs when models change.

**Independent Test**: Supply model packages with distinct manifest preprocessing configurations (letterbox vs. stretch, RGB vs. BGR, NCHW vs. NHWC, mean/std vs. scale normalization) and distinct postprocessing configurations (xyxy vs. xywh, normalized vs. pixel boxes, in-graph vs. host NMS, all score semantics, and custom OCR character sets/blank indices), and verify outputs match reference calculations without modifying or recompiling engine code.

**Acceptance Scenarios**:

1. **Given** a manifest input specification defining target shape, data type, `NCHW` or `NHWC` layout, `RGB` or `BGR` color order, `letterbox` (with `pad_value`) or `stretch` resize policy, and `mean`/`std` or `scale` normalization, **When** source frames or plate crops are preprocessed, **Then** the engine applies the exact manifest-declared transformations, records geometric scale/padding metadata, and performs zero hot-path heap allocations.
2. **Given** a manifest detector output and postprocessing specification declaring `xyxy` or `xywh` box format, normalized or pixel coordinates, score semantics (`class_prob`, `objectness_times_class`, or `logit`), `conf_threshold`, `nms_iou_threshold`, and whether NMS was already applied in the graph (`nms_applied`), **When** raw detector output tensors are postprocessed, **Then** the engine applies confidence filtering, runs host-side NMS only when `nms_applied` is false, and maps surviving boxes back to original source-frame coordinates clamped to image bounds.
3. **Given** a manifest OCR output and postprocessing specification declaring score semantics (`softmax_prob`, `log_softmax`, or `logit`), `charset_file`, `blank_token_index`, and `ctc_greedy` decoding, **When** raw OCR output tensors are postprocessed, **Then** the engine collapses consecutive duplicate token indices, removes blank tokens, maps remaining indices to UTF-8 plate characters from `charset_file`, and computes plate confidence without hardcoded character tables.

---

### User Story 4 - Shared Conformance Suite & Golden Package Verification (Priority: P4)

As a QA or platform engineer, I want a unified conformance test suite that exercises the ONNX Runtime backend against the golden test package fixture and runs all applicable checks against `FakeBackend` so that every backend implementation is continuously proven contract-compliant on both x86 and Raspberry Pi 5.

**Why this priority**: A single shared conformance harness guarantees behavioral and numerical parity across backends and target architectures while validating hot-path memory, determinism, and startup-failure contracts automatically.

**Independent Test**: Execute the conformance test suite against a golden test package fixture (`manifest.json`, detector/OCR models, `charset.txt`, and reference inputs/outputs with tolerances) on both x86 and Raspberry Pi 5, confirming numerical outputs pass within tolerance, negative startup tests fail with expected error categories, and all applicable checks plus canned-sequence and fault-injection tests pass on `FakeBackend`.

**Acceptance Scenarios**:

1. **Given** the golden test package fixture containing `manifest.json`, reference detector and OCR ONNX models, `charset.txt`, and reference test cases with per-precision `atol`/`rtol` tolerances, **When** the conformance suite runs against the ONNX Runtime backend, **Then** every case produces output tensors matching reference shapes and data types exactly, satisfies element-wise numerical equivalence within declared tolerances, and contains no unexpected `NaN` or `Inf` values.
2. **Given** negative conformance fixtures with missing model files, tampered SHA-256 checksums, or mismatched graph tensor names, shapes, or data types, **When** startup validation runs on the real backend, **Then** each check fails cleanly with its expected startup error category and leaves the backend unloaded.
3. **Given** the shared conformance test suite configured with `FakeBackend`, **When** all applicable lifecycle, input validation, determinism, buffer-lifetime, zero-allocation, canned-sequence, and fault-injection test cases execute, **Then** every applicable test passes without requiring real model files.

---

### Edge Cases

- **Minor/patch vs. major contract version differences**: A manifest with a compatible major version and newer minor/patch version (for example, `0.2.0` when `0.1.0` is baseline) is accepted if schema-compatible, whereas an unknown major version (such as `1.0.0`) or malformed semver string aborts startup immediately.
- **Single-byte tampering or manifest field alteration**: Changing a single byte in any ONNX file (even an inactive precision variant listed in `manifest.json`) or modifying any checksum, tensor name, dimension, or data type in `manifest.json` causes startup validation to abort with an explicit diagnostic.
- **Unsafe or malformed package paths**: Manifest file references containing parent directory traversal (`..`), absolute paths, non-ONNX model extensions, or forbidden precompiled engine-cache files are rejected at startup.
- **Corrupted or inconsistent OCR charset configuration**: Missing or empty `charset_file`, invalid UTF-8 sequences, a `blank_token_index` outside the valid token range, or a mismatch between the charset/blank index bounds and the OCR output class dimension aborts startup clearly.
- **Dynamic tensor dimensions at load vs. inference**: Models declaring dynamic (`null` / `-1`) dimensions (such as OCR variable batch size) pass startup graph validation when static dimensions and ranks match, and steady-state `infer()` validates concrete input shapes against preallocated capacity limits without performing heap allocations.
- **Missing requested precision or duplicate `(role, precision)` entries**: Selecting a precision (e.g., `int8` or `fp32`) not present for a required role, or loading a manifest with duplicate entries for the same `(role, precision)` pair, fails loudly at startup.
- **Invalid intra-op thread count**: Configuring zero or negative intra-op CPU threads aborts startup with a clear diagnostic rather than silently falling back or crashing.
- **Boundary cases in detector and OCR postprocessing**: Zero candidate boxes above `conf_threshold`, overlapping boxes near the `nms_iou_threshold` boundary, boxes extending past image borders after inverse letterbox unpadding, OCR sequences consisting exclusively of blank tokens (yielding empty plate text), repeated characters separated by a blank token (`A, blank, A` -> `AA`) versus adjacent duplicates (`A, A` -> `A`), and extreme logit magnitudes handled without numerical overflow.
- **Unexpected `NaN` or `Inf` in inference outputs**: Golden conformance checks explicitly fail any case whose actual output tensors contain unexpected `NaN` or `Inf` values even if tolerance arithmetic might otherwise be obscured.
- **Pre-load or malformed runtime inputs to `infer()`**: Calling `infer()` before `load()`, passing a null pointer, passing a byte size inconsistent with concrete shape and data type, or passing a mismatched rank, static dimension, or data type returns the exact contract error status without throwing or allocating.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST load a model package from a directory containing `manifest.json`, all referenced ONNX model files, and auxiliary files (such as OCR character-set files).
- **FR-002**: System MUST validate the manifest's `contract_version` at startup, accepting compatible major versions (`0.x.y`) and aborting startup on unknown/unsupported major versions or malformed version strings.
- **FR-003**: System MUST validate `manifest.json` structure and field constraints against the model-package contract at startup—including required fields, rejection of unknown properties, valid value ranges and enumerations, safe relative file paths without directory traversal, required calibration hashes for `int8` entries, and unambiguous entries for required model roles and selected precision.
- **FR-004**: System MUST compute and verify the SHA-256 checksum of every model file declared in `manifest.json` against its recorded digest at startup.
- **FR-005**: System MUST inspect each loaded ONNX model's actual graph input and output tensor names, ranks, shapes (requiring exact match on static dimensions while accepting declared dynamic dimensions), and data types against `manifest.json` at startup.
- **FR-006**: System MUST load and validate the OCR `charset_file` (UTF-8, one token per line) at startup and verify that `blank_token_index` is within valid bounds and consistent with the OCR model's output class dimension.
- **FR-007**: On any startup validation failure (missing file, malformed manifest, unsupported contract major version, SHA-256 mismatch, invalid charset, invalid thread count, or ONNX graph mismatch), the system MUST abort startup immediately with a non-zero exit/error status and a specific diagnostic naming the failure category and offending file, field, or tensor.
- **FR-008**: System MUST provide an ONNX Runtime CPU backend implementing the `InferenceBackend` interface, supporting Linux x86 development machines and Linux ARM64 (Raspberry Pi 5) devices while keeping ONNX Runtime dependencies completely isolated from core pipeline modules.
- **FR-009**: System MUST support a configurable intra-op thread count for CPU inference execution, validating at startup that configured values are positive and applying a deterministic safe default when unspecified.
- **FR-010**: The ONNX Runtime backend MUST preallocate all input/output buffers and execution resources during `load()` and MUST perform zero heap allocations inside `infer()` after `load()` succeeds.
- **FR-011**: During steady-state `infer()`, every `InferenceBackend` implementation MUST never throw uncaught exceptions, MUST validate runtime inputs (loaded state, non-null data pointer, exact byte size for concrete shape and data type, matching rank/static dimensions, and matching data type), MUST return bit-for-bit identical outputs for identical inputs across repeated invocations, and MUST keep returned output buffer views valid and unaltered until the next `infer()` call or backend destruction.
- **FR-012**: System MUST drive image and plate-crop preprocessing entirely from `manifest.json` input specifications—supporting `letterbox` (aspect-ratio-preserving centered resize with `pad_value`) and `stretch` resize policies, `RGB` and `BGR` color orders, `NCHW` and `NHWC` layouts, both `mean`/`std` normalization (`(x / 255.0 - mean[c]) / std[c]` in declared color order) and linear `scale` normalization (`x * scale`), and declared input dimensions and data types—with zero hardcoded model parameters and zero hot-path heap allocations.
- **FR-013**: System MUST record geometric scale and padding offsets produced during preprocessing and apply the inverse transform to map decoded detector boxes accurately into original source-frame pixel coordinates clamped within frame bounds.
- **FR-014**: System MUST drive detector postprocessing entirely from `manifest.json` output and postprocess specifications—supporting `xyxy` and `xywh` box formats, normalized and pixel coordinates, `class_prob`, `objectness_times_class`, and `logit` score semantics, `conf_threshold` filtering, and host-side NMS using `nms_iou_threshold` when `nms_applied` is false (skipping host NMS when `nms_applied` is true)—with zero hardcoded thresholds or formats and zero hot-path heap allocations.
- **FR-015**: System MUST drive OCR postprocessing entirely from `manifest.json` output and postprocess specifications—supporting `softmax_prob`, `log_softmax`, and `logit` score semantics and `ctc_greedy` decoding using the manifest's `charset_file` and `blank_token_index` (collapsing consecutive duplicate indices and removing blanks) to produce UTF-8 plate text and confidence—with zero hardcoded charsets or blank indices and zero hot-path heap allocations.
- **FR-016**: System MUST allow runtime configuration to select the ONNX Runtime CPU backend alongside a model package directory while preserving full compatibility with `FakeBackend` execution.
- **FR-017**: System MUST provide a shared parameterized conformance test suite that executes against the ONNX Runtime backend and against `FakeBackend` for all applicable contract test cases.
- **FR-018**: The conformance test suite MUST load the golden package fixture (`manifest.json`, detector/OCR models, `charset.txt`, and reference test suite metadata with `.npy` reference inputs and outputs), run all reference inputs through the backend, and assert exact output tensor count, shapes, and data types, numerical closeness within the suite's declared per-precision tolerances (`|actual - expected| <= atol + rtol * |expected|`), and absence of unexpected `NaN` or `Inf` values.
- **FR-019**: The conformance test suite MUST verify startup failure checks (missing file, tampered SHA-256, graph I/O mismatch), runtime input validation (pre-load call, invalid pointer/byte size, wrong shape, wrong data type), 10-call determinism, 100-call output buffer lifetime, and 50-call warm zero-allocation `infer()` execution, as well as `FakeBackend`-specific canned sequence and fault-injection behaviors.
- **FR-020**: Scope exclusions — hardware GPU acceleration / TensorRT backends, local TensorRT engine caching, and physical camera video capture MUST NOT be implemented in this feature.

### Key Entities *(include if feature involves data)*

- **Model Package**: Immutable directory bundling `manifest.json`, ONNX model binaries, and auxiliary artifacts such as the OCR character-set file.
- **Package Manifest**: Validated contract document (`model-package` `0.1.0`) specifying contract version, package metadata, model entries, input preprocessing rules, output tensor/semantic descriptors, postprocessing parameters, and evaluation metrics.
- **Model Entry & Tensor Specification**: Per-model descriptor keyed by role (`detector` or `ocr`) and precision (`fp32` or `int8`), capturing file path, SHA-256 checksum, input/output tensor names, static/dynamic shapes, and data types.
- **Inference Backend**: Hardware-agnostic execution boundary supporting model loading and startup validation, metadata/shape inspection, and zero-allocation synchronous inference (implemented by both the ONNX Runtime CPU backend and `FakeBackend`).
- **Preprocessing Transform**: Manifest-driven conversion from source image or crop into a model input tensor along with recorded scale and symmetric padding offsets for coordinate inversion.
- **Decoded Detector & OCR Results**: Manifest-driven postprocessed outputs—source-frame bounding boxes with confidence scores for detection, and UTF-8 plate strings with confidence scores decoded via CTC greedy rules for OCR.
- **Golden Test Package & Conformance Suite**: Reference validation package (models, manifest, reference `.npy` inputs/outputs, and per-precision tolerances) paired with a parameterized test suite checking contract adherence across backends.

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: 100% of conformance test cases—including every golden package reference case matching expected shapes, data types, and per-precision numerical tolerances (`|actual - expected| <= atol + rtol * |expected|`) with zero unexpected `NaN` or `Inf` values—pass on both an x86 development machine and a Raspberry Pi 5 target device.
- **SC-002**: 100% of applicable contract conformance test cases (lifecycle, input validation, determinism, buffer lifetime, zero-allocation hot path, canned sequences, and fault injection) pass when executed against `FakeBackend`.
- **SC-003**: 100% of startup tampering and corruption tests—covering single-byte modification of any model file, alteration of any manifest checksum/shape/dtype/tensor-name field, unsupported contract major versions, missing files, and unsafe traversal paths—abort startup before inference execution with a specific error message identifying the defect.
- **SC-004**: Exactly 0 heap allocations occur across 50 consecutive warm `infer()` calls after `load()` completes, and 10 consecutive invocations on identical inputs produce 100% bit-for-bit identical output bytes.
- **SC-005**: 100% of supported manifest preprocessing policies (`letterbox`/`stretch`, `RGB`/`BGR`, `NCHW`/`NHWC`, `mean`/`std` and `scale`) and postprocessing policies (`xyxy`/`xywh`, normalized/pixel boxes, in-graph/host NMS, all score semantics, and manifest-driven OCR CTC greedy decoding) operate purely from `manifest.json` with 0 hardcoded parameters or engine code changes required between differing packages.
- **SC-006**: Configurable CPU intra-op thread count takes effect cleanly on both x86 and Raspberry Pi 5 hosts, while non-positive thread counts fail startup cleanly.
- **SC-007**: All test suites pass with zero memory leaks, zero memory-safety errors, and zero uncaught exceptions on the hot path, with TensorRT and physical camera capture excluded.

## Assumptions

- **Contract Baseline**: This feature targets `model-package` `0.1.0`, `inference-backend` `0.1.0`, and `external-outputs` `0.1.0`; major version `0` (`0.x.y`) is the only supported contract major version at startup.
- **Whole-Package Checksum Verification**: At startup, the engine verifies the SHA-256 checksum of every model entry declared in `manifest.json` (not just the actively selected precision) so tampering with any packaged file is detected immediately.
- **Intra-Op Thread Configuration**: Intra-op thread count is configurable via backend/runtime configuration and defaults to a safe, deterministic positive value when omitted; values less than or equal to zero are rejected at startup.
- **Dynamic Batch Capacity Bounding**: For models declaring dynamic dimensions (such as OCR inputs with dynamic batch size `null`), startup preallocates fixed-capacity runtime buffers up to a bounded capacity so steady-state `infer()` executes with zero heap allocations; runtime inputs exceeding preallocated capacity fail cleanly with an error status rather than allocating.
- **Manifest as Single Source of Truth**: Preprocessing parameters, score semantics, box formats, NMS applicability, CTC blank index, and charset mapping come exclusively from `manifest.json` rather than hardcoded defaults or runtime overrides.
- **Golden Fixture Availability**: The golden test package conforms to the Contract A golden test package format (`manifest.json`, detector/OCR models, `charset.txt`, `golden/suite.json`, and `.npy` tensors) and is supplied as a test fixture for conformance execution on both x86 and Raspberry Pi 5.
- **Explicit Non-Goals**: TensorRT inference, TensorRT engine cache generation/loading, physical camera capture, multi-frame tracking integration, and RTSP streaming are out of scope for this feature.

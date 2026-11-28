# Phase 0 Research: Model Packaging, Validation & Golden Test Fixture

**Feature**: `003-packaging-validation` | **Date**: 2026-11-28

## 1. JSON Schema Resolution (`../contracts/model-package/manifest.schema.json`)

- **Decision**: Resolve the Contract A `0.1.0` manifest schema in strict precedence order inside `edgealpr_export/validate/schema.py`:
  1. Explicit `--schema <path>` CLI override when provided.
  2. Canonical monorepo schema discovered at `../contracts/model-package/manifest.schema.json` (relative to the `toolkit/` repository root when running from a monorepo checkout).
  3. Bundled fallback `edgealpr_export.manifest_fragment.schemas/manifest.schema.json` (for standalone wheel/editable installs outside the monorepo).
  Validate using `jsonschema.Draft202012Validator` with `FormatChecker()` (after `Draft202012Validator.check_schema(schema)`), parsing JSON with `parse_constant=_reject_json_constant` so non-standard `NaN`/`Infinity` tokens are rejected before schema validation. Add a contract test verifying the bundled schema remains byte-identical to `../contracts/model-package/manifest.schema.json`.
- **Rationale**: Using `../contracts/model-package/manifest.schema.json` directly when inside the monorepo guarantees zero schema drift against the authoritative Contract A definition, while keeping the bundled package data fallback preserves standalone CLI packaging.
- **Alternatives considered**:
  - *Reading only the bundled copy*: Risks silent divergence if `contracts/model-package/manifest.schema.json` evolves without refreshing the copy.
  - *Hardcoding a relative `../contracts/` path only*: Breaks when `edgealpr-export` is installed as a standalone Python wheel outside the monorepo tree.

## 2. Reuse of Upstream Manifest Fragments & Quantization Reports (No Duplication)

- **Decision**: Reuse existing domain models, parsers, provenance helpers, and schema validators instead of duplicating logic:
  - Reuse `edgealpr_export.types` (`ModelEntry`, `InputTensorSpec`, `OutputTensorDescriptor`, `DetectorOutputSpec`, `OcrOutputSpec`, `DetectorPostprocessSpec`, `OcrPostprocessSpec`, `DetectorAccuracyMetrics`, `OcrAccuracyMetrics`, `AccuracyGateResult`, `AccuracyReport`).
  - Reuse `edgealpr_export.manifest_fragment.provenance.compute_sha256` (`hashlib.sha256` streaming) and `detect_git_state`.
  - Reuse `edgealpr_export.manifest_fragment.builder` (`load_fp32_fragment`, `write_charset_file`, `_parse_input_spec`, `_parse_output_tensors`, `_serialize_json_mapping`, `_reject_json_constant`), extending `builder.py` with `load_int8_fragment(model_path, fragment_path)` and `load_accuracy_report(report_path)`.
  - Reuse `edgealpr_export.manifest_fragment.validator` (`validate_schema_payload`, `validate_accuracy_report`).
  - Cross-verify during packaging:
    - Every FP32 model's SHA-256 matches its `manifest.fragment.json` and (when an accuracy report is supplied) matches `report.fp32_model_sha256`.
    - Every INT8 model's SHA-256 matches its `manifest.int8.fragment.json` and `report.int8_model_sha256`.
    - INT8 `calibration_dataset_hash`, `eval_dataset_hash`, and `fp32_metrics`/`int8_metrics` agree between `manifest.int8.fragment.json` and `accuracy-report.json`.
    - Any INT8 model with `report.releasable is False` or `report.gate.passed is False` is rejected immediately with `AccuracyGateError` (exit code `4`).
- **Rationale**: Feature 001 and Feature 002 already enforce Contract A `0.1.0` `modelEntry` and accuracy-report schemas; reusing their loaders and dataclasses preserves a single source of truth and eliminates parser drift.
- **Alternatives considered**:
  - *Writing separate JSON parsers inside `package/`*: Would duplicate `_parse_input_spec`, `_parse_output_tensors`, and schema validation across two modules.

## 3. Evaluation Dataset Hash Derivation (`metrics.eval_dataset_hash`)

- **Decision**: Populate `manifest.json`'s `metrics` object from validated accuracy reports for both `detector` and `ocr`:
  - `metrics.detector.fp32` (`map_50`) and `metrics.ocr.fp32` (`plate_exact_match`, `char_accuracy`) are always populated from the validated role reports (required by Contract A `0.1.0` even for FP32-only packages).
  - `metrics.detector.int8` and `metrics.ocr.int8` are populated whenever an `int8` model for that role is included in `models[]`.
  - For `metrics.eval_dataset_hash`: if the detector and OCR reports share the identical `eval_dataset_hash`, store that 64-hex digest verbatim; if they have distinct role-specific evaluation dataset hashes (e.g., full-frame detection images vs cropped-plate OCR images), compute `hashlib.sha256(f"detector:{det_eval_hash}\nocr:{ocr_eval_hash}\n".encode("utf-8")).hexdigest()` deterministically.
- **Rationale**: Contract A `0.1.0` specifies a single top-level `metrics.eval_dataset_hash` (`sha256`) alongside both `detector` and `ocr` metrics. Using the shared hash verbatim when equal and a deterministic canonical domain-separated SHA-256 when distinct satisfies both single-dataset and dual-dataset workflows deterministically.
- **Alternatives considered**:
  - *Picking only the detector or OCR hash arbitrarily*: Loses auditability for the other role's evaluation dataset when separate eval directories are used.

## 4. SHA-256 Checksums & Path Containment (`hashlib`)

- **Decision**: Reuse `compute_sha256` (standard library `hashlib.sha256()` reading in `1 MiB` chunks) for all file checksum computation and verification. Resolve every relative file reference (`model.file`, `postprocess.charset_file`, and golden `.npy` files) against `package_dir.resolve()` and enforce `resolved_path.is_relative_to(package_dir.resolve())` plus reject `..` components and absolute paths before opening any file. Additionally scan `package_dir.rglob("*.engine")` and `package_dir.rglob("*.plan")` to forbid TensorRT engine artifacts.
- **Rationale**: Standard library `hashlib` adds zero dependencies, matches `contracts/model-package/validate_manifest.py` byte-for-byte, and `resolve().is_relative_to()` prevents both `..` path traversal and symlink escapes.
- **Alternatives considered**:
  - *String-only path checks without `.resolve()`*: Vulnerable to symlinks inside the package directory pointing outside the package root.

## 5. ONNX Graph Contract Conformance Check

- **Decision**: Implement `edgealpr_export/validate/onnx_checker.py` using `onnx.load(..., load_external_data=False)` and `onnx.checker.check_model(model_proto, full_check=True)` to validate structural integrity and compare graph I/O tensors against each `ModelEntry` in `manifest.json`:
  - Map ONNX `TensorProto.DataType` codes (`FLOAT`, `FLOAT16`, `UINT8`, `INT8`, `INT32`, `INT64`) to Contract A `dtype` strings.
  - Require exact graph input count (`1`), matching `input.tensor_name`, matching `input.dtype`, matching rank (`len(onnx_shape) == len(manifest_shape)`), and dimension compatibility: a manifest `null` dimension accepts any static (`>= 1`) or symbolic/unknown ONNX dimension; a static manifest integer `k` requires the ONNX dimension to be static `k`.
  - Require exact output tensor count (`len(output.tensors)`), matching each `tensor_name`, `dtype`, rank, and static/dynamic dimension compatibility in order.
- **Rationale**: Satisfies Contract A §3 consumer/producer contract guarantees ("Inspect the ONNX graph's input and output tensor names, shapes (matching static dims; accepting declared dynamic `null` dims), and dtypes against `manifest.json`") and catches mismatched ONNX files before runtime deployment.
- **Alternatives considered**:
  - *Checking only SHA-256 and JSON schema*: Would miss cases where someone packaged a valid ONNX file whose manifest metadata was edited with mismatched tensor names or dimensions.

## 6. Programmatic Toy ONNX Models for Golden Fixture (`onnx.helper`)

- **Decision**: Build tiny, deterministic, self-contained toy ONNX models programmatically using `onnx.helper` and `onnx.numpy_helper` (opset 17, standard `ai.onnx` domain only, no PyTorch checkpoints, no external images/datasets, total golden package size ~15–25 KB):
  - **Toy Detector FP32 (`detector.onnx`)**:
    - Input `images`: shape `[1, 3, 16, 16]`, `float32`, `NCHW`, `RGB`, `{"scale": 1.0 / 255.0}`, `{"mode": "letterbox", "pad_value": 114}`.
    - Graph: `Conv` (3→5 channels, `3×3`, `stride=4`, `pads=[1,1,1,1]`, deterministic small weights/bias) → `[1, 5, 4, 4]` → `Reshape` to `[1, 5, 16]` → `Sigmoid` → output `output0` (`[1, 5, 16]`, `float32`).
    - Semantics: `box_format: "xywh"`, `coords_normalized: true`, `nms_applied: false`, `score_semantics: "class_prob"`; postprocess `conf_threshold: 0.35`, `nms_iou_threshold: 0.45`.
  - **Toy Detector INT8 (`detector.int8.onnx`)**:
    - Same I/O contract (`images` `[1, 3, 16, 16]` `float32` → `output0` `[1, 5, 16]` `float32`), inserting standard ONNX `QuantizeLinear` + `DequantizeLinear` (`int8` zero-point `0`, fixed scale) on input activations and quantized `int8` weights (`Conv` → `Reshape` → `Sigmoid`), matching Feature 002's QDQ format.
  - **Toy OCR FP32 (`ocr.onnx`)**:
    - Input `plate_crop`: shape `[None, 3, 8, 16]` (symbolic dim `"batch"`), `float32`, `NCHW`, `RGB`, `{"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}`, `{"mode": "stretch"}`.
    - Graph: `Conv` (3→12 channels, kernel `(8, 4)`, `stride=(1, 4)`, `pads=[0,0,0,0]`) → `[batch, 12, 1, 4]` → `Squeeze(axes=[2])` → `[batch, 12, 4]` → `Transpose(perm=[0, 2, 1])` → output `logits` (`[None, 4, 12]`, `float32`, symbolic `"batch"`).
    - Semantics: `score_semantics: "logit"`; postprocess: `charset_file: "charset.txt"` (12 tokens: `["<blank>", "0", "1", "2", "3", "4", "5", "6", "7", "8", "9", "A"]`), `blank_token_index: 0`, `decoding: "ctc_greedy"`.
  - **Toy OCR INT8 (`ocr.int8.onnx`)**:
    - Same dynamic-batch I/O contract (`plate_crop` `[None, 3, 8, 16]` → `logits` `[None, 4, 12]`) using programmatic `QuantizeLinear`/`DequantizeLinear` (`int8`) QDQ nodes.
  - Canonicalize every `ModelProto` (`producer_name="edgealpr-export"`, cleared `doc_string` and `metadata_props`, sorted initializers) and verify via `onnx.checker.check_model(proto, full_check=True)`.
- **Rationale**: Programmatic `onnx.helper` graphs avoid PyTorch export overhead, guarantee tiny binary size (`< 25 KB` total), support dynamic batch testing for OCR (`batch=2` concrete `.npy` tensor vs `[None, 3, 8, 16]` manifest shape), exercise both FP32 and QDQ INT8 paths required by Contract B `CONF-09`/`CONF-10`, and remain 100% deterministic across runs and platforms.
- **Alternatives considered**:
  - *Exporting tiny PyTorch `nn.Module`s + running `quantize_static`*: Much slower, creates larger graphs, and couples golden fixture generation to PyTorch and calibration image synthesis unnecessarily.

## 7. NumPy `.npy` Golden Tensors & Validation

- **Decision**:
  - **Generation (`golden/generator.py`)**: Create deterministic inputs via `np.random.default_rng(42)` (`[1, 3, 16, 16]` `float32` in `[0, 1]` for detector; `[2, 3, 8, 16]` `float32` in `[-1, 1]` for OCR to exercise dynamic batch `batch=2`), run each toy ONNX model through single-threaded `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`, verify `np.isfinite` on all outputs, ensure every tensor is C-contiguous little-endian (`np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))`), and write `.npy` files with `np.save(..., allow_pickle=False)`. Emit `golden/suite.json` with tolerances `fp32: {"atol": 1e-4, "rtol": 1e-3}` and `int8: {"atol": 1e-2, "rtol": 5e-2}` per Contract A §4.
  - **Validation (`validate/validator.py`)**: Whenever `golden/suite.json` exists (unless `--no-golden` is explicitly passed), validate `suite.json` against `golden-suite.schema.json`, check `.npy` headers using `numpy.lib.format.read_magic` and `read_array_header_1_0` / `_read_array_header` (verifying format version `>= 1.0`, `fortran_order is False`, little-endian `<` or single-byte `|` descr, non-object dtype), load with `np.load(..., allow_pickle=False)`, verify dtype/shape compatibility with `manifest.json` (accepting concrete positive integers for `null` dynamic dims), check `np.isfinite`, execute the packaged model via CPU ONNX Runtime, and assert element-wise `np.all(np.abs(actual - expected) <= atol + rtol * np.abs(expected))`.
- **Rationale**: Directly fulfills Contract A §4 (`.npy` format v1.0+, C-contiguous, little-endian, matching manifest shape/dtype, element-wise tolerance check) and Contract B `CONF-09`/`CONF-10`.
- **Alternatives considered**:
  - *Using `.npz` or raw binary blobs*: Explicitly disallowed by Contract A §4 and Contract B (`*.npy`).

## 8. Atomic Validate-Before-Emit Staging

- **Decision**: Both `edgealpr-export package` and `edgealpr-export golden` construct all files inside an isolated `tempfile.TemporaryDirectory`, run `validate_package(staging_dir, ...)` in full (JSON Schema, semantics, SHA-256 checksums, charset, ONNX graph contract, forbidden files, and golden suite when present), and only upon a passing `ValidationReport` atomically commit staged files into `--out` using the existing `_commit_staged_file` (`os.replace`) pattern. On any error, `--out` is neither created nor modified.
- **Rationale**: Directly enforces Constitution Principle II ("Validate Before Emit") and ensures failed runs never emit partial or invalid packages.
- **Alternatives considered**:
  - *Writing to `--out` directly and deleting on failure*: Leaves a window of partial files and risks corrupting a pre-existing valid package directory if validation fails.

## 9. Negative Test Matrix (Corrupted Hashes & Removed Required Fields)

- **Decision**: Build a comprehensive unit, contract, and CLI integration test suite covering:
  - **Hash corruption**: Modify 1 byte of `detector.onnx`, `detector.int8.onnx`, `ocr.onnx`, or `ocr.int8.onnx` -> `validate` exits `1` naming the file, expected SHA-256, and actual SHA-256; passing mismatched file to `package` exits `1` before emitting anything.
  - **Removed required manifest fields**: Remove each required field (`contract_version`, `package_name`, `package_version`, `created_utc`, `source_git_hash`, `models`, `metrics`, `metrics.eval_dataset_hash`, `metrics.detector`, `metrics.ocr`, `metrics.detector.fp32`, `metrics.ocr.fp32`, `calibration_dataset_hash` on an `int8` entry, `metrics.<role>.int8` when an `int8` entry is present) -> `validate` exits `1` naming the missing field path.
  - **Additional negative scenarios**: Unknown property (`additionalProperties`), wrong `contract_version` major (`1.0.0`), missing `detector` or `ocr` role, duplicate `(role, precision)`, ONNX tensor name/shape/dtype mismatch, empty/missing/out-of-range `charset.txt`, `..` / symlink escape, forbidden `.engine`/`.plan` artifact, gate-failed INT8 accuracy report (`releasable: false`, exit `4`), corrupted golden `.npy` or tolerance violation.
- **Rationale**: Directly satisfies the feature's explicit test requirements and guarantees every failure mode produces an actionable diagnostic.
- **Alternatives considered**:
  - *Testing only happy-path packaging*: Insufficient to prove `validate` rejects specific defects with clear error messages.

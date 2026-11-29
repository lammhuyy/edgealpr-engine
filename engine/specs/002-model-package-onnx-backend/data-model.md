# Phase 1 Data Model: Model Package Loading & ONNX Runtime Backend

**Feature Branch**: `002-model-package-onnx-backend`  
**Date**: 2026-11-29  
**Spec**: [spec.md](spec.md) | **Research**: [research.md](research.md)

This document defines the domain entities, ownership semantics, validation rules, and state transitions across `edgealpr::model_package`, `edgealpr::vision`, `edgealpr::backends` (ONNX Runtime), `edgealpr::core` integration, and the golden conformance fixture.

---

## 1. Model Package Entities (`edgealpr::model_package`)

### 1.1 Enumerations

| Type | Values | Source Contract Field |
| --- | --- | --- |
| `ModelRole` | `kDetector`, `kOcr` | `models[].role` (`"detector"`, `"ocr"`) |
| `TensorLayout` | `kNchw`, `kNhwc` | `models[].input.layout` (`"NCHW"`, `"NHWC"`) |
| `ColorOrder` | `kRgb`, `kBgr` | `models[].input.color_order` (`"RGB"`, `"BGR"`) |
| `ResizeMode` | `kLetterbox`, `kStretch` | `models[].input.resize_policy.mode` |
| `NormalizationMode` | `kMeanStd`, `kScale` | `models[].input.normalization` (`oneOf`) |
| `BoxFormat` | `kXyxy`, `kXywh` | `models[].output.semantics.box_format` |
| `DetectorScoreSemantics` | `kClassProb`, `kObjectnessTimesClass`, `kLogit` | `models[].output.semantics.score_semantics` |
| `OcrScoreSemantics` | `kSoftmaxProb`, `kLogSoftmax`, `kLogit` | `models[].output.semantics.score_semantics` |
| `OcrDecodingMode` | `kCtcGreedy` | `models[].postprocess.decoding` (`"ctc_greedy"`) |

### 1.2 Manifest & Package Structures

- **`NormalizationSpec`**
  - `mode`: `NormalizationMode`
  - `mean`: `std::array<float, 4>` (1- or 3-element array expanded to channels; 4th unused)
  - `std`: `std::array<float, 4>` (strictly `> 0.0f`)
  - `mean_std_count`: `std::size_t` (`1` or `3` for 3-channel inputs)
  - `scale`: `float` (strictly `> 0.0f` when `mode == kScale`)

- **`ResizePolicy`**
  - `mode`: `ResizeMode`
  - `pad_value`: `std::uint8_t` (0–255; required when `mode == kLetterbox`, ignored when `kStretch`)

- **`ModelInputSpec`**
  - `tensor`: `inference::TensorSpec` (`name`, `shape` with `-1` for JSON `null`, `dtype`)
  - `layout`: `TensorLayout`
  - `color_order`: `ColorOrder`
  - `normalization`: `NormalizationSpec`
  - `resize_policy`: `ResizePolicy`

- **`DetectorOutputSpec` & `DetectorPostprocessSpec`**
  - `tensors`: `std::vector<inference::TensorSpec>` (`minItems: 1`, `<= kMaxOutputTensors`)
  - `box_format`: `BoxFormat`
  - `coords_normalized`: `bool`
  - `nms_applied`: `bool`
  - `score_semantics`: `DetectorScoreSemantics`
  - `conf_threshold`: `float` (`[0.0, 1.0]`)
  - `nms_iou_threshold`: `float` (`[0.0, 1.0]`)

- **`OcrOutputSpec` & `OcrPostprocessSpec`**
  - `tensors`: `std::vector<inference::TensorSpec>` (`minItems: 1`, `<= kMaxOutputTensors`)
  - `score_semantics`: `OcrScoreSemantics`
  - `charset_file`: `std::string` (validated relative file path)
  - `blank_token_index`: `std::size_t` (`>= 0`, `< charset.size()`)
  - `decoding`: `OcrDecodingMode`
  - `charset`: `std::vector<std::string>` (loaded UTF-8 tokens, 0-based line index; populated at startup)

- **`PackageModelEntry`**
  - `role`: `ModelRole`
  - `relative_file`: `std::string` (matches `relativeOnnxFile` regex)
  - `resolved_path`: `std::string` (absolute/normalized path inside package root)
  - `sha256`: `std::string` (64 lowercase hex chars)
  - `precision`: `inference::Precision` (`kFp32` or `kInt8`)
  - `calibration_dataset_hash`: `std::optional<std::string>` (mandatory 64 lowercase hex when `precision == kInt8`)
  - `input`: `ModelInputSpec`
  - `detector_output`: `std::optional<DetectorOutputSpec>` (present iff `role == kDetector`)
  - `detector_postprocess`: `std::optional<DetectorPostprocessSpec>` (present iff `role == kDetector`)
  - `ocr_output`: `std::optional<OcrOutputSpec>` (present iff `role == kOcr`)
  - `ocr_postprocess`: `std::optional<OcrPostprocessSpec>` (present iff `role == kOcr`)

- **`PackageMetrics`**
  - `eval_dataset_hash`: `std::string` (`sha256`)
  - `detector_fp32_map50`: `double`, `detector_int8_map50`: `std::optional<double>`
  - `ocr_fp32_plate_exact_match` / `ocr_fp32_char_accuracy`: `double`
  - `ocr_int8_plate_exact_match` / `ocr_int8_char_accuracy`: `std::optional<double>`

- **`PackageManifest` & `LoadedModelPackage`**
  - `contract_version`: `std::string` (SemVer with `major == 0`)
  - `package_name`: `std::string` (`^[a-z0-9][a-z0-9._-]{0,63}$`)
  - `package_version`: `std::string` (SemVer)
  - `created_utc`: `std::string` (ISO-8601 UTC `...Z`)
  - `source_git_hash`: `std::string` (`^[0-9a-f]{7,40}$`)
  - `models`: `std::vector<PackageModelEntry>` (`minItems: 1`)
  - `metrics`: `PackageMetrics`
  - `package_dir`: `std::string` (resolved directory path)

### 1.3 Startup Validation Rules (FR-001 through FR-007)

1. **Directory & Forbidden File Check**: `package_dir` must exist and be a directory; `manifest.json` must exist as a regular file. Reject any `.engine` or `.plan` files if discovered in `models[]` (and validate `relativeOnnxFile` regex `^(?!.*\.\.)[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*\.onnx$`).
2. **Contract Major Version**: Parse `contract_version` as SemVer. Reject malformed strings or `major != 0` (`StatusCode::kUnsupported` / non-zero startup abort).
3. **Strict Schema Check (`additionalProperties: false`)**: Every object level (`root`, `metrics`, `detector`, `ocr`, `modelEntry`, `input`, `normalization`, `resize_policy`, `output`, `tensors[]`, `semantics`, `postprocess`) must contain all required keys and zero unknown keys.
4. **Uniqueness & Precision Availability**: Reject duplicate `(role, precision)` pairs in `models[]`. When loading for an engine run, verify the requested `(kDetector, precision)` and `(kOcr, precision)` entries exist (or verify requested role/precision in package test mode).
5. **Path Containment & SHA-256 Verification (Every Model)**: For **every** entry in `models[]` (not only the active precision):
   - Reject relative paths containing `..`, leading `/`, backslashes, or symlinks escaping `package_dir`.
   - Compute streaming SHA-256 over the file bytes and require exact lowercase hex equality with `entry.sha256` (`kFileNotFound` / `kChecksumMismatch`).
6. **OCR Charset & Class Dimension Consistency**:
   - Load `charset_file` relative to `package_dir`, split lines stripping trailing `\r`, reject empty files or empty/invalid UTF-8 lines, verify `blank_token_index < charset.size()`.
   - If the OCR output tensor's last dimension (`C`) is static (`> 0`), require `C == static_cast<int64_t>(charset.size())`.

---

## 2. Vision Preprocessing & Postprocessing Entities (`edgealpr::vision`)

### 2.1 Preprocessing Structures

- **`CropRect`** (pixel crop in source image coordinates)
  - `x`, `y`, `width`, `height` (`std::uint32_t`)
- **`PreprocessTransform`** (produced per `process()` call for inverse box projection)
  - `src_width`, `src_height`: `std::uint32_t`
  - `dst_width`, `dst_height`: `std::uint32_t`
  - `scale_x`, `scale_y`: `float` (equal when `kLetterbox`, independent when `kStretch`)
  - `pad_x`, `pad_y`: `float` (centered integer padding offsets when `kLetterbox`; `0.0f` when `kStretch`)
- **`Preprocessor`** (startup-configured, zero-allocation hot path)
  - **Configuration (`configure(const ModelInputSpec&, uint32_t max_src_w, uint32_t max_src_h)`)**:
    - Extracts target `(C, H, W)` from `ModelInputSpec::tensor.shape` and `layout`.
    - Precomputes normalization constants (`alpha[3]`, `beta[3]` so `norm = pixel * alpha[c] + beta[c]`, plus normalized `pad_value_norm[3]`).
    - Precomputes reusable horizontal/vertical bilinear index & weight tables up to configured dimensions (for fixed frame size; crop resizing uses pre-allocated max-width/height scratch arrays resized once in `configure()`).
  - **Hot-path (`process(...)` / `process_crop(...)` — `noexcept`, 0 heap allocs)**:
    - Accepts source buffer (`const uint8_t*`, stride, width, height, `pipeline::PixelFormat`), optional `CropRect`, destination buffer (`void*`, `byte_size`), and `PreprocessTransform& out_transform`.
    - Writes directly in target `layout` (`NCHW`/`NHWC`), `color_order` (`RGB`/`BGR`), and `dtype` (`float32`, `uint8_t`, `int8`, `float16`).

### 2.2 Detector Postprocessing Structures

- **`DetectorCandidate`** (POD value inside preallocated scratch `std::vector`)
  - `x1`, `y1`, `x2`, `y2`: `float` (already converted to source-frame pixel coords)
  - `confidence`: `float`
- **`DetectorPostprocessor`** (startup-configured, zero-allocation hot path)
  - **Configuration (`configure(const DetectorOutputSpec&, const DetectorPostprocessSpec&, uint32_t model_w, uint32_t model_h, std::size_t max_output_boxes)`)**:
    - Determines tensor layout (`[1, C, N]` vs `[1, N, C]` vs multi-tensor boxes+scores) from manifest `output.tensors`.
    - Pre-reserves `candidates_` (`std::vector<DetectorCandidate>`) and `suppressed_` (`std::vector<std::uint8_t>`) to maximum candidate count `N` declared in manifest shape (default cap if dynamic).
  - **Hot-path (`decode(const inference::TensorViewSet&, const PreprocessTransform&, pipeline::DetectionBox* out_boxes, std::size_t max_out, std::size_t& out_count) noexcept`)**:
    - Applies `score_semantics` (`kClassProb`, `kObjectnessTimesClass`, `kLogit` via `1 / (1 + exp(-x))`), filters `< conf_threshold`, converts `xywh` -> `xyxy`, un-normalizes if `coords_normalized`, applies inverse `PreprocessTransform`, clamps to `[0, src_w] x [0, src_h]`, runs in-place sort + greedy NMS if `!nms_applied`, and writes up to `max_out` boxes.

### 2.3 OCR Postprocessing Structures

- **`OcrPostprocessor`** (startup-configured, zero-allocation hot path)
  - **Configuration (`configure(const OcrOutputSpec&, const OcrPostprocessSpec&, std::size_t max_plate_bytes = 64)`)**:
    - Copies manifest `charset` (`std::vector<std::string>`), `blank_token_index`, `score_semantics`, and expected `[batch, T, C]` layout.
    - Pre-reserves reusable index/probability scratch if needed (actually greedy CTC needs only O(1) registers per timestep!).
  - **Hot-path (`decode(const inference::TensorViewSet&, std::size_t batch_idx, char* out_buf, std::size_t out_cap, std::size_t& out_len, float& out_conf) noexcept`)**:
    - Iterates `t = 0..T-1`, finds `argmax_c`, computes step probability using `score_semantics` (numerically stable `max`-shifted softmax for `kLogit`, `exp` for `kLogSoftmax`, direct for `kSoftmaxProb`), collapses consecutive duplicate indices while resetting `prev_idx = blank_token_index` on blanks, appends UTF-8 token bytes into caller's pre-reserved `out_buf` / `std::string` without allocating, and computes geometric/mean character confidence (returning `0.0f` and empty string if all timesteps are blank).

---

## 3. ONNX Runtime Backend Entities (`edgealpr::backends`)

### 3.1 Configuration & State

- **`OnnxRuntimeBackendConfig`**
  - `intra_op_threads`: `int = 1` (must be `>= 1`; validated in constructor/`load()`)
  - `max_dynamic_batch`: `std::size_t = 8` (must be `>= 1`; bounds dynamic leading `-1` dimension for zero-alloc preallocation)
  - `enable_mem_pattern`: `bool = true`
  - `enable_cpu_mem_arena`: `bool = true`

- **`BatchBindingSlot`** (internal to `OnnxRuntimeBackend::Impl`, created once per concrete batch `b` during `load()`)
  - `batch_size`: `std::int64_t`
  - `input_value`: `Ort::Value` (aliasing `input_storage_` with shape `[b, ...]`)
  - `output_values`: `std::vector<Ort::Value>` (each aliasing `output_storages_[i]` with shape `[b, ...]`)
  - `io_binding`: `Ort::IoBinding` (pre-bound to `input_value` and `output_values`)

- **Backend Lifecycle State Machine**:
  ```text
  [kUnloaded] --load(valid ModelSpec + valid SHA256 + matching ONNX graph)--> [kLoaded]
       ^                                                                        |
       |---- load(invalid/tampered/mismatched) [clears partial state] <---------|
  ```
  - Calling `infer()` in `kUnloaded` returns `StatusCode::kNotLoaded`.
  - Calling `load()` on an already-loaded backend resets state cleanly first; if the new `load()` fails, the backend remains `kUnloaded` (guaranteeing `CONF-03`).

### 3.2 Hot-Path Validation Rules (`infer()`)

1. `loaded_ == true`, else `StatusCode::kNotLoaded`.
2. `intra_op_threads >= 1`, validated at `load()` (`StatusCode::kInvalidArgument`).
3. `input.data != nullptr`, else `StatusCode::kInvalidArgument`.
4. `input.dtype == spec_.input.dtype`, else `StatusCode::kDTypeMismatch`.
5. `input.shape.rank == spec_.input.shape.rank` and every static dim matches (`spec_dim == -1` requires `input_dim >= 1 && input_dim <= max_dynamic_batch`, returning `StatusCode::kShapeMismatch` on rank/static mismatch or exceeding capacity).
6. `input.byte_size == compute_byte_size(input.shape, input.dtype)`, else `StatusCode::kInvalidArgument`.
7. Wrap `session_->Run(...)` in `try { ... } catch (const Ort::Exception& e) { ... } catch (...) { ... }` so **zero exceptions escape `infer()`**.

---

## 4. Golden Conformance Fixture Entities (`edgealpr::testing`)

- **`NpyTensor`**
  - `dtype`: `inference::DataType` (`<f4`, `<f2` converted to `float` or preserved, `|u1`, `|i1`, `<i4`, `<i8`)
  - `shape`: `inference::Shape`
  - `bytes`: `std::vector<std::uint8_t>` (raw little-endian C-contiguous payload)

- **`GoldenTolerance`**
  - `atol`: `double`
  - `rtol`: `double`

- **`GoldenCase`**
  - `id`: `std::string`
  - `role`: `model_package::ModelRole`
  - `precision`: `inference::Precision`
  - `input_path`: `std::string`
  - `output_paths`: `std::vector<std::string>`

- **`GoldenSuite`**
  - `contract_version`: `std::string` (major == `0`)
  - `fp32_tolerance`: `GoldenTolerance`
  - `int8_tolerance`: `std::optional<GoldenTolerance>`
  - `cases`: `std::vector<GoldenCase>`

- **Element-Wise Verification Rule**:
  - Output tensor count, shapes, and dtypes must match `.npy` expectations exactly.
  - For floating-point outputs (`float32`, `float16`): reject any `std::isnan(actual)` or `std::isinf(actual)` (unless `expected` is identically non-finite, which is unexpected in golden fixtures), and require `|actual - expected| <= atol + rtol * |expected|`.
  - For integer outputs: require exact byte/integer equality.

---

## 5. Pipeline & Runtime Configuration Integration

- **`RuntimeConfig` (`edgealpr::io`)**:
  - `backend.type` accepts `"fake"` and `"onnxruntime"` (rejecting `"tensorrt"` with a clear unsupported/non-goal diagnostic).
  - If `backend.type == "onnxruntime"` and `EDGEALPR_ENABLE_ONNXRUNTIME` is `OFF`, startup fails immediately with an actionable message indicating the engine was built without ONNX Runtime support.
  - CLI adds `--intra-op-threads <N>` (default `1`, validated `>= 1`).
- **`AlprInferenceStage` (`edgealpr::core` / pipeline T2 helper)**:
  - Uses `IInferenceBackend` interface pointers only (detector backend + OCR backend) paired with `Preprocessor`, `DetectorPostprocessor`, and `OcrPostprocessor`, operating exclusively on pre-reserved `ResultPool` slots so steady-state `capture -> infer -> output` retains zero heap allocations.

# Data Model: ONNX Export Capability (`001-onnx-export`)

**Date**: 2026-11-28 | **Contract Alignment**: `contracts/model-package/manifest.schema.json` (`0.1.0`)

All domain objects are immutable Python `@dataclass(frozen=True, slots=True)` structures with strict type annotations (`mypy --strict`) and deterministic JSON serialization (`sort_keys=True`).

---

## 1. Core Enumerations & Value Types

- **`ModelRole`** (`Literal["detector", "ocr"]`): Target model role accepted by `--role`.
- **`Precision`** (`Literal["fp32"]`): Export precision for this feature (valid subset of Contract A `["fp32", "int8"]`).
- **`TensorDType`** (`Literal["float32", "float16", "uint8", "int8", "int32", "int64"]`): Matches `#/$defs/dtype`.
- **`TensorLayout`** (`Literal["NCHW", "NHWC"]`): Matches `#/$defs/inputSpec.properties.layout`.
- **`ColorOrder`** (`Literal["RGB", "BGR"]`): Matches `#/$defs/inputSpec.properties.color_order`.
- **`BoxFormat`** (`Literal["xyxy", "xywh"]`): Matches `#/$defs/detectorOutput.properties.semantics.properties.box_format`.
- **`DetectorScoreSemantics`** (`Literal["class_prob", "objectness_times_class", "logit"]`): Matches `#/$defs/detectorOutput`.
- **`OcrScoreSemantics`** (`Literal["softmax_prob", "log_softmax", "logit"]`): Matches `#/$defs/ocrOutput`.
- **`OcrDecoding`** (`Literal["ctc_greedy"]`): Matches `#/$defs/ocrPostprocess.properties.decoding`.
- **`TensorDim`** (`int | None`): Positive integer (`>= 1`) for static dimensions, or `None` (serialized as JSON `null`) for dynamic dimensions (`#/$defs/tensorShape`).

---

## 2. Entities

### 2.1 `ExportRequest`
Represents a validated CLI invocation of `edgealpr-export export`.

| Field | Type | Constraints / Validation Rules |
| --- | --- | --- |
| `role` | `ModelRole` | Must be `"detector"` or `"ocr"`. |
| `weights_path` | `Path` | Must exist, be a regular readable file, and be non-empty (`size > 0`). |
| `out_dir` | `Path` | Must not be an existing regular file; parent must be writable if directory does not exist yet. |
| `config_path` | `Path \| None` | Optional JSON metadata sidecar; if provided, must exist and be valid JSON. |
| `samples_dir` | `Path \| None` | Optional directory of PNG/JPEG images for parity check; if provided, must exist and contain `>= 1` readable image. |
| `atol` | `float` | Must be finite and `>= 0.0` (default `1e-4` per Contract A `SPEC.md`). |
| `rtol` | `float` | Must be finite and `>= 0.0` (default `1e-3` per Contract A `SPEC.md`). |

### 2.2 `NormalizationSpec` (matches `#/$defs/normalization`)
Discriminated union of two mutually exclusive variants (`additionalProperties: false`):

- **`MeanStdNormalization`**:
  - `mean: tuple[float, ...]` — length `1..4`, all finite.
  - `std: tuple[float, ...]` — length equal to `len(mean)`, all strictly `> 0.0` and finite.
  - Semantics (Contract A `SPEC.md`): `(x / 255.0 - mean[c]) / std[c]`.
- **`ScaleNormalization`**:
  - `scale: float` — strictly `> 0.0` and finite.
  - Semantics (Contract A `SPEC.md`): `x * scale`.

### 2.3 `ResizePolicy` (matches `#/$defs/resizePolicy`)
Discriminated union of two mutually exclusive variants (`additionalProperties: false`):

- **`LetterboxResizePolicy`**:
  - `mode: Literal["letterbox"]`
  - `pad_value: int` — integer in `[0, 255]`.
- **`StretchResizePolicy`**:
  - `mode: Literal["stretch"]`

### 2.4 `InputTensorSpec` (matches `#/$defs/inputSpec`)
| Field | Type | Constraints |
| --- | --- | --- |
| `tensor_name` | `str` | Non-empty string (`minLength: 1`); matches ONNX graph input name. |
| `shape` | `tuple[TensorDim, ...]` | `1..8` dims; each dim is `None` or `int >= 1`; matches ONNX graph input shape. |
| `dtype` | `TensorDType` | `"float32"` for FP32 exports; matches ONNX graph input dtype. |
| `layout` | `TensorLayout` | `"NCHW"` or `"NHWC"`. |
| `color_order` | `ColorOrder` | `"RGB"` or `"BGR"`. |
| `normalization` | `NormalizationSpec` | Validated `MeanStdNormalization` or `ScaleNormalization`. |
| `resize_policy` | `ResizePolicy` | Validated `LetterboxResizePolicy` or `StretchResizePolicy`. |

### 2.5 `OutputTensorDescriptor` (matches `#/$defs/outputTensor`)
| Field | Type | Constraints |
| --- | --- | --- |
| `tensor_name` | `str` | Non-empty string matching ONNX graph output name. |
| `shape` | `tuple[TensorDim, ...]` | `1..8` dims; `None` for dynamic dims, `int >= 1` for static dims. |
| `dtype` | `TensorDType` | Matches ONNX graph output dtype. |

### 2.6 Role-Specific Output & Postprocess Specs

- **`DetectorOutputSemantics`** (matches `#/$defs/detectorOutput.properties.semantics`):
  - `box_format: BoxFormat` (`"xyxy"` or `"xywh"`)
  - `coords_normalized: bool`
  - `nms_applied: bool` (default `False` — NMS outside the graph)
  - `score_semantics: DetectorScoreSemantics` (`"class_prob"`, `"objectness_times_class"`, or `"logit"`)
- **`DetectorOutputSpec`**:
  - `tensors: tuple[OutputTensorDescriptor, ...]` (`minItems: 1`)
  - `semantics: DetectorOutputSemantics`
- **`DetectorPostprocessSpec`** (matches `#/$defs/detectorPostprocess`):
  - `conf_threshold: float` (`0.0 <= x <= 1.0`)
  - `nms_iou_threshold: float` (`0.0 <= x <= 1.0`)

- **`OcrOutputSemantics`** (matches `#/$defs/ocrOutput.properties.semantics`):
  - `score_semantics: OcrScoreSemantics` (`"softmax_prob"`, `"log_softmax"`, or `"logit"`)
- **`OcrOutputSpec`**:
  - `tensors: tuple[OutputTensorDescriptor, ...]` (`minItems: 1`)
  - `semantics: OcrOutputSemantics`
- **`OcrPostprocessSpec`** (matches `#/$defs/ocrPostprocess`):
  - `charset_file: str` — relative path matching `relativeFile` (emitted as `"charset.txt"` in `--out`).
  - `blank_token_index: int` — integer with `0 <= blank_token_index < len(charset)`.
  - `decoding: OcrDecoding` — `"ctc_greedy"`.

### 2.7 `ModelEntry` (matches `#/$defs/modelEntry` verbatim)
| Field | Type | Constraints |
| --- | --- | --- |
| `role` | `ModelRole` | `"detector"` or `"ocr"`. |
| `file` | `str` | Relative `.onnx` filename (`"detector.onnx"` or `"ocr.onnx"`), matches `relativeOnnxFile`. |
| `sha256` | `str` | Lowercase 64-char hex SHA-256 of the exported `.onnx` file. |
| `precision` | `Precision` | `"fp32"`. |
| `input` | `InputTensorSpec` | Complete input tensor spec. |
| `output` | `DetectorOutputSpec \| OcrOutputSpec` | Role-matched output spec. |
| `postprocess` | `DetectorPostprocessSpec \| OcrPostprocessSpec` | Role-matched postprocess spec. |

### 2.8 `ProvenanceRecord`
Captures deterministic export inputs (`FR-005`).

| Field | Type | Constraints |
| --- | --- | --- |
| `weights_sha256` | `str` | Lowercase 64-char hex SHA-256 of the input `--weights` file. |
| `source_git_hash` | `str \| None` | 7–40 lowercase hex git HEAD commit SHA, or `None` (`null`) when outside a git repo. |
| `git_dirty` | `bool \| None` | `True`/`False` when inside a git repo, or `None` (`null`) when outside a git repo. |
| `library_versions` | `dict[str, str]` | Sorted mapping of library name to exact runtime version (`python`, `torch`, `onnx`, `onnxruntime`, `numpy`, `pillow`, `typer`, `jsonschema`, `edgealpr_export`). |

### 2.9 `ParitySampleResult` & `ParityReport`
Captures post-export numerical parity verification results (`FR-010`, `FR-011`, `FR-012`).

- **`ParitySampleResult`**:
  - `sample_id: str`
  - `passed: bool`
  - `max_abs_diff: float`
  - `max_rel_diff: float`
  - `has_non_finite: bool`
  - `failure_reason: str | None`
- **`ParityReport`**:
  - `passed: bool` (`True` iff every sample passed and `num_samples >= 1`)
  - `num_samples: int` (`>= 1`)
  - `atol: float`
  - `rtol: float`
  - `max_abs_diff: float`
  - `max_rel_diff: float`
  - `sample_source: Literal["builtin", "user"]`
  - `samples: tuple[ParitySampleResult, ...]`

### 2.10 `DraftManifestFragment`
Top-level JSON document emitted as `manifest.fragment.json`.

| Field | Type | Constraints |
| --- | --- | --- |
| `contract_version` | `str` | `"0.1.0"` (semver matching Contract A). |
| `source_git_hash` | `str \| None` | Same value as `provenance.source_git_hash` (matches top-level Contract A field name when non-null). |
| `model` | `ModelEntry` | Validated directly against `contracts/model-package/manifest.schema.json#/$defs/modelEntry`. |
| `provenance` | `ProvenanceRecord` | Export input provenance. |
| `parity` | `dict[str, object]` | Deterministic parity summary (`passed`, `num_samples`, `sample_source`, `atol`, `rtol`, `max_abs_diff`, `max_rel_diff`). |

---

## 3. Export Lifecycle & State Transitions

```text
[CLI Invocation]
      │
      ▼
1. VALIDATE_INPUTS       ──(bad path / bad role / unwritable --out)──▶ FAIL (exit 2, no writes)
      │
      ▼
2. LOAD_CHECKPOINT       ──(empty / corrupt / unsupported / role mismatch / missing spec)──▶ FAIL (exit 1, no writes)
      │
      ▼
3. STAGE_EXPORT          (temp dir: deterministic seed, torch.onnx.export FP32, canonicalize, onnx.checker)
      │                  ──(export or onnx.checker error)──▶ CLEANUP TEMP + FAIL (exit 1)
      ▼
4. VERIFY_PARITY         (PyTorch CPU vs ONNX Runtime CPU on sample images; check finite + shape + dtype + atol/rtol)
      │                  ──(mismatch / NaN / Inf / bad sample)──▶ CLEANUP TEMP + FAIL (exit 1)
      ▼
5. BUILD_AND_VALIDATE    (compute SHA-256, collect provenance, emit charset.txt if OCR, build manifest.fragment.json,
      │                   validate modelEntry against Contract A 0.1.0 + fragment schema)
      │                  ──(schema or invariant failure)──▶ CLEANUP TEMP + FAIL (exit 1)
      ▼
6. COMMIT_TO_OUT_DIR     (create --out if needed, atomically move staged files into --out)
      │
      ▼
[SUCCESS (exit 0)]
```

**Invariant**: On any failure in Steps 1–5, temporary staging files are removed and `--out` is never left with partial or unvalidated artifacts (`FR-012`, `FR-015`, Constitution Principle II).

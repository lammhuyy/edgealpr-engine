# Phase 1 Data Model: INT8 Quantization & Accuracy Gating (`002-int8-quantization`)

**Feature**: `002-int8-quantization` | **Date**: 2026-11-28 | **Contract Baseline**: `contracts/model-package/manifest.schema.json` (`0.1.0`)

All domain objects are immutable frozen dataclasses (`@dataclass(frozen=True, slots=True)`) with strict `__post_init__` validation in `src/edgealpr_export/types.py`.

---

## 1. Updates to Shared Feature 001 Domain Types (`types.py`)

| Type | Change | Validation & Contract A `0.1.0` Alignment |
| --- | --- | --- |
| `Precision` | Extend from `Literal["fp32"]` to `Literal["fp32", "int8"]` | Matches `manifest.schema.json#/$defs/modelEntry.properties.precision` |
| `ModelEntry` | Add `calibration_dataset_hash: str \| None = None` | If `precision == "int8"`: `calibration_dataset_hash` MUST be a 64-char lowercase hex SHA-256. If `precision == "fp32"`: MUST be `None` (and omitted in `to_dict()`). Matches `allOf` rule in `manifest.schema.json#/$defs/modelEntry`. |

---

## 2. New Domain Entities (`types.py`)

### 2.1 `QuantizeRequest`
Validated CLI request for `edgealpr-export quantize`:
- `model_path: Path` — path to Feature 001 FP32 `.onnx` file (regular readable file).
- `fragment_path: Path` — path to Feature 001 `manifest.fragment.json` (defaults to `<model_path.parent>/manifest.fragment.json` if omitted).
- `calib_dir: Path` — directory of calibration images.
- `eval_dir: Path` — directory of held-out evaluation images and `labels.json`.
- `out_dir: Path` — output directory for quantized INT8 artifacts and report.
- `max_map_drop: float = 0.02` — finite float in `[0.0, 1.0]` (default 2 percentage points).
- `max_exact_match_drop: float = 0.03` — finite float in `[0.0, 1.0]` (default 3 percentage points).
- `latency_warmup: int = 5` — integer `>= 0`.
- `latency_runs: int = 30` — integer `>= 1`.

### 2.2 Dataset & Label Entities
- **`ImageFileRecord`**: `rel_path: str` (POSIX relative path), `abs_path: Path`, `sha256: str` (64-hex), `size_bytes: int` (`>= 1`).
- **`DetectorBox`**: `x1: float`, `y1: float`, `x2: float`, `y2: float`, `class_id: int = 0`, `score: float | None = None`. Validates finite coords, `x2 > x1`, `y2 > y1`, `class_id >= 0`, and if `score is not None`, `0.0 <= score <= 1.0`.
- **`DetectorEvalSample`**: `image: ImageFileRecord`, `boxes: tuple[DetectorBox, ...]`.
- **`OcrEvalSample`**: `image: ImageFileRecord`, `text: str`.
- **`DatasetProvenance`**:
  - `calib_images: tuple[ImageFileRecord, ...]` (non-empty, sorted canonically by `(sha256, rel_path)`).
  - `eval_images: tuple[ImageFileRecord, ...]` (non-empty, sorted canonically by `(sha256, rel_path)`).
  - `calibration_dataset_hash: str` (64-hex SHA-256 over sorted calibration file hashes).
  - `eval_dataset_hash: str` (64-hex SHA-256 over sorted `(image_sha256, canonical_label_json)` pairs).
  - `overlap_count: int = 0` (must be `0`).

### 2.3 Quantization Configuration & Artifact
- **`QuantizationConfig`**:
  - `format: Literal["QDQ"] = "QDQ"`
  - `per_channel: bool = True`
  - `activation_type: Literal["QInt8"] = "QInt8"`
  - `weight_type: Literal["QInt8"] = "QInt8"`
  - `activation_symmetric: bool = False`
  - `weight_symmetric: bool = True`
  - `reduce_range: bool = False`
  - `calibrate_method: Literal["MinMax"] = "MinMax"`
  - `op_types_to_quantize: tuple[str, ...]` (non-empty sorted tuple)
- **`QuantizedOnnxArtifact`**:
  - `onnx_path: Path`
  - `sha256: str`
  - `size_bytes: int`
  - `input_name: str`
  - `input_shape: tuple[TensorDim, ...]`
  - `input_dtype: TensorDType`
  - `output_tensors: tuple[OutputTensorDescriptor, ...]`

### 2.4 Metrics, Latency, Gate, Report, and Manifest Fragment
- **`DetectorAccuracyMetrics`**: `map_50: float` in `[0.0, 1.0]`. Serializes to `{"map_50": ...}` (Contract A `detectorMetrics`).
- **`OcrAccuracyMetrics`**: `plate_exact_match: float` in `[0.0, 1.0]`, `char_accuracy: float` in `[0.0, 1.0]`. Serializes to `{"plate_exact_match": ..., "char_accuracy": ...}` (Contract A `ocrMetrics`).
- **`LatencyStats`**: `mean_ms: float`, `median_ms: float`, `p95_ms: float`, `min_ms: float`, `warmup_runs: int`, `timed_runs: int`, `host_arch: str`, `provider: Literal["CPUExecutionProvider"]`, `intra_op_num_threads: int`.
- **`HostCpuLatencyComparison`**: `fp32: LatencyStats`, `int8: LatencyStats`, `speedup_ratio: float` (`fp32.median_ms / int8.median_ms`, finite `> 0.0`).
- **`ModelSizeComparison`**: `fp32_bytes: int`, `int8_bytes: int`, `size_ratio: float`, `reduction_percent: float`.
- **`AccuracyGateResult`**:
  - `role: ModelRole`
  - `metric_name: Literal["map_50", "plate_exact_match"]`
  - `fp32_value: float`
  - `int8_value: float`
  - `observed_drop: float` (`fp32_value - int8_value`)
  - `max_allowed_drop: float`
  - `passed: bool` (`observed_drop <= max_allowed_drop`)
- **`AccuracyReport`** (`accuracy-report.json`):
  - `contract_version: Literal["0.1.0"]`
  - `role: ModelRole`
  - `fp32_model_sha256: str`
  - `int8_model_sha256: str`
  - `calibration_dataset_hash: str`
  - `eval_dataset_hash: str`
  - `quantization_config: QuantizationConfig`
  - `fp32_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics`
  - `int8_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics`
  - `metric_deltas: dict[str, float]` (`{"map_50_drop": ...}` or `{"plate_exact_match_drop": ..., "char_accuracy_drop": ...}`)
  - `gate: AccuracyGateResult`
  - `releasable: bool` (`releasable == gate.passed`)
  - `model_size: ModelSizeComparison`
  - `host_cpu_latency: HostCpuLatencyComparison`
- **`Int8ManifestFragment`** (`manifest.int8.fragment.json` — emitted **only** when `gate.passed is True`):
  - `contract_version: Literal["0.1.0"]`
  - `source_git_hash: str | None`
  - `model: ModelEntry` (`precision="int8"`, `calibration_dataset_hash` set)
  - `eval_dataset_hash: str`
  - `metrics: dict[str, object]` (`{"fp32": ..., "int8": ...}` matching Contract A `detectorMetrics`/`ocrMetrics`)
  - `gate: AccuracyGateResult` (`passed=True`)
  - `releasable: Literal[True]`
  - `provenance: QuantizeProvenanceRecord` (`fp32_model_sha256`, `source_git_hash`, `git_dirty`, `library_versions`)

---

## 3. Lifecycle & State Transitions

```text
[CLI Inputs]
   │
   ▼  (1. Validate CLI paths, thresholds, output dir writability)
[Validated QuantizeRequest] ──fail──▶ Exit 2 (InputValidationError)
   │
   ▼  (2. Load & validate Feature 001 fragment + verify FP32 ONNX SHA-256 + OCR charset)
[LoadedFP32Artifact] ──fail──▶ Exit 1/2 (MetadataError / ManifestValidationError)
   │
   ▼  (3. Discover images, validate labels.json, compute SHA-256s, check disjointness)
[Disjoint DatasetProvenance] ──overlap──▶ Exit 3 (DatasetOverlapError, zero outputs)
   │
   ▼  (4. quant_pre_process -> deterministic static QDQ S8S8 per_channel -> canonicalize & check)
[Candidate QuantizedOnnxArtifact] ──fail──▶ Exit 1 (QuantizationError)
   │
   ▼  (5. Evaluate FP32 & INT8 on eval set + check NaN/Inf + benchmark host CPU latency)
[Evaluation & Latency Results] ──NaN/Inf/eval err──▶ Exit 1 (EvaluationError)
   │
   ▼  (6. Evaluate Accuracy Gate: fp32 - int8 <= max_allowed_drop)
   ├── PASS (releasable=True)
   │     └─▶ Validate INT8 fragment against Contract A 0.1.0 + schema
   │         └─▶ Atomic commit to --out: *.int8.onnx, accuracy-report.json, manifest.int8.fragment.json (and charset.txt for OCR)
   │             └─▶ Exit 0
   └── FAIL (releasable=False)
         └─▶ Remove any stale releasable *.int8.onnx / manifest.int8.fragment.json in --out
             └─▶ Write accuracy-report.json (releasable=false, gate.passed=false)
                 └─▶ Print failure summary to stderr & Exit 4 (AccuracyGateError)
```

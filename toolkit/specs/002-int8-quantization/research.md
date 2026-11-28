# Phase 0 Research: INT8 Quantization & Accuracy Gating (`002-int8-quantization`)

**Feature**: `002-int8-quantization` | **Date**: 2026-11-28 | **Target**: `toolkit/` (`edgealpr-export quantize`)

This document resolves every technical decision for static INT8 quantization, ARM64 CPU (Raspberry Pi 5) kernel compatibility, cross-process determinism, pure-NumPy evaluation metrics, content-based dataset hashing/disjointness, and host CPU latency benchmarking within the pinned `toolkit/pyproject.toml` dependency set.

---

## 1. Quantization Format: `QDQ` vs `QOperator` for ARM64 CPU in ONNX Runtime

- **Decision**: Use static post-training quantization via `onnxruntime.quantization.quantize_static` with `quant_format=QuantFormat.QDQ` preceded by `onnxruntime.quantization.shape_inference.quant_pre_process`, and `extra_options["UseQDQContribOps"] = False` (standard ONNX opset 17 `QuantizeLinear` / `DequantizeLinear` operators).
- **Rationale**:
  1. **Official ONNX Runtime Recommendation & ARM64 MLAS Fusion**: Since ONNX Runtime v1.11 (confirmed in installed `onnxruntime==1.22.0`), `QuantFormat.QDQ` is the default and recommended quantization format. At session initialization on CPU (`CPUExecutionProvider`), ORT's `QDQTransformer` graph optimizer matches `DequantizeLinear -> Op -> QuantizeLinear` subgraphs and fuses them into MLAS ARM64 quantized compute kernels (`QLinearConv`, `QLinearMatMul`, `QLinearAdd`, `QLinearGlobalAveragePool`, etc.) without leaving runtime quantize/dequantize overhead in the hot path.
  2. **Standard ONNX Operator Portability**: With `UseQDQContribOps=False`, the serialized `.int8.onnx` file uses only standard ONNX domain `ai.onnx` operators (`QuantizeLinear`, `DequantizeLinear`), avoiding `com.microsoft` contrib ops and vendor-specific nodes. It passes `onnx.checker.check_model(..., full_check=True)` and loads cleanly across standard ONNX Runtime builds on Raspberry Pi 5 (Linux aarch64) and x86_64 hosts.
  3. **Selective Precision Preservation on Detection Heads**: In `YoloxTiny` (`YOLOXHead`), `Conv` / `BatchNorm` / `ReLU` layers in the CSPDarknet backbone, PAFPN neck, and head convs quantize cleanly, while coordinate-decoding math (`Exp`, `Sigmoid`, anchor grid offsets) naturally stays in FP32 via surrounding `DequantizeLinear` boundaries—preventing catastrophic bounding-box regression drift that pure integer rewrites can introduce.
- **Alternatives Considered**:
  - `QuantFormat.QOperator` (direct rewrite into `QLinearConv` / `QLinearMatMul` / `MatMulInteger`): Rejected because ONNX Runtime treats `QOperator` as legacy for new graph optimizations, covers fewer fused operator patterns cleanly, and couples the serialized graph to ORT-specific `QLinear*` node wiring rather than portable standard QDQ boundaries.
  - Dynamic quantization (`quantize_dynamic`): Rejected because it does not statically quantize `Conv` activations, leaving vision CNN backbones in FP32 and missing ARM64 integer dot-product acceleration on Raspberry Pi 5.

---

## 2. Per-Channel Weights, Data Types (`S8S8` vs `U8S8`), Symmetry, and Range on Raspberry Pi 5

- **Decision**: Configure static QDQ quantization with:
  - `per_channel=True`
  - `activation_type=QuantType.QInt8`
  - `weight_type=QuantType.QInt8` (`S8S8`)
  - `reduce_range=False`
  - `extra_options={"ActivationSymmetric": False, "WeightSymmetric": True, "UseQDQContribOps": False, "QuantizeBias": True}`
- **Rationale**:
  1. **Per-Channel Weight Quantization (`per_channel=True`)**: Output-channel weight scales differ substantially across convolutional filters in both `YoloxTiny` (1x1/3x3 CSP bottlenecks and decoupled heads) and `LprNet` (`SmallBasicBlock` asymmetric `3x1` / `1x3` convs). Computing independent `(scale, zero_point)` along output-channel `axis=0` dramatically reduces quantization error—essential for staying well inside the `<= 2` percentage-point detector `mAP@0.5` drop and `<= 3` percentage-point OCR exact-match drop gates. On ARM64 CPU, MLAS applies per-channel scales once per output channel during post-accumulation `INT32 -> INT8` requantization outside the inner dot-product loop, incurring negligible (~1–2%) latency impact.
  2. **`S8S8` (`QInt8` activations + `QInt8` weights) for Broadcom BCM2712 (Cortex-A76, ARMv8.2-A)**: Raspberry Pi 5's Cortex-A76 implements ARMv8.2-A `ASIMDDP` (`SDOT` for signed×signed 8-bit dot products into `INT32`, `UDOT` for unsigned×unsigned) and does **not** have ARMv8.6-A `I8MM` (`USDOT`). `S8S8` maps directly onto native `SDOT` micro-kernels in ONNX Runtime MLAS without mixed-sign offset emulation, and aligns with `onnxruntime==1.22.0`'s own default in `quantize_static`.
  3. **Asymmetric Activations + Symmetric Weights**: Both `YoloxTiny` (`act="relu"`) and `LprNet` emit non-negative post-ReLU feature maps. `ActivationSymmetric=False` allows the `QInt8` activation zero-point to shift near `-128` so `[0, max]` spans all 256 levels instead of wasting half the dynamic range on negative numbers. `WeightSymmetric=True` keeps weight `zero_point=0`, eliminating runtime weight zero-point subtraction terms in MLAS GEMM/Conv inner loops.
  4. **`reduce_range=False`**: Unlike older pre-VNNI x86 AVX2 pipelines (which required 7-bit `reduce_range=True` to avoid 16-bit `VPMADDUBSW` overflow), ARMv8.2-A `SDOT` accumulates directly into 32-bit `INT32` registers, so full 8-bit `[-127, 127]` symmetric weights are overflow-free.
- **Alternatives Considered**:
  - `per_channel=False`: Rejected due to severe accuracy degradation on multi-scale detection and split-kernel OCR convs.
  - `U8S8` (`QUInt8` activations + `QInt8` weights): Rejected as primary default because Cortex-A76 lacks native mixed-sign `USDOT` (`i8mm`). (Retained only as an explicit documented research note if a future non-ReLU model ever exhibits anomalous `S8S8` calibration behavior.)
  - `ActivationSymmetric=True`: Rejected because symmetric activations waste 50% of quantization bins on ReLU networks and are only required for TensorRT (explicitly a non-goal).
  - `reduce_range=True`: Rejected because it sacrifices 1 bit of weight precision unnecessarily on ARM64 `SDOT`.

---

## 3. Calibration Pipeline & Cross-Process Determinism

- **Decision**:
  1. Run `onnxruntime.quantization.shape_inference.quant_pre_process(model_input, preprocessed_path, skip_optimization=False, skip_onnx_shape=False, skip_symbolic_shape=False)` in a staging directory prior to calibration (folding BatchNorm into Conv weights and inferring intermediate tensor shapes cleanly).
  2. Calibrate using `CalibrationMethod.MinMax` with a deterministic `CalibrationDataReader` yielding preprocessed `(1, C, H, W)` `float32` tensors from `edgealpr_export.parity.preprocess.preprocess_image` ordered strictly by `(image.sha256, image.rel_path)`.
  3. Pass an **explicit sorted** `op_types_to_quantize = sorted(QDQRegistry.keys())` list to `quantize_static` (filtering to standard QDQ ops).
  4. Pin `calibration_providers=["CPUExecutionProvider"]`, set `random.seed(0)` and `np.random.seed(0)` before quantization, and canonicalize the quantized `onnx.ModelProto` afterwards: sort `graph.initializer` by `name`, sort `graph.value_info` by `name`, clear `metadata_props`, set `producer_name="edgealpr-export"`, `producer_version=__version__`, `doc_string=""`, verify via `onnx.checker.check_model(model_proto, full_check=True)`, and verify CPU inference loading via `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])`.
- **Rationale**:
  - **Critical Determinism Pitfall Found in `onnxruntime==1.22.0`**: Inspecting installed `onnxruntime/quantization/quantize.py:172-175` revealed that when `op_types_to_quantize` is `None` or empty, ORT executes `op_types_to_quantize = list(set(q_linear_ops + qdq_ops))`, whose iteration order depends on Python's randomized `PYTHONHASHSEED`. Passing an explicitly sorted `op_types_to_quantize` list eliminates this hidden cross-process non-determinism.
  - Sorting calibration samples by `(sha256, rel_path)` ensures calibration ranges are invariant to directory traversal order and parent path changes.
  - `CalibrationMethod.MinMax` computes exact `(min, max)` bounds with zero stochastic sampling or histogram binning edge cases across small calibration sets.
  - Canonicalizing `ModelProto` fields guarantees identical `.int8.onnx` SHA-256 hashes across repeated runs and processes.
- **Alternatives Considered**:
  - Leaving `op_types_to_quantize=None`: Rejected due to `list(set(...))` `PYTHONHASHSEED` non-determinism in ORT 1.22.0.
  - `CalibrationMethod.Entropy` / `Percentile`: Rejected as default because histogram-based KL calibration is slower and less stable on small edge calibration sets; can be added as an optional flag later if ever needed without changing the contract.

---

## 4. Pure-NumPy Detector `mAP@0.5` and OCR Accuracy Metrics

- **Decision**: Implement small, self-contained, pure-NumPy, thoroughly unit-tested evaluation functions in `edgealpr_export/evaluate/metrics.py`:
  - **Detector postprocessing & `mAP@0.5`**:
    - `decode_detector_outputs(raw_outputs, output_spec, postprocess_spec, image_size_hw, input_spec)` — maps raw ONNX outputs according to `DetectorOutputSpec.semantics` (`box_format`, `coords_normalized`, `nms_applied`, `score_semantics`) and applies deterministic `nms_xyxy` when `nms_applied=False` using `conf_threshold` and `nms_iou_threshold` from the manifest fragment. When `letterbox` resize was used, unscales/unpads predicted boxes from network input coordinates back into original image pixel coordinates `(x1, y1, x2, y2)` matching ground-truth boxes.
    - `compute_iou_matrix(boxes_a, boxes_b)` — vectorized `(N, 4) x (M, 4) -> (N, M)` `xyxy` IoU matrix in `float64`.
    - `nms_xyxy(boxes, scores, iou_threshold)` — deterministic greedy NMS sorting by `(-score, original_index)`.
    - `compute_average_precision(recalls, precisions)` — VOC 2010+ / COCO all-point precision-envelope interpolation (`mpre = np.maximum.accumulate(mpre[::-1])[::-1]`, integrating area under the monotonically non-increasing curve).
    - `compute_map50(predictions_by_image, ground_truths_by_image, iou_threshold=0.5)` — per-class greedy IoU matching sorted deterministically by `(-score, image_id, pred_index)`, computing AP@0.5 for each class present in ground truths (returning `1.0` only when both GT and predictions are empty, `0.0` when GT > 0 and predictions == 0, and raising/handling cleanly when GT == 0 across the entire dataset during pre-eval validation).
  - **OCR decoding & metrics**:
    - `decode_ctc_greedy(logits, charset, blank_token_index)` — collapses consecutive duplicate token indices and strips `blank_token_index` over `argmax(axis=-1)` (works identically for `logit`, `log_softmax`, and `softmax_prob`).
    - `compute_edit_distance(predicted, target)` — exact Levenshtein distance using O(min(m, n)) space two-row dynamic programming.
    - `compute_ocr_metrics(predictions, targets)` — returns `(plate_exact_match, char_accuracy)` on `[0.0, 1.0]`:
      - `plate_exact_match = sum(p == t for p, t in zip(...)) / len(targets)`
      - `total_edits = sum(compute_edit_distance(p, t) for p, t in zip(...))`
      - `total_chars = sum(len(t) for t in targets)`
      - `char_accuracy = max(0.0, 1.0 - (total_edits / total_chars))` (clamped at `0.0` when edits exceed target length).
- **Rationale**: Pure NumPy requires zero new dependencies (Principle VIII), avoids heavy C-extension metric packages (`pycocotools`, `torchmetrics`, `editdistance`), executes in milliseconds, and maps 1:1 to Contract A `0.1.0` `detectorMetrics` (`map_50`) and `ocrMetrics` (`plate_exact_match`, `char_accuracy`).
- **Alternatives Considered**: `pycocotools` (heavy external dependency for a single IoU=0.5 metric), `editdistance`/`rapidfuzz` (unnecessary third-party dependency for a 15-line exact DP helper).

---

## 5. Content-Based Dataset Hashing, Overlap Detection, and Evaluation Labels

- **Decision**:
  1. **Recursive Image Discovery**: Discover image files recursively under `--calib-dir` and `--eval-dir` by case-insensitive suffix (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`), ignoring non-image label/metadata files (`labels.json` in `--eval-dir`), and verifying every image opens and decodes cleanly with Pillow (`Image.verify()` / `load()`). Reject non-empty check failures (0 images) or unreadable/corrupt images before quantization.
  2. **Per-File Hash Disjointness Check**: Compute raw-byte `SHA-256` for every calibration image and every evaluation image. Compute `overlap = set(calib_by_hash) & set(eval_by_hash)`. If non-empty, raise `DatasetOverlapError` (exit code `3`) listing every overlapping hash and its relative paths in both directories—before any quantization or evaluation starts.
  3. **Deterministic Dataset Hashes**:
     - `calibration_dataset_hash`: `SHA-256` of `"\n".join(sorted(img.sha256 for img in calib_images)) + "\n"` encoded as UTF-8. Independent of filenames, subdirectories, OS traversal order, and mount paths.
     - `eval_dataset_hash`: `SHA-256` of sorted canonical records `f"{img.sha256}\t{canonical_label_json}"` joined by `"\n"` (`+ "\n"`) encoded as UTF-8, where `canonical_label_json = json.dumps(normalized_label, sort_keys=True, separators=(",", ":"))`. Sensitive to every image byte and every label value, invariant to directory relocation and JSON formatting.
  4. **Evaluation Labels Format (`labels.json`)**: Require `--eval-dir/labels.json` validated via `jsonschema` with `version: "1.0"`, `role: "detector" | "ocr"`, and `samples` mapping relative POSIX image paths (matching 100% of discovered evaluation images—no missing or orphaned entries):
     - Detector sample: `{"boxes": [{"x1": float, "y1": float, "x2": float, "y2": float, "class_id": int (default 0)}...]}` with finite coordinates, `x2 > x1`, `y2 > y1`, and at least one non-empty ground-truth box across the evaluation dataset so `mAP@0.5` is well-defined.
     - OCR sample: `{"text": str}` where every character/token is a member of `charset` (excluding the blank token) and at least one non-empty target character exists across the evaluation dataset.
- **Rationale**: Guarantees 100% detection of renamed/relocated duplicates (`FR-003`, `FR-004`), deterministic dataset hashes across directory moves (`FR-005`, `SC-003`), and unambiguous single-file label validation for both roles.
- **Alternatives Considered**: Filename-based overlap detection (fails on renamed copies); YOLO per-image `.txt` or COCO JSON splits (more complex, ambiguous across OCR vs detector, and leaks absolute/filename order into hashing).

---

## 6. Host CPU Latency Measurement & Deterministic Manifest Separation

- **Decision**: Benchmark FP32 and INT8 inference latency on host CPU via `onnxruntime.InferenceSession(..., providers=["CPUExecutionProvider"])` with fixed `intra_op_num_threads=1`, `inter_op_num_threads=1`, `ORT_SEQUENTIAL`, `ORT_ENABLE_ALL`, executing `warmup_runs` (default `5`) followed by `timed_runs` (default `30`) timed with `time.perf_counter_ns()` on identical concrete input tensors. Record `mean_ms`, `median_ms`, `p95_ms`, `min_ms`, `warmup_runs`, `timed_runs`, `host_arch`, `provider`, `intra_op_num_threads`, and `speedup_ratio` in `accuracy-report.json` **only**, and exclude latency fields and wall-clock timestamps from `manifest.int8.fragment.json`.
- **Rationale**: Single-threaded ORT benchmarking keeps host measurements stable and directly comparable FP32-vs-INT8 under identical thread budgets, while keeping latency out of `manifest.int8.fragment.json` preserves Constitution Principle I (byte-identical manifest metadata across repeated runs).
- **Alternatives Considered**: Including `host_cpu_latency` inside `manifest.int8.fragment.json` (violates Principle I byte-identical manifest determinism).

---

## 7. Pinned Dependency Matrix & Principle VIII Check

**Zero new third-party dependencies** are added for Feature `002-int8-quantization`. Every capability reuses the exact pinned dependencies already justified in Feature `001-onnx-export` (`toolkit/pyproject.toml`):

| Dependency | Pinned Version | Role in Feature `002-int8-quantization` |
| --- | --- | --- |
| `onnx` | `1.18.0` | Canonicalizing quantized `ModelProto`, verifying `QuantizeLinear`/`DequantizeLinear` ops, `onnx.checker.check_model` |
| `onnxruntime` | `1.22.0` | `quant_pre_process`, `quantize_static` (`QuantFormat.QDQ`, `CalibrationDataReader`), CPU EP evaluation & latency benchmarking |
| `numpy` | `2.2.6` | Vectorized IoU, NMS, all-point AP@0.5, CTC greedy decoding, Levenshtein edit distance, latency percentiles |
| `pillow` | `11.2.1` | Decoding/verifying calibration and evaluation images for preprocessing |
| `typer` | `0.16.0` | Extending `edgealpr-export` CLI with the `quantize` subcommand |
| `jsonschema` | `4.24.0` | Validating input Feature 001 fragment, `labels.json`, `accuracy-report.json`, and `manifest.int8.fragment.json` against Contract A `0.1.0` |
| `torch` | `2.7.1` | Already pinned for Feature `001-onnx-export` (`export` command & test checkpoint fixtures) |

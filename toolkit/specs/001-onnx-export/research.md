# Phase 0 Research: ONNX Export Capability (`001-onnx-export`)

**Date**: 2026-11-28 | **Branch**: `001-onnx-export` | **Contract Target**: `contracts/model-package/` (`0.1.0`)

This document resolves all technical unknowns for the FP32 ONNX export capability targeting downstream ARM64 CPU deployment (Raspberry Pi 5 via ONNX Runtime) and NVIDIA RTX 5000 deployment (TensorRT), while honoring all eight principles of the `edgealpr-toolkit` constitution.

---

## 1. License-Plate Detector Architecture (YOLO-Family)

- **Decision**: **YOLOX-Tiny (pure-PyTorch CSPDarknet + PAFPN + Anchor-Free Decoupled Head, `act="relu"` edge profile, Apache-2.0)** with **NMS strictly outside the ONNX graph** (`nms_applied: false`).
- **Rationale**:
  1. **ARM64 & TensorRT INT8 Friendliness**:
     - YOLOX-Tiny (~5.06M parameters, 6.45 GFLOPs at `416×416`) is a pure-CNN architecture (`Conv2d + BatchNorm2d + ReLU/SiLU + MaxPool2d + Resize/Upsample + Concat`) with **zero self-attention / transformer blocks**. Self-attention (`MatMul + Softmax`) and `LayerNorm` introduce activation outliers that frequently degrade under static Post-Training Quantization (PTQ) on ARM64 NEON (ONNX Runtime MLAS/KleidiAI) and TensorRT INT8.
     - YOLOX natively supports ReLU activations (`act="relu"`). Unlike SiLU (`x * sigmoid(x)`), which decomposes into `Sigmoid + Mul` and suffers quantization clipping/scale distortion under static INT8 PTQ, ReLU has an exact zero lower bound and fuses cleanly into `Conv+Bias+ReLU` kernels on both ARM64 ONNX Runtime QDQ/QLinearConv and TensorRT INT8.
     - Its anchor-free **decoupled head** separates bounding-box regression (`xywh`) from objectness and class confidence branches, preventing high-range pixel coordinate values from corrupting quantization scale factors for confidence scores during future INT8 calibration.
  2. **NMS Handling (Outside the Graph)**:
     - Keeping NMS outside the ONNX graph (`output.semantics.nms_applied = false`) exports a fixed-shape dense prediction tensor (e.g., `[1, 3549, 6]` at `416×416` or `[1, 8400, 6]` at `640×640`, `box_format = "xywh"`, `coords_normalized = false`, `score_semantics = "objectness_times_class"`).
     - Embedding ONNX `NonMaxSuppression` inside the graph produces dynamic-count output tensors that break static memory planning in TensorRT, require vendor-specific plugins (`EfficientNMS_TRT`) that violate the ONNX-only rule in Contract A `0.1.0`, and fall back to slow scalar loops on ARM64 CPU runtimes.
     - Running NMS in the C++17 engine using `postprocess.conf_threshold` and `postprocess.nms_iou_threshold` from `manifest.json` keeps the exported ONNX graph 100% portable between Raspberry Pi 5 (ONNX Runtime) and RTX 5000 (TensorRT).
  3. **Simplicity & Licensing (Constitution Principle VIII)**:
     - YOLOX is Apache-2.0 licensed (permissive for embedded commercial distribution).
     - The compact CSPDarknet + PAFPN + YOLOXHead topology can be implemented cleanly as a standalone `torch.nn.Module` (~250 lines of strict-typed PyTorch), requiring **zero** heavy external training frameworks (`ultralytics`, `mmdet`, `opencv-python`).
- **Alternatives Considered**:
  - **YOLOv8n (Ultralytics, AGPL-3.0)**: 3.2M params, pure CNN C2f + DFL head, `nms_applied: false` by default (`[1, 5, 8400]`, `score_semantics: "class_prob"`). Rejected as the primary architecture because (a) AGPL-3.0 imposes strict copyleft obligations on embedded distribution, (b) pulling in `ultralytics` violates Constitution Principle VIII (Simplicity) with a large transitive dependency tree, and (c) SiLU activations throughout require more careful INT8 calibration/QAT than ReLU-native CNNs.
  - **YOLO11n (Ultralytics, AGPL-3.0)**: 2.6M params with C3k2 and C2PSA spatial self-attention. Rejected because C2PSA introduces multi-head attention (`MatMul + Softmax`) which is less resilient to static INT8 PTQ on ARM64 CPU/TensorRT, alongside AGPL-3.0 licensing and framework weight.
  - **YOLOv6-N v3.0 (Meituan, GPL-3.0)**: 4.7M params with RepVGG `Conv+ReLU` backbone (very strong INT8 performance). Rejected due to GPL-3.0 copyleft licensing and structural re-parameterization checkpoint complexity.
  - **YOLOv10n (THU-MIG, AGPL-3.0)**: NMS-free dual-label assignment with PSA self-attention. Rejected because it embeds `TopK`/selection ops and self-attention inside the graph and carries AGPL-3.0 licensing.

---

## 2. CTC-Based Plate OCR Architecture

- **Decision**: **LPRNet (Pure-CNN CTC License Plate Recognition Network, STN-free edge variant, Apache-2.0/MIT PyTorch)** emitting sequence-major logits `[null, T, num_classes]` (`[N, 18, C]`) with explicit `charset.txt` and `blank_token_index`.
- **Rationale**:
  1. **ARM64 & TensorRT INT8 Friendliness**:
     - LPRNet (~0.45M parameters, ~1.8 MB FP32, <0.5 MB INT8) consists exclusively of standard 2D convolutions (`1×1`, `1×3`, `3×1`, `3×3`), `BatchNorm2d`, `ReLU`, `MaxPool2d`, `AvgPool2d`, `Concat`, and a final `Transpose` into `[N, T, C]`.
     - Every operator has first-class INT8 QDQ / QLinear support in ONNX Runtime ARM64 (Raspberry Pi 5 NEON/MLAS) and full Conv+BN+ReLU fusion in TensorRT (RTX 5000).
     - **No RNN / LSTM / GRU layers**: Recurrent layers lack fast ARM64 NEON INT8 kernels and suffer severe accuracy loss under static INT8 PTQ.
     - **No Transformer / Self-Attention / LayerNorm layers**: Avoids non-linear Softmax/LayerNorm quantization bottlenecks.
     - **No Spatial Transformer Network (`GridSample`)**: Omitting optional STN `GridSample` ops ensures clean opset 17 ONNX export with zero unsupported-op fallbacks on ARM64 ORT or TensorRT.
  2. **Contract A `0.1.0` & CTC Alignment**:
     - Default input contract: `tensor_name: "plate_crop"`, `shape: [null, 3, 24, 94]` (dynamic batch dimension encoded as `null`), `dtype: "float32"`, `layout: "NCHW"`, `color_order: "RGB"`, `normalization: {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]}`, `resize_policy: {"mode": "stretch"}`.
     - Output wrapper transposes LPRNet's raw `[N, C, T]` logits to `[N, T, C]` (`shape: [null, 18, C]`), matching Contract A `manifest.example.json`'s canonical `[N, T, C]` CTC layout, with `output.semantics.score_semantics = "logit"`, `postprocess.decoding = "ctc_greedy"`, `postprocess.charset_file = "charset.txt"`, and explicit `postprocess.blank_token_index` (configured from checkpoint metadata, e.g., `0` or `len(charset) - 1`).
  3. **Simplicity (Constitution Principle VIII)**:
     - Pure PyTorch `torch.nn.Module` (~120 lines), zero external OCR frameworks (`paddleocr`, `easyocr`, `timm`).
- **Alternatives Considered**:
  - **CRNN (VGG/MobileNetV3 + BiLSTM + CTC)**: Rejected because BiLSTM cells degrade sharply under static INT8 PTQ (often requiring mixed FP16/FP32 fallback), execute poorly in INT8 on ARM64 CPUs, and introduce fragile dynamic-axis ONNX graph structures.
  - **SVTR-LCNet (PaddleOCR PP-OCRv3/v4 Mobile)**: Rejected because it originates in PaddlePaddle (requiring cross-framework weight conversion), introduces MHSA/LayerNorm attention blocks that increase INT8 PTQ sensitivity, and adds unnecessary complexity for cropped license plates.
  - **FastPlateOCR / CCT-S (Fixed-Slot Head)**: Rejected because it is not CTC-based and does not satisfy the spec/Contract A requirement for `decoding: "ctc_greedy"` and `blank_token_index`.

---

## 3. Deterministic FP32 ONNX Export Strategy

- **Decision**: Use PyTorch's deterministic TorchScript ONNX exporter (`torch.onnx.export(..., dynamo=False, opset_version=17, do_constant_folding=True, export_params=True)`) under fixed seeds and single-threaded CPU execution, followed by ONNX model validation (`onnx.checker.check_model`) and canonical protobuf serialization.
- **Rationale**:
  - Pinning `dynamo=False` on `torch==2.7.1` avoids the optional `onnxscript` dependency and produces deterministic, compact opset 17 graphs supported universally by both ONNX Runtime `1.22.0` (Raspberry Pi 5) and TensorRT (RTX 5000).
  - Setting `random.seed(0)`, `np.random.seed(0)`, `torch.manual_seed(0)`, `torch.use_deterministic_algorithms(True)`, and `torch.set_num_threads(1)` eliminates non-deterministic dummy-tensor tracing and floating-point reduction order variance.
  - Canonicalizing the exported `onnx.ModelProto` (`producer_name = "edgealpr-export"`, deterministic `producer_version` from package version, fixed `ir_version`, cleared non-deterministic metadata fields) guarantees identical SHA-256 hashes across repeated runs on the same host environment (`FR-004`, `SC-003`).
  - Serializing `manifest.fragment.json` with `json.dumps(..., indent=2, sort_keys=True) + "\n"` and omitting wall-clock timestamps ensures 100% byte-identical draft manifest fragments across repeated runs (`FR-009`, Constitution Principle I).
- **Alternatives Considered**:
  - **`torch.onnx.export(..., dynamo=True)`**: Requires adding `onnxscript` (extra dependency) and emits higher-opset/decomposed graphs that can vary across minor PyTorch builds and complicate TensorRT/ORT INT8 fusion.
  - **External ONNX simplifiers (`onnxsim` / `onnx-simplifier`)**: Adds C++/native dependency with intermittent Python 3.11+ wheel/ABI breakage; unnecessary when exporting clean pure-PyTorch modules with `do_constant_folding=True`.

---

## 4. Post-Export Numerical Parity Verification

- **Decision**: Run both the loaded PyTorch `nn.Module` (CPU, `model.eval()`, `torch.no_grad()`) and `onnxruntime.InferenceSession` (`providers=["CPUExecutionProvider"]`, single-threaded deterministic `SessionOptions`) over deterministic preprocessed FP32 sample images, asserting Contract A `SPEC.md` Section 4 FP32 tolerances (`atol=1e-4`, `rtol=1e-3`, zero `NaN`/`Inf`, exact shape & dtype match).
- **Rationale**:
  - Directly reuses the exact tolerance formula and default FP32 thresholds from `contracts/model-package/SPEC.md` Section 4:
    `|actual - expected| <= atol + rtol * |expected|` for every element, with `atol=1e-4` and `rtol=1e-3`.
  - Uses deterministic built-in synthetic sample images (3 role-appropriate test images generated from fixed seeds/patterns — e.g., high-contrast plate-like rectangles/text strokes, edge/corner patterns, and uniform/empty scenes to cover the zero-detection edge case) when `--samples` is omitted, while supporting `--samples <dir>` for user-provided PNG/JPEG images.
  - Preprocessing applies the exact `input.color_order`, `input.resize_policy` (`letterbox` with `pad_value` or `stretch`), `input.normalization` (`scale` or `mean`/`std` per Contract A `SPEC.md` Section 2.3), and `input.layout` (`NCHW`/`NHWC`) declared in the manifest spec—exercising the manifest contract itself during parity verification.
  - Staging all outputs inside a temporary directory and moving finalized files into `--out` **only after** `onnx.checker`, parity verification, and schema validation all pass enforces `FR-012`, `FR-015`, and Constitution Principle II (Validate Before Emit).
- **Alternatives Considered**:
  - **Random Gaussian tensor inputs only**: Does not exercise image decoding, `color_order`, `resize_policy`, or `normalization` preprocessing paths, and would deviate from the spec requirement ("on a few sample images").
  - **Writing directly to `--out` then deleting on failure**: Risky if `--out` already existed or process crashes mid-export; staging in a sibling/temp directory and committing atomically on success is safer.

---

## 5. Draft Manifest Fragment Alignment with Model-Package Contract `0.1.0`

- **Decision**: Emit `manifest.fragment.json` containing a top-level `model` object that conforms **1-to-1** with `contracts/model-package/manifest.schema.json#/$defs/modelEntry` (validated at export time using `jsonschema` Draft 2020-12), alongside top-level `contract_version: "0.1.0"`, `source_git_hash`, `provenance`, and `parity`. For `ocr` exports, also emit `charset.txt` (UTF-8, one token per line, 0-based index matching `blank_token_index`).
- **Rationale**:
  - `contracts/model-package/manifest.schema.json` enforces `"additionalProperties": false` on `modelEntry`, `inputSpec`, `detectorOutput`, `ocrOutput`, `detectorPostprocess`, and `ocrPostprocess`.
  - Wrapping the exact `modelEntry` under `fragment["model"]` keeps `fragment["model"]` 100% schema-valid with zero extra keys, so the future `package` subcommand can splice `fragment["model"]` verbatim into `manifest.json["models"]`, while `fragment["provenance"]` cleanly stores the export-specific inputs (`weights_sha256`, `library_versions`, `source_git_hash`, `git_dirty`) required by `FR-005`.
  - Validating `fragment["model"]` against the monorepo's `manifest.schema.json#/$defs/modelEntry` (and full `fragment` against `draft-manifest-fragment.schema.json`) before committing to `--out` guarantees zero contract drift (`Constitution Principle II` & `Principle V`).
- **Alternatives Considered**:
  - **Flattening provenance fields directly into `modelEntry`**: Would violate `"additionalProperties": false` in `contracts/model-package/manifest.schema.json`, forcing downstream packaging to strip unknown fields manually and risking drift.
  - **Emitting a partial `manifest.json` with dummy `metrics` / dummy second role**: Violates Constitution Principle II (never emit invalid/placeholder manifests) and Principle III (never fabricate evaluation metrics).

---

## 6. Checkpoint Format & Strict Metadata Validation

- **Decision**: Support self-describing PyTorch checkpoint dictionaries (`torch.load(..., map_location="cpu", weights_only=True)`) containing:
  - `role`: `"detector"` | `"ocr"` (verified against `--role`; mismatch fails immediately with a clear role-mismatch error, `FR-014`)
  - `arch`: `"yolox_tiny"` (for `detector`) or `"lprnet"` (for `ocr`)
  - `arch_config`: architecture hyperparameters (e.g., `num_classes`, `act`, `input_height`, `input_width`, `charset`, `blank_token_index`)
  - `spec`: complete preprocessing/postprocessing metadata (`input`, `output_semantics`, `postprocess`) required to populate `modelEntry` without guessing (`FR-008`)
  - `state_dict`: `dict[str, torch.Tensor]` loaded with `strict=True`
  - Optional `--config <path>` JSON override/sidecar for raw `state_dict`-only checkpoints whose metadata is supplied explicitly alongside the weights file (still rejecting any checkpoint where required spec fields remain missing — zero silent guessing!).
- **Rationale**:
  - Using `weights_only=True` avoids arbitrary pickle code execution when loading untrusted/corrupted weight files.
  - Requiring explicit `role`, `arch`, and `spec` fields (either embedded in the checkpoint envelope or via an explicit `--config` JSON file) guarantees `FR-008` (never silently guess `color_order`, `normalization`, `resize_policy`, `box_format`, `nms_applied`, `charset`, or `blank_token_index`) and `FR-014` (clear errors for empty, corrupted, unsupported, or role-mismatched weights).
- **Alternatives Considered**:
  - **Silently assuming default preprocessing/charset for any raw `.pth` file**: Violates `FR-008` and Constitution Principle V ("Preprocessing and postprocessing assumptions MUST NOT be implied or hardcoded elsewhere").

---

## 7. Pinned Dependency Matrix & Principle VIII Justifications

All versions verified against official GitHub release tags and compatible with Python 3.11+ (`requires-python = ">=3.11,<3.14"` for prebuilt `torch`/`onnxruntime` wheel coverage; `pyproject.toml` pins exact versions per Constitution Principle I):

| Package | Pinned Version | Category | One-Line Justification (Constitution Principle VIII) |
| --- | --- | --- | --- |
| `torch` | `2.7.1` | Core (Principle VIII) | Standard PyTorch module loading and deterministic `torch.onnx.export` API. |
| `onnx` | `1.18.0` | Core (Principle VIII) | Standard ONNX graph validation (`onnx.checker`) and canonical protobuf serialization. |
| `onnxruntime` | `1.22.0` | Core (Principle VIII) | Standard ONNX Runtime CPU inference for post-export numerical parity verification. |
| `numpy` | `2.2.6` | Core (Principle VIII) | Standard array preprocessing and element-wise numerical parity comparison. |
| `typer` | `0.16.0` | Runtime (Added) | Type-annotated CLI entry point (`edgealpr-export export`) with strict option validation. |
| `pillow` | `11.2.1` | Runtime (Added) | Lightweight image loading and deterministic resizing (`letterbox`/`stretch`) for parity samples without OpenCV. |
| `jsonschema` | `4.24.0` | Runtime (Added) | Draft 2020-12 schema validation of emitted fragments against Contract A `0.1.0` (matches `validate_manifest.py`). |
| `pytest` | `8.4.0` | Dev (Principle VI) | Unit, contract, determinism, and end-to-end integration test runner. |
| `ruff` | `0.12.0` | Dev (Principle VI) | Linting (`ruff check`) and formatting (`ruff format --check`) gate. |
| `mypy` | `1.15.0` | Dev (Principle VI) | Strict static type checking (`mypy --strict`) gate. |
| `types-jsonschema` | `4.23.0.20241208` | Dev (Principle VI) | Type stubs enabling `mypy --strict` checks over `jsonschema` validation calls. |

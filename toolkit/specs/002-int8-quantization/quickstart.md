# Quickstart Validation Guide: INT8 Quantization & Accuracy Gating

**Feature**: `002-int8-quantization` | **CLI**: `edgealpr-export quantize`

## 1. Prerequisites

1. Activate the toolkit virtual environment under `toolkit/`:
   ```bash
   cd /home/fablabnnlh/edgealpr-engine/toolkit
   source .venv/bin/activate
   ```
2. Export FP32 ONNX artifacts from Feature `001-onnx-export` (producing `detector.onnx` + `manifest.fragment.json`, and `ocr.onnx` + `charset.txt` + `manifest.fragment.json`).
3. Prepare strictly disjoint calibration (`--calib-dir`) and held-out labeled evaluation (`--eval-dir`, containing images + `labels.json` per [eval-dataset-contract.md](contracts/eval-dataset-contract.md)) directories.

## 2. Quantize Detector Model (FP32 -> INT8)

```bash
edgealpr-export quantize \
  --model out/detector/detector.onnx \
  --fragment out/detector/manifest.fragment.json \
  --calib-dir data/detector_calib \
  --eval-dir data/detector_eval \
  --out out/detector_int8
```
Expected outcome (exit code `0`):
- Emits `out/detector_int8/detector.int8.onnx`, `out/detector_int8/accuracy-report.json` (`releasable: true`, `gate.passed: true`), and `out/detector_int8/manifest.int8.fragment.json` (`model.precision: "int8"`, `calibration_dataset_hash`, `eval_dataset_hash`, `metrics.fp32.map_50`, `metrics.int8.map_50`).

## 3. Quantize OCR Model (FP32 -> INT8)

```bash
edgealpr-export quantize \
  --model out/ocr/ocr.onnx \
  --fragment out/ocr/manifest.fragment.json \
  --calib-dir data/ocr_calib \
  --eval-dir data/ocr_eval \
  --out out/ocr_int8
```
Expected outcome (exit code `0`):
- Emits `out/ocr_int8/ocr.int8.onnx`, `out/ocr_int8/charset.txt`, `out/ocr_int8/accuracy-report.json` (`releasable: true`), and `out/ocr_int8/manifest.int8.fragment.json` (`plate_exact_match`, `char_accuracy` for both FP32 and INT8).

## 4. Disjointness Check Verification (Expected Exit Code `3`)

Copy and rename any calibration image into the held-out evaluation directory (and add its entry to `labels.json`):
```bash
edgealpr-export quantize \
  --model out/detector/detector.onnx \
  --calib-dir data/detector_calib \
  --eval-dir data/detector_eval_overlapping \
  --out out/overlap_check
```
Expected outcome: fails immediately with exit code `3` before quantization or evaluation begins, naming the overlapping SHA-256 and paths, with no files written to `out/overlap_check`.

## 5. Accuracy Gate Failure Verification (Expected Exit Code `4`)

Pass a strict threshold that the quantized model exceeds (or a degraded quantization threshold):
```bash
edgealpr-export quantize \
  --model out/detector/detector.onnx \
  --calib-dir data/detector_calib \
  --eval-dir data/detector_eval \
  --out out/gate_fail \
  --max-map-drop 0.0
```
Expected outcome (when `observed_drop > max_allowed_drop`): exits with code `4`, writes `out/gate_fail/accuracy-report.json` with `releasable: false` and `gate.passed: false`, and leaves no releasable `*.int8.onnx` or `manifest.int8.fragment.json` in `out/gate_fail`.

## 6. Determinism & Quality Gates

Run quantization twice into separate output directories (`out/run1`, `out/run2`) with identical inputs and verify:
```bash
sha256sum out/run1/detector.int8.onnx out/run2/detector.int8.onnx
cmp -s out/run1/manifest.int8.fragment.json out/run2/manifest.int8.fragment.json
```
Run full code & test quality gates:
```bash
cd /home/fablabnnlh/edgealpr-engine/toolkit
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy --strict src
.venv/bin/pytest
```

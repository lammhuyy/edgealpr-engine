# Quickstart Validation Guide: Packaging, Validation & Golden Test Fixture

**Feature**: `003-packaging-validation` | **CLI**: `edgealpr-export {package,validate,golden}`

## 1. Prerequisites

1. Activate the toolkit virtual environment under `toolkit/`:
   ```bash
   cd /home/fablabnnlh/edgealpr-engine/toolkit
   source .venv/bin/activate
   ```
2. Have exported FP32 artifacts (`001-onnx-export`) and quantized INT8 artifacts + accuracy reports (`002-int8-quantization`) for both `detector` and `ocr`, or generate a self-contained golden fixture directly (Section 4).

## 2. Assemble & Validate a Model Package

```bash
edgealpr-export package \
  --name edgealpr-eu-plates \
  --version 1.0.0 \
  --detector-fp32 out/detector/detector.onnx \
  --detector-int8 out/detector_int8/detector.int8.onnx \
  --detector-report out/detector_int8/accuracy-report.json \
  --ocr-fp32 out/ocr/ocr.onnx \
  --ocr-int8 out/ocr_int8/ocr.int8.onnx \
  --ocr-report out/ocr_int8/accuracy-report.json \
  --out out/pkg_v1
```
Expected outcome (exit code `0`):
- Staging validation succeeds before anything is committed to `out/pkg_v1/`.
- Emits `manifest.json` (Contract A `0.1.0`), `detector.onnx`, `detector.int8.onnx`, `ocr.onnx`, `ocr.int8.onnx`, and `charset.txt`.

Validate the emitted package:
```bash
edgealpr-export validate out/pkg_v1
```
Expected outcome: exits `0` with `VALID: out/pkg_v1 ...`.

Cross-check with the monorepo standalone Contract A validator:
```bash
python3 ../contracts/model-package/validate_manifest.py --verify-files out/pkg_v1/manifest.json
```

## 3. Negative Validation Checks (Expected Non-Zero Exit Code `1`)

1. **Corrupted ONNX file hash**:
   Append a byte to a copied package's `detector.onnx` and run:
   ```bash
   edgealpr-export validate out/pkg_corrupt_hash
   ```
   Expected outcome: exits `1` with an error naming `detector.onnx`, expected SHA-256, and actual SHA-256.
2. **Removed required manifest field**:
   Remove `source_git_hash` (or `metrics.ocr.fp32`) from `manifest.json` and run:
   ```bash
   edgealpr-export validate out/pkg_missing_field
   ```
   Expected outcome: exits `1` with a schema error naming the missing required property.
3. **Forbidden TensorRT engine file**:
   Place a dummy `detector.engine` inside the package directory and run `edgealpr-export validate`:
   Expected outcome: exits `1` reporting the forbidden `.engine` artifact.

## 4. Generate & Validate the Golden Test Fixture

```bash
edgealpr-export golden --out out/golden_pkg
edgealpr-export validate out/golden_pkg
python3 ../contracts/model-package/validate_manifest.py --verify-files out/golden_pkg/manifest.json
```
Expected outcome (exit code `0`):
- Emits a compact (`< 1 MB`) package containing `manifest.json`, toy `detector.onnx`, `detector.int8.onnx`, `ocr.onnx`, `ocr.int8.onnx`, `charset.txt`, `golden/suite.json`, and `.npy` input/output reference tensors.
- `edgealpr-export validate out/golden_pkg` verifies schema, SHA-256 checksums, ONNX graph I/O contracts, `.npy` formatting/shapes/dtypes, and live CPU ONNX Runtime numerical agreement within `suite.json` tolerances.

## 5. Determinism & Code Quality Gates

Verify repeated runs with identical inputs produce identical artifact hashes and byte-identical manifests (excluding `created_utc`):
```bash
edgealpr-export golden --out out/golden_a --created-utc 2026-11-28T00:00:00Z
edgealpr-export golden --out out/golden_b --created-utc 2026-11-28T00:00:00Z
cmp -s out/golden_a/manifest.json out/golden_b/manifest.json
cmp -s out/golden_a/golden/suite.json out/golden_b/golden/suite.json
```

Run all toolkit quality gates:
```bash
cd /home/fablabnnlh/edgealpr-engine/toolkit
.venv/bin/ruff check src tests
.venv/bin/ruff format --check src tests
.venv/bin/mypy --strict src
.venv/bin/pytest
```

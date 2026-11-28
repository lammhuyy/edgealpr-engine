# CLI Contract: `edgealpr-export quantize`

**Feature**: `002-int8-quantization` | **Version**: `0.1.0`

## 1. Command Signature

```text
edgealpr-export quantize \
  --model <path/to/detector.onnx|ocr.onnx> \
  [--fragment <path/to/manifest.fragment.json>] \
  --calib-dir <dir> \
  --eval-dir <dir> \
  --out <dir> \
  [--max-map-drop <float>] \
  [--max-exact-match-drop <float>] \
  [--latency-warmup <int>] \
  [--latency-runs <int>]
```

## 2. Options & Defaults

| Option | Required | Type / Default | Validation Rules |
| --- | --- | --- | --- |
| `--model` | Yes | `Path` | Must exist, be a readable regular `.onnx` file, and match SHA-256 recorded in `--fragment`. |
| `--fragment` | No | `Path \| None` (`<model.parent>/manifest.fragment.json`) | Must exist, parse as JSON, pass Feature 001 fragment schema (`precision: "fp32"`), and match `model.sha256` against `--model`. |
| `--calib-dir` | Yes | `Path` | Must exist as a readable directory containing `>= 1` valid image files. |
| `--eval-dir` | Yes | `Path` | Must exist as a readable directory containing `>= 1` valid image files and a valid `labels.json`. |
| `--out` | Yes | `Path` | Must be a writable directory or creatable under a writable parent (must not be an existing regular file). |
| `--max-map-drop` | No | `float = 0.02` | Finite float in `[0.0, 1.0]` (percentage points on `[0, 1]` scale: `0.02` = 2 points). Applies when `role == "detector"`. |
| `--max-exact-match-drop` | No | `float = 0.03` | Finite float in `[0.0, 1.0]` (percentage points on `[0, 1]` scale: `0.03` = 3 points). Applies when `role == "ocr"`. |
| `--latency-warmup` | No | `int = 5` | Integer `>= 0`. Number of un-timed warmup inferences per runtime. |
| `--latency-runs` | No | `int = 30` | Integer `>= 1`. Number of timed inferences per runtime on host CPU. |

## 3. Exit Codes & Side Effects

| Exit Code | Condition | Files Written / Preserved in `--out` |
| --- | --- | --- |
| `0` | Success — datasets disjoint, quantization valid, accuracy gate passed, schemas valid | `<role>.int8.onnx`, `accuracy-report.json` (`releasable: true`), `manifest.int8.fragment.json` (`releasable: true`), plus `charset.txt` for OCR |
| `1` | Runtime error (quantization failure, ONNX structural error, non-finite `NaN`/`Inf` output, evaluation error, schema error) | None (staging cleaned up; `--out` untouched on pre-commit error) |
| `2` | CLI/input validation error (missing/invalid paths, invalid thresholds, empty datasets, malformed fragment or `labels.json`) | None |
| `3` | Dataset overlap error (`DatasetOverlapError` — one or more identical file SHA-256s in `--calib-dir` and `--eval-dir`) | None (detected prior to quantization and evaluation) |
| `4` | Accuracy gate failure (`AccuracyGateError` — `observed_drop > max_allowed_drop`) | Only `accuracy-report.json` (`releasable: false`, `gate.passed: false`); any stale `<role>.int8.onnx` or `manifest.int8.fragment.json` in `--out` is removed so no failed model can be mistaken as releasable |

## 4. Standard Output / Error Behavior

- **On Exit `0` (stdout)**: One concise summary line reporting role, INT8 file path, SHA-256 prefix, calibration/eval dataset hashes, FP32 vs INT8 primary metric, observed drop vs threshold, model size reduction, and median host CPU speedup.
- **On Exit `3` (stderr)**: `ERROR: Calibration and evaluation datasets overlap on <N> file hash(es): ...` listing each overlapping SHA-256 and both relative paths.
- **On Exit `4` (stderr)**: `ERROR: Accuracy gate FAILED for <role>: <metric> dropped by <drop> (fp32=<fp32>, int8=<int8>, max_allowed_drop=<thresh>); report written to <path>; INT8 model NOT marked releasable.`

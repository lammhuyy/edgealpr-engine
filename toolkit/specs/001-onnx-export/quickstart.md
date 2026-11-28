# Quickstart Validation Guide: ONNX Export Capability (`001-onnx-export`)

This guide validates the FP32 ONNX export capability end-to-end once implementation is complete. For exact field schemas and CLI flags, see [contracts/cli-export-contract.md](contracts/cli-export-contract.md), [contracts/draft-manifest-fragment.schema.json](contracts/draft-manifest-fragment.schema.json), and [data-model.md](data-model.md).

---

## 1. Prerequisites & Setup

- Python `3.11+` (`3.11`, `3.12`, or `3.13`) and `uv` (or `pip` + `venv`).
- From `toolkit/`:

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install -e ".[dev]"
```

Verify the CLI entry point is installed:

```bash
edgealpr-export --help
edgealpr-export export --help
```

---

## 2. Export Validation Scenarios

### Scenario A — Detector Export (`--role detector`)
```bash
edgealpr-export export \
  --role detector \
  --weights <path-to-yolox-tiny-detector.pt> \
  --out /tmp/export-detector-1
```
**Expected outcome**:
- Exit code `0`.
- `/tmp/export-detector-1/detector.onnx` and `/tmp/export-detector-1/manifest.fragment.json` exist.
- `manifest.fragment.json` has `contract_version == "0.1.0"`, `model.role == "detector"`, `model.precision == "fp32"`, `model.output.semantics.nms_applied == false`, complete `input` / `output` / `postprocess` fields matching `contracts/model-package/manifest.schema.json#/$defs/modelEntry`, and `parity.passed == true`.

### Scenario B — Plate OCR Export (`--role ocr`)
```bash
edgealpr-export export \
  --role ocr \
  --weights <path-to-lprnet-ocr.pt> \
  --out /tmp/export-ocr-1
```
**Expected outcome**:
- Exit code `0`.
- `/tmp/export-ocr-1/ocr.onnx`, `/tmp/export-ocr-1/charset.txt`, and `/tmp/export-ocr-1/manifest.fragment.json` exist.
- `manifest.fragment.json` encodes dynamic batch dimensions as `null`, `model.postprocess.charset_file == "charset.txt"`, valid `blank_token_index`, `decoding == "ctc_greedy"`, and `parity.passed == true`.

### Scenario C — Determinism Verification (Double-Run Hash & Byte-Identity)
```bash
edgealpr-export export --role detector --weights <detector.pt> --out /tmp/export-detector-2
sha256sum /tmp/export-detector-1/detector.onnx /tmp/export-detector-2/detector.onnx
cmp /tmp/export-detector-1/manifest.fragment.json /tmp/export-detector-2/manifest.fragment.json
```
**Expected outcome**:
- Identical SHA-256 digests for `detector.onnx` across both runs.
- `cmp` exits `0` (byte-identical `manifest.fragment.json`).
- Repeat the same check for `--role ocr` (`ocr.onnx`, `charset.txt`, `manifest.fragment.json`).

### Scenario D — Failure Modes & Clean Output Guarantee
1. **Missing weights path**:
   `edgealpr-export export --role detector --weights /tmp/does-not-exist.pt --out /tmp/fail-missing`
   → Non-zero exit code (`2`), clear path error on `stderr`, `/tmp/fail-missing` has no artifacts.
2. **Role mismatch**:
   `edgealpr-export export --role detector --weights <ocr.pt> --out /tmp/fail-mismatch`
   → Non-zero exit code (`1`), clear role-mismatch diagnostic on `stderr`, `/tmp/fail-mismatch` has no artifacts.
3. **Corrupted / unsupported weights**:
   `printf "not-a-checkpoint" > /tmp/corrupt.pt && edgealpr-export export --role ocr --weights /tmp/corrupt.pt --out /tmp/fail-corrupt`
   → Non-zero exit code (`1`), clear unsupported/corrupted weights message on `stderr`, `/tmp/fail-corrupt` has no artifacts.
4. **Parity failure** (covered via automated integration test injecting graph perturbation or strict tolerance):
   → Non-zero exit code (`1`), diagnostic reporting observed discrepancy vs. tolerance on `stderr`, and zero finalized artifacts written to `--out`.

---

## 3. Code & Contract Quality Gates

From `toolkit/`:

```bash
mypy --strict src tests
ruff check src tests
ruff format --check src tests
pytest -v
```

**Expected outcome**: All four commands exit `0` with zero errors or warnings.

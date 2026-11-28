# CLI Contract: `package`, `validate`, and `golden`

**Feature**: `003-packaging-validation` | **Contract**: Model Package `0.1.0`

---

## 1. `edgealpr-export package`

Assembles a validated Contract A `0.1.0` model package directory containing `manifest.json`, detector/OCR ONNX models (FP32 and/or INT8), and `charset.txt`.

### Command Signature

```text
edgealpr-export package \
  --name <package_name> \
  --version <semver> \
  --out <dir> \
  [--detector-fp32 <path/to/detector.onnx>] \
  [--detector-fp32-fragment <path/to/manifest.fragment.json>] \
  [--detector-int8 <path/to/detector.int8.onnx>] \
  [--detector-int8-fragment <path/to/manifest.int8.fragment.json>] \
  [--detector-report <path/to/accuracy-report.json>] \
  [--ocr-fp32 <path/to/ocr.onnx>] \
  [--ocr-fp32-fragment <path/to/manifest.fragment.json>] \
  [--ocr-int8 <path/to/ocr.int8.onnx>] \
  [--ocr-int8-fragment <path/to/manifest.int8.fragment.json>] \
  [--ocr-report <path/to/accuracy-report.json>] \
  [--charset <path/to/charset.txt>] \
  [--source-git-hash <7..40 lowercase hex>] \
  [--schema <path/to/manifest.schema.json>] \
  [--created-utc <YYYY-MM-DDTHH:MM:SSZ>]
```

### Options & Cross-Consistency Rules

| Rule / Option | Requirement |
| --- | --- |
| `--name` | Required. Matches `^[a-z0-9][a-z0-9._-]{0,63}$`. |
| `--version` | Required. Valid semver string. |
| `--out` | Required. Creatable/writable directory (must not be an existing regular file). |
| Role coverage | At least one detector model (`--detector-fp32` and/or `--detector-int8`) AND at least one OCR model (`--ocr-fp32` and/or `--ocr-int8`) MUST be provided. |
| Fragment resolution | Each FP32 ONNX defaults its fragment to `<onnx.parent>/manifest.fragment.json`; each INT8 ONNX defaults its fragment to `<onnx.parent>/manifest.int8.fragment.json`. |
| Accuracy reports | `--detector-report` and `--ocr-report` default to `<int8_onnx.parent>/accuracy-report.json` (when INT8 is provided) or `<fp32_onnx.parent>/accuracy-report.json` if omitted; both must pass `accuracy-report.schema.json`. Whenever an INT8 model is included for a role, its report MUST have `releasable: true` and `gate.passed: true` and match the supplied INT8 ONNX SHA-256 and `calibration_dataset_hash`. When both FP32 and INT8 are supplied for a role, the FP32 ONNX SHA-256 MUST match `report.fp32_model_sha256`. |
| `--charset` | Defaults to `postprocess.charset_file` resolved relative to the OCR fragment directory. Copied to `<out>/<postprocess.charset_file>` after verifying non-empty UTF-8 and `blank_token_index` bounds. |
| `--source-git-hash` | Optional override (`^[0-9a-f]{7,40}$`). If omitted, resolved via `git rev-parse HEAD`; fails with exit `2` if unavailable outside a git repository. |
| Validate-Before-Emit | All files are staged in a temporary directory and validated with `validate_package()` before committing to `--out`. On any failure, `--out` is left untouched. |

### Exit Codes

| Exit Code | Meaning | Output Directory State |
| --- | --- | --- |
| `0` | Package assembled, schema/checksum/ONNX-validated, and committed | Complete package (`manifest.json`, ONNX files, `charset.txt`) |
| `1` | Schema, semantic, SHA-256 mismatch, charset, or ONNX contract validation failure | Untouched (no partial/invalid package emitted) |
| `2` | Invalid CLI arguments, missing files, invalid `name`/`version`/`source_git_hash`, unwritable `--out` | Untouched |
| `4` | Accuracy gate rejection (`releasable: false` or `gate.passed: false` for an included INT8 model) | Untouched |

---

## 2. `edgealpr-export validate <dir>`

Validates an existing model package directory against Contract A `0.1.0`, file checksums, ONNX graph I/O contracts, forbidden-file rules, and (when `golden/suite.json` exists) golden conformance tensors.

### Command Signature

```text
edgealpr-export validate <dir> \
  [--schema <path/to/manifest.schema.json>] \
  [--golden / --no-golden]
```

### Checks Performed

1. Verify `<dir>` is a readable directory and `<dir>/manifest.json` parses cleanly as UTF-8 JSON (rejecting `NaN`/`Infinity`).
2. Validate `manifest.json` against `manifest.schema.json` (Draft 2020-12 + `FormatChecker`).
3. Enforce Contract A `0.1.0` semantic rules: supported major version `0`, both `detector` and `ocr` roles present, no duplicate `(role, precision)`, matching `mean`/`std` lengths, `calibration_dataset_hash` and `metrics.<role>.int8` present for every `int8` entry, and path containment (`resolve().is_relative_to(dir.resolve())`) for all referenced files.
4. Recompute `hashlib.sha256` of every referenced `.onnx` file and verify exact equality with `manifest.json`.
5. Verify every referenced `charset_file` exists, is valid non-empty UTF-8, covers `blank_token_index`, and matches any static OCR output class dimension.
6. Inspect each referenced `.onnx` file (`onnx.checker.check_model` + graph I/O tensors) against `manifest.json` `input` and `output.tensors` names, ranks, static dimensions (allowing `null` dynamic dims), and dtypes.
7. Recursively check `<dir>` for forbidden `.engine` and `.plan` files.
8. If `--golden` (default `True`) and `<dir>/golden/suite.json` exists: validate `suite.json` against `golden-suite.schema.json`, validate `.npy` format (v1.0+, C-contiguous, little-endian, non-object, finite values, matching manifest shape/dtype), and run live CPU ONNX Runtime inference comparing outputs within `suite.json` tolerances (`|actual - expected| <= atol + rtol * |expected|`).

### Exit Codes & Messages

| Exit Code | Meaning | Output Format |
| --- | --- | --- |
| `0` | All applicable checks passed | `VALID: <dir> (package=<name>@<version>, models=<n>[, golden_cases=<m>])` |
| `1` | One or more package defects detected (schema error, missing field, hash mismatch, missing file, tensor mismatch, forbidden `.engine`/`.plan`, golden failure) | `ERROR: INVALID [<category>] <path>: <specific message>` per defect on stderr |
| `2` | Invalid `<dir>` path (does not exist, is not a directory, unreadable) or invalid `--schema` path | `ERROR: <message>` on stderr |

---

## 3. `edgealpr-export golden`

Generates a tiny, self-contained Contract A `0.1.0` golden test package with programmatic toy ONNX models (`detector` and `ocr`), `charset.txt`, `golden/suite.json`, and deterministic `.npy` reference tensors.

### Command Signature

```text
edgealpr-export golden \
  --out <dir> \
  [--name <package_name>] \
  [--version <semver>] \
  [--source-git-hash <7..40 lowercase hex>] \
  [--include-int8 / --no-include-int8] \
  [--schema <path/to/manifest.schema.json>] \
  [--created-utc <YYYY-MM-DDTHH:MM:SSZ>]
```

### Defaults & Outputs

- `--name` defaults to `"edgealpr-golden-fixture"`; `--version` defaults to `"0.1.0"`.
- `--include-int8` defaults to `True`, generating `detector.onnx`, `detector.int8.onnx`, `ocr.onnx`, `ocr.int8.onnx`, `charset.txt`, `manifest.json`, and `golden/` (`suite.json` + `.npy` input/output tensors for all 4 cases).
- `--source-git-hash` defaults to `git rev-parse HEAD` if inside a git repository, or `"0000000"` when run outside git without an override (so backend conformance suites can generate fixtures offline anywhere).
- Validates the entire staged golden package via `validate_package(staging_dir, check_golden=True)` before committing atomically to `--out`.

### Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Golden package generated, validated (including live ORT tolerance check), and committed to `--out` |
| `1` | Internal ONNX/golden generation or validation failure (nothing emitted) |
| `2` | Invalid CLI argument or unwritable `--out` |

# CLI & Checkpoint Interface Contract: `edgealpr-export export`

**Contract Version**: `0.1.0` | **Feature**: `001-onnx-export`

## 1. CLI Signature

```text
edgealpr-export export \
  --role <detector|ocr> \
  --weights <path> \
  --out <dir> \
  [--config <path>] \
  [--samples <dir>] \
  [--atol <float>] \
  [--rtol <float>]
```

### Options

| Flag | Required | Type / Values | Default | Description |
| --- | --- | --- | --- | --- |
| `--role` | Yes | `detector` \| `ocr` | — | Model role to export. |
| `--weights` | Yes | `Path` | — | Path to PyTorch weights checkpoint file. |
| `--out` | Yes | `Path` | — | Output directory (created automatically if absent). |
| `--config` | No | `Path` | `None` | Optional JSON metadata sidecar when checkpoint contains only a raw `state_dict`. |
| `--samples` | No | `Path` | `None` | Optional directory of sample images (`.png`, `.jpg`, `.jpeg`, `.bmp`) for parity check. Uses deterministic built-in sample images when omitted. |
| `--atol` | No | `float >= 0` | `1e-4` | Absolute tolerance for FP32 parity check (matches Contract A `SPEC.md`). |
| `--rtol` | No | `float >= 0` | `1e-3` | Relative tolerance for FP32 parity check (matches Contract A `SPEC.md`). |

## 2. Output Artifacts (Written Atomically Only After Full Validation)

### `--role detector`
```text
<out>/
├── detector.onnx
└── manifest.fragment.json
```

### `--role ocr`
```text
<out>/
├── ocr.onnx
├── charset.txt              # UTF-8, one token per line (0-based index)
└── manifest.fragment.json
```

- `manifest.fragment.json` conforms to [draft-manifest-fragment.schema.json](draft-manifest-fragment.schema.json), and its `model` object conforms verbatim to `contracts/model-package/manifest.schema.json#/$defs/modelEntry`.
- No `.engine` or `.plan` files are ever emitted.
- No wall-clock timestamps are written inside `manifest.fragment.json`, guaranteeing byte-identical output across repeated runs with identical inputs.

## 3. Exit Codes & Diagnostics

| Exit Code | Meaning | Behavior |
| --- | --- | --- |
| `0` | Export, ONNX validation, parity check, and fragment validation all passed. | Prints concise summary (role, output path, ONNX SHA-256, parity `max_abs_diff`/`max_rel_diff`) to `stdout`. |
| `1` | Runtime/domain failure (corrupted/unsupported weights, role mismatch, missing required tensor spec metadata, ONNX export/checker error, parity check failure, `NaN`/`Inf` output, invalid sample image, schema validation error). | Prints clear, actionable diagnostic message to `stderr` naming the exact failure cause (and observed vs. tolerated discrepancy for parity failures). Leaves no finalized artifacts in `--out`. |
| `2` | CLI usage / invalid path failure (missing required flags, invalid `--role`, nonexistent/directory/unreadable `--weights`, regular-file or unwritable `--out`, negative tolerance). | Prints clear usage/path error to `stderr`. Leaves no artifacts in `--out`. |

## 4. Supported Checkpoint Envelope Contract

A PyTorch checkpoint loaded via `torch.load(..., map_location="cpu", weights_only=True)` must either:
1. Be a self-describing dictionary containing:
   - `format_version`: `"1"`
   - `role`: `"detector"` or `"ocr"` (must match `--role`)
   - `arch`: `"yolox_tiny"` (detector) or `"lprnet"` (ocr)
   - `arch_config`: architecture constructor parameters (`num_classes`, `act`, `input_height`, `input_width`, etc.)
   - `spec`: complete input/output/postprocess metadata (`input`, `output_semantics`, `postprocess`; for `ocr`, includes `charset: list[str]` and `blank_token_index: int`)
   - `state_dict`: PyTorch parameter tensors matching `arch` + `arch_config` with `strict=True`
2. Or be a plain `state_dict` paired with `--config <path>` providing `role`, `arch`, `arch_config`, and `spec`.

Any missing mandatory `spec` field, unsupported `arch`, corrupted tensor payload, or `role` mismatch causes an immediate exit code `1` with an explicit diagnostic message.

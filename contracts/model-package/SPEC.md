# Contract A: Model Package (`model-package`)

- **Version**: `0.1.0` (semver)
- **Owner**: `toolkit/` (producer); `engine/` (consumer)
- **Artifacts**: [manifest.schema.json](manifest.schema.json), [examples/manifest.example.json](examples/manifest.example.json), [validate_manifest.py](validate_manifest.py)

## 1. Package Directory Layout

A model package is an immutable directory containing `manifest.json` and the referenced ONNX and auxiliary files:

```text
<package-dir>/
├── manifest.json
├── detector.onnx
├── detector.int8.onnx    # optional INT8 variant
├── ocr.onnx
├── ocr.int8.onnx         # optional INT8 variant
└── charset.txt           # UTF-8, one token per line (index = 0-based line number)
```

## 2. Core Rules

1. **Single Source of Truth**: `manifest.json` is the **only** place preprocessing and postprocessing assumptions live. Neither `toolkit/` nor `engine/` may hardcode input dimensions, normalization constants, color order, resize padding, box formats, or CTC parameters outside the manifest.
2. **No TensorRT Engine Files**: `.engine` / `.plan` files are **never** included in a model package. They are GPU-architecture and TensorRT-version specific; `engine/` builds and caches them locally from the package's `.onnx` files.
3. **Normalization Semantics**:
   - `{ "mean": [m0, m1, m2], "std": [s0, s1, s2] }`: pixel values are scaled to `[0.0, 1.0]` (`x / 255.0`), then normalized per channel as `(x / 255.0 - mean[c]) / std[c]` in the declared `color_order`.
   - `{ "scale": s }`: pixel values are linearly scaled as `x * s` with zero mean offset.
4. **Resize Semantics**:
   - `"letterbox"`: aspect-ratio-preserving resize into target `H x W`, padded symmetrically (centered) with `pad_value` (0–255).
   - `"stretch"`: direct resize to target `H x W` without padding.
5. **Versioning**: `contract_version` uses semver (`MAJOR.MINOR.PATCH`). Breaking schema or semantic changes increment `MAJOR`; backward-compatible additions increment `MINOR`; doc/clarification fixes increment `PATCH`.

## 3. Obligations

### Toolkit (Producer)
- Emit a `manifest.json` that passes `validate_manifest.py --verify-files`.
- Compute and record accurate SHA-256 checksums for every ONNX model file in `models[]`.
- Record `calibration_dataset_hash` for every `int8` model entry.
- Run held-out validation for every exported precision and pass the accuracy gate before publishing; record detector `map_50` and OCR `plate_exact_match` / `char_accuracy` in `metrics`.
- Never place `.engine` files in the package directory.

### Engine (Consumer)
- Reject any package whose `contract_version` has an unsupported `MAJOR` version.
- Verify the SHA-256 checksum of every model file it loads against `manifest.json`.
- Inspect the ONNX graph's input and output tensor names, shapes (matching static dims; accepting declared dynamic `null` dims), and dtypes against `manifest.json` at startup.
- Refuse to start with a clear, actionable error message if any check fails.

## 4. Golden Test Package Format

Both `toolkit/` (post-export check) and `engine/` (Contract B backend conformance) validate against a shared **Golden Test Package** — a tiny model package paired with reference tensor I/O:

```text
<golden-package>/
├── manifest.json
├── detector.onnx
├── ocr.onnx
├── charset.txt
└── golden/
    ├── suite.json
    ├── detector_case0_input.npy
    ├── detector_case0_out0.npy
    ├── ocr_case0_input.npy
    └── ocr_case0_out0.npy
```

- All `.npy` files use standard NumPy format v1.0+, C-contiguous, little-endian, matching the exact `dtype` and concrete `shape` declared in `manifest.json`.
- `golden/suite.json` lists test cases and numerical tolerances:

```json
{
  "contract_version": "0.1.0",
  "tolerances": {
    "fp32": { "atol": 1e-4, "rtol": 1e-3 },
    "int8": { "atol": 1e-2, "rtol": 5e-2 }
  },
  "cases": [
    {
      "id": "detector_case0",
      "role": "detector",
      "precision": "fp32",
      "input": "detector_case0_input.npy",
      "outputs": ["detector_case0_out0.npy"]
    }
  ]
}
```

- A case passes iff every output tensor matches shape and dtype exactly and satisfies `|actual - expected| <= atol + rtol * |expected|` element-wise for all elements (and contains no unexpected `NaN`/`Inf`).

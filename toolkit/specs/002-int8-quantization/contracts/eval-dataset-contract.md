# Dataset & Evaluation Label Contract (`002-int8-quantization`)

## 1. Directory Structure

- **Calibration directory (`--calib-dir`)**:
  - Contains one or more image files (`.png`, `.jpg`, `.jpeg`, `.bmp`, `.webp`, case-insensitive), optionally organized in nested subdirectories.
  - Non-image hidden/sidecar files are ignored only for `labels.json` in `--eval-dir`; all discovered image files must decode cleanly with Pillow.
- **Held-out evaluation directory (`--eval-dir`)**:
  - Contains one or more image files plus a single `labels.json` file at `--eval-dir/labels.json`.

## 2. `labels.json` Schema

### 2.1 Detector (`role: "detector"`)
```json
{
  "version": "1.0",
  "role": "detector",
  "samples": {
    "img_0001.png": {
      "boxes": [
        { "x1": 120.0, "y1": 210.0, "x2": 260.0, "y2": 258.0, "class_id": 0 }
      ]
    },
    "sub/img_0002.jpg": {
      "boxes": []
    }
  }
}
```
- Coordinates `(x1, y1, x2, y2)` are pixel coordinates in the original evaluation image (`x2 > x1`, `y2 > y1`, finite numbers).
- `class_id` is an optional integer `>= 0` (defaults to `0`).
- Every discovered image under `--eval-dir` (by relative POSIX path) must appear as a key in `samples`, and `samples` must not reference non-existent images.
- At least one ground-truth box must exist across the evaluation set so `mAP@0.5` is well-defined.

### 2.2 OCR (`role: "ocr"`)
```json
{
  "version": "1.0",
  "role": "ocr",
  "samples": {
    "plate_0001.png": { "text": "29A12345" },
    "sub/plate_0002.jpg": { "text": "30F99999" }
  }
}
```
- Every character in `text` must exist in the `charset` declared by Feature 001's `charset.txt` (excluding the CTC blank token at `blank_token_index`).
- Every discovered evaluation image must appear in `samples` with no orphaned keys, and `sum(len(text)) >= 1` across the dataset.

## 3. Content Hashing & Disjointness Formulas

1. **Per-File Hash**: `sha256(raw_file_bytes)` lowercase 64-character hex.
2. **Disjointness Check**:
   - Let `C = {img.sha256 for img in calib_images}` and `E = {img.sha256 for img in eval_images}`.
   - Disjoint iff `C ∩ E == ∅`. Any non-empty intersection fails immediately (`DatasetOverlapError`, exit code `3`) before quantization or evaluation begins.
3. **`calibration_dataset_hash`**:
   - Sort all calibration image `sha256` strings lexicographically (preserving duplicates if any exist within `--calib-dir`).
   - `calibration_dataset_hash = sha256(("\n".join(sorted_calib_hashes) + "\n").encode("utf-8"))`.
4. **`eval_dataset_hash`**:
   - For each evaluation sample, serialize its normalized label canonically: `canonical_label = json.dumps(label_obj, sort_keys=True, separators=(",", ":"))`.
   - Form line `f"{img.sha256}\t{canonical_label}"` for each sample, sort all lines lexicographically.
   - `eval_dataset_hash = sha256(("\n".join(sorted_eval_lines) + "\n").encode("utf-8"))`.

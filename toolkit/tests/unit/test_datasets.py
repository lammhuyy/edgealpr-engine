"""Unit tests for content-based dataset hashing, disjointness enforcement, and eval labels."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from edgealpr_export.errors import DatasetOverlapError, InputValidationError
from edgealpr_export.quantize.datasets import load_and_validate_datasets
from tests.conftest import DEFAULT_OCR_CHARSET


def _write_png(path: Path, value: int, hw: tuple[int, int] = (32, 64)) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.full((hw[0], hw[1], 3), value, dtype=np.uint8)
    Image.fromarray(arr, mode="RGB").save(path)


def test_disjointness_rejects_renamed_and_nested_duplicates(
    tmp_path: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Identical file content in calib and eval raises DatasetOverlapError even if renamed."""
    calib_dir, eval_dir = detector_calib_and_eval_dirs
    calib_first = sorted(calib_dir.glob("*.png"))[0]
    nested_copy = eval_dir / "nested" / "renamed_leak.png"
    nested_copy.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(calib_first, nested_copy)

    labels_path = eval_dir / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    labels["samples"]["nested/renamed_leak.png"] = {"boxes": []}
    labels_path.write_text(json.dumps(labels), encoding="utf-8")

    with pytest.raises(DatasetOverlapError) as exc_info:
        load_and_validate_datasets(calib_dir, eval_dir, role="detector")
    assert exc_info.value.exit_code == 3
    assert "renamed_leak.png" in str(exc_info.value)


def test_dataset_hashes_are_relocation_invariant_and_content_sensitive(
    tmp_path: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Moving/renaming directories preserves hashes; changing image or label bytes changes hash."""
    calib_dir, eval_dir = detector_calib_and_eval_dirs
    loaded_a = load_and_validate_datasets(calib_dir, eval_dir, role="detector")

    # Relocate and rename calibration & evaluation files.
    reloc_calib = tmp_path / "relocated_calib"
    reloc_eval = tmp_path / "relocated_eval"
    for idx, src in enumerate(sorted(calib_dir.glob("*.png"))):
        dest = reloc_calib / f"sub_{idx}" / f"moved_{idx}.png"
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dest)

    old_labels = json.loads((eval_dir / "labels.json").read_text(encoding="utf-8"))
    new_samples: dict[str, object] = {}
    for idx, (old_key, val) in enumerate(sorted(old_labels["samples"].items())):
        new_rel = f"nested/ev_{idx}.png"
        dest = reloc_eval / new_rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(eval_dir / old_key, dest)
        new_samples[new_rel] = val
    (reloc_eval / "labels.json").write_text(
        json.dumps({"version": "1.0", "role": "detector", "samples": new_samples}),
        encoding="utf-8",
    )

    loaded_b = load_and_validate_datasets(reloc_calib, reloc_eval, role="detector")
    assert (
        loaded_a.provenance.calibration_dataset_hash == loaded_b.provenance.calibration_dataset_hash
    )
    assert loaded_a.provenance.eval_dataset_hash == loaded_b.provenance.eval_dataset_hash

    # Changing a label coordinate changes eval_dataset_hash without changing calibration hash.
    mutated_samples = json.loads(json.dumps(new_samples))
    mutated_samples["nested/ev_0.png"]["boxes"][0]["x2"] = 99.0
    (reloc_eval / "labels.json").write_text(
        json.dumps({"version": "1.0", "role": "detector", "samples": mutated_samples}),
        encoding="utf-8",
    )
    loaded_c = load_and_validate_datasets(reloc_calib, reloc_eval, role="detector")
    assert (
        loaded_c.provenance.calibration_dataset_hash == loaded_a.provenance.calibration_dataset_hash
    )
    assert loaded_c.provenance.eval_dataset_hash != loaded_a.provenance.eval_dataset_hash

    # Adding an intra-dataset duplicate inside calib_dir changes calibration_dataset_hash cleanly.
    shutil.copy2(sorted(reloc_calib.rglob("*.png"))[0], reloc_calib / "intra_dup.png")
    loaded_d = load_and_validate_datasets(reloc_calib, reloc_eval, role="detector")
    assert loaded_d.provenance.overlap_count == 0
    assert (
        loaded_d.provenance.calibration_dataset_hash != loaded_c.provenance.calibration_dataset_hash
    )


def test_ocr_dataset_loading_validates_charset_and_hashes(
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """OCR dataset loader parses samples cleanly and hashes image+text canonically."""
    calib_dir, eval_dir = ocr_calib_and_eval_dirs
    loaded = load_and_validate_datasets(
        calib_dir,
        eval_dir,
        role="ocr",
        charset=tuple(DEFAULT_OCR_CHARSET),
        blank_token_index=0,
    )
    assert loaded.provenance.overlap_count == 0
    assert len(loaded.ocr_samples) == 3
    assert {s.text for s in loaded.ocr_samples} == {"29A12345", "30F99999", "51G00123"}


def test_negative_dataset_and_label_validation(
    tmp_path: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Empty datasets, corrupt images, bad labels, and out-of-charset OCR fail cleanly."""
    det_calib, det_eval = detector_calib_and_eval_dirs

    # Empty calib dir
    empty_calib = tmp_path / "empty_calib"
    empty_calib.mkdir()
    with pytest.raises(InputValidationError, match="No valid image files"):
        load_and_validate_datasets(empty_calib, det_eval, role="detector")

    # Corrupt image in calib dir
    bad_calib = tmp_path / "bad_calib"
    bad_calib.mkdir()
    (bad_calib / "broken.png").write_bytes(b"not-a-png")
    with pytest.raises(InputValidationError, match="Corrupt or unreadable"):
        load_and_validate_datasets(bad_calib, det_eval, role="detector")

    # Missing labels.json
    no_labels_eval = tmp_path / "no_labels_eval"
    shutil.copytree(det_eval, no_labels_eval)
    (no_labels_eval / "labels.json").unlink()
    with pytest.raises(InputValidationError, match="labels file not found"):
        load_and_validate_datasets(det_calib, no_labels_eval, role="detector")

    # Orphan & missing keys in labels.json
    mismatch_eval = tmp_path / "mismatch_eval"
    shutil.copytree(det_eval, mismatch_eval)
    labels = json.loads((mismatch_eval / "labels.json").read_text(encoding="utf-8"))
    labels["samples"].pop("eval_00.png")
    labels["samples"]["ghost.png"] = {"boxes": []}
    (mismatch_eval / "labels.json").write_text(json.dumps(labels), encoding="utf-8")
    with pytest.raises(InputValidationError, match="missing labels.*unknown images"):
        load_and_validate_datasets(det_calib, mismatch_eval, role="detector")

    # Invalid detector box (x2 <= x1)
    bad_box_eval = tmp_path / "bad_box_eval"
    shutil.copytree(det_eval, bad_box_eval)
    bad_box_labels = json.loads((bad_box_eval / "labels.json").read_text(encoding="utf-8"))
    bad_box_labels["samples"]["eval_00.png"] = {
        "boxes": [{"x1": 50.0, "y1": 10.0, "x2": 50.0, "y2": 40.0}]
    }
    (bad_box_eval / "labels.json").write_text(json.dumps(bad_box_labels), encoding="utf-8")
    with pytest.raises(InputValidationError, match="must be > x1"):
        load_and_validate_datasets(det_calib, bad_box_eval, role="detector")

    # Zero total boxes in detector labels
    zero_box_eval = tmp_path / "zero_box_eval"
    shutil.copytree(det_eval, zero_box_eval)
    zero_labels = json.loads((zero_box_eval / "labels.json").read_text(encoding="utf-8"))
    for key in zero_labels["samples"]:
        zero_labels["samples"][key] = {"boxes": []}
    (zero_box_eval / "labels.json").write_text(json.dumps(zero_labels), encoding="utf-8")
    with pytest.raises(InputValidationError, match="at least one ground-truth"):
        load_and_validate_datasets(det_calib, zero_box_eval, role="detector")

    # Out-of-charset OCR text
    ocr_calib, ocr_eval = ocr_calib_and_eval_dirs
    bad_ocr_eval = tmp_path / "bad_ocr_eval"
    shutil.copytree(ocr_eval, bad_ocr_eval)
    ocr_labels = json.loads((bad_ocr_eval / "labels.json").read_text(encoding="utf-8"))
    ocr_labels["samples"]["eval_00.png"] = {"text": "29A@123"}
    (bad_ocr_eval / "labels.json").write_text(json.dumps(ocr_labels), encoding="utf-8")
    with pytest.raises(InputValidationError, match="not in declared non-blank charset"):
        load_and_validate_datasets(
            ocr_calib,
            bad_ocr_eval,
            role="ocr",
            charset=tuple(DEFAULT_OCR_CHARSET),
            blank_token_index=0,
        )

    # Empty per-sample OCR ground-truth text
    empty_ocr_sample_eval = tmp_path / "empty_ocr_sample_eval"
    shutil.copytree(ocr_eval, empty_ocr_sample_eval)
    empty_sample_labels = json.loads(
        (empty_ocr_sample_eval / "labels.json").read_text(encoding="utf-8")
    )
    empty_sample_labels["samples"]["eval_01.png"] = {"text": ""}
    (empty_ocr_sample_eval / "labels.json").write_text(
        json.dumps(empty_sample_labels), encoding="utf-8"
    )
    with pytest.raises(InputValidationError, match="eval_01\\.png"):
        load_and_validate_datasets(
            ocr_calib,
            empty_ocr_sample_eval,
            role="ocr",
            charset=tuple(DEFAULT_OCR_CHARSET),
            blank_token_index=0,
        )

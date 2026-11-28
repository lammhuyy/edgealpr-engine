"""Dataset discovery, SHA-256 content hashing, disjointness enforcement, and label loading."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from PIL import Image, UnidentifiedImageError

from edgealpr_export.errors import DatasetOverlapError, InputValidationError
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.manifest_fragment.validator import validate_schema_payload
from edgealpr_export.types import (
    DatasetProvenance,
    DetectorBox,
    DetectorEvalSample,
    ImageFileRecord,
    ModelRole,
    OcrEvalSample,
)

IMAGE_EXTENSIONS: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp"})


@dataclass(frozen=True, slots=True)
class LoadedDatasets:
    """Validated, disjoint calibration and labeled evaluation datasets."""

    provenance: DatasetProvenance
    detector_samples: tuple[DetectorEvalSample, ...] = ()
    ocr_samples: tuple[OcrEvalSample, ...] = ()


def discover_images(
    directory: Path,
    *,
    label: str,
    ignore_rel_paths: frozenset[str] = frozenset(),
) -> tuple[ImageFileRecord, ...]:
    """Recursively discover and decode-verify image files inside a directory."""
    if not directory.exists() or not directory.is_dir():
        raise InputValidationError(f"{label} directory does not exist: {directory}")

    records: list[ImageFileRecord] = []
    for path in sorted(directory.rglob("*")):
        if not path.is_file():
            continue
        rel_path = path.relative_to(directory).as_posix()
        if rel_path in ignore_rel_paths:
            continue
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        try:
            size_bytes = path.stat().st_size
        except OSError as exc:
            raise InputValidationError(
                f"Unable to stat {label} image {rel_path!r} in {directory}: {exc}"
            ) from exc

        if size_bytes <= 0:
            raise InputValidationError(
                f"{label} image {rel_path!r} in {directory} is empty (0 bytes)."
            )

        try:
            with Image.open(path) as img:
                img.load()
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise InputValidationError(
                f"Corrupt or unreadable {label} image {rel_path!r} in {directory}: {exc}"
            ) from exc

        records.append(
            ImageFileRecord(
                rel_path=rel_path,
                abs_path=path,
                sha256=compute_sha256(path),
                size_bytes=size_bytes,
            )
        )

    if not records:
        raise InputValidationError(f"No valid image files found in {label} directory: {directory}")

    records.sort(key=lambda rec: (rec.sha256, rec.rel_path))
    return tuple(records)


def check_dataset_disjointness(
    calib_images: Sequence[ImageFileRecord],
    eval_images: Sequence[ImageFileRecord],
) -> None:
    """Fail immediately if calibration and evaluation datasets share any file SHA-256."""
    calib_by_hash: dict[str, list[str]] = {}
    for rec in calib_images:
        calib_by_hash.setdefault(rec.sha256, []).append(rec.rel_path)

    eval_by_hash: dict[str, list[str]] = {}
    for rec in eval_images:
        eval_by_hash.setdefault(rec.sha256, []).append(rec.rel_path)

    overlapping_hashes = sorted(set(calib_by_hash) & set(eval_by_hash))
    if overlapping_hashes:
        details = "; ".join(
            f"sha256={h[:12]}... (calib={calib_by_hash[h]}, eval={eval_by_hash[h]})"
            for h in overlapping_hashes
        )
        raise DatasetOverlapError(
            f"Calibration and evaluation datasets overlap on {len(overlapping_hashes)} "
            f"file hash(es): {details}"
        )


def compute_calibration_dataset_hash(calib_images: Sequence[ImageFileRecord]) -> str:
    """Compute a path-independent deterministic SHA-256 over calibration image contents."""
    sorted_hashes = sorted(rec.sha256 for rec in calib_images)
    payload = ("\n".join(sorted_hashes) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _compute_eval_dataset_hash(canonical_entries: Sequence[tuple[str, str]]) -> str:
    """Compute a path-independent deterministic SHA-256 over eval (image_sha256, label) pairs."""
    lines = sorted(f"{img_sha}\t{canon_label}" for img_sha, canon_label in canonical_entries)
    payload = ("\n".join(lines) + "\n").encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def _reject_json_constant(constant: str) -> object:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed")


def _load_eval_labels_json(eval_dir: Path, expected_role: ModelRole) -> dict[str, Any]:
    labels_path = eval_dir / "labels.json"
    if not labels_path.exists() or not labels_path.is_file():
        raise InputValidationError(f"Evaluation labels file not found: {labels_path}")

    try:
        raw_text = labels_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise InputValidationError(
            f"Unable to read evaluation labels {labels_path}: {exc}"
        ) from exc

    try:
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise InputValidationError(
            f"Invalid JSON in evaluation labels {labels_path}: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise InputValidationError(f"Evaluation labels {labels_path} must contain a JSON object.")

    schema_errors = validate_schema_payload(
        parsed,
        "eval-labels.schema.json",
        label="eval labels",
    )
    if schema_errors:
        raise InputValidationError(
            f"Invalid evaluation labels {labels_path}: {'; '.join(schema_errors)}"
        )

    actual_role = parsed.get("role")
    if actual_role != expected_role:
        raise InputValidationError(
            f"Evaluation labels role mismatch in {labels_path}: "
            f"expected {expected_role!r}, got {actual_role!r}."
        )
    return cast(dict[str, Any], parsed)


def _canonical_detector_label(boxes: Sequence[DetectorBox]) -> str:
    serialized_boxes = [
        {
            "class_id": box.class_id,
            "x1": float(box.x1),
            "x2": float(box.x2),
            "y1": float(box.y1),
            "y2": float(box.y2),
        }
        for box in boxes
    ]
    return json.dumps({"boxes": serialized_boxes}, sort_keys=True, separators=(",", ":"))


def _canonical_ocr_label(text: str) -> str:
    return json.dumps({"text": text}, sort_keys=True, separators=(",", ":"))


def load_and_validate_datasets(
    calib_dir: Path,
    eval_dir: Path,
    *,
    role: ModelRole,
    charset: tuple[str, ...] | None = None,
    blank_token_index: int | None = None,
) -> LoadedDatasets:
    """Load calibration & eval datasets, enforce disjointness first, and validate labels."""
    calib_images = discover_images(calib_dir, label="calibration")
    eval_images = discover_images(
        eval_dir,
        label="evaluation",
        ignore_rel_paths=frozenset({"labels.json"}),
    )
    check_dataset_disjointness(calib_images, eval_images)

    labels_obj = _load_eval_labels_json(eval_dir, role)
    samples_map = cast(dict[str, dict[str, Any]], labels_obj["samples"])

    discovered_rel_paths = {rec.rel_path for rec in eval_images}
    labeled_rel_paths = set(samples_map.keys())
    missing_labels = sorted(discovered_rel_paths - labeled_rel_paths)
    orphan_labels = sorted(labeled_rel_paths - discovered_rel_paths)
    if missing_labels or orphan_labels:
        parts: list[str] = []
        if missing_labels:
            parts.append(f"missing labels for {missing_labels}")
        if orphan_labels:
            parts.append(f"labels reference unknown images {orphan_labels}")
        raise InputValidationError(
            f"Evaluation labels mismatch in {eval_dir / 'labels.json'}: {'; '.join(parts)}."
        )

    calib_hash = compute_calibration_dataset_hash(calib_images)
    canonical_entries: list[tuple[str, str]] = []

    if role == "detector":
        det_samples: list[DetectorEvalSample] = []
        total_boxes = 0
        for rec in eval_images:
            raw_boxes = cast(list[dict[str, Any]], samples_map[rec.rel_path]["boxes"])
            parsed_boxes: list[DetectorBox] = []
            for idx, box_raw in enumerate(raw_boxes):
                try:
                    parsed_boxes.append(
                        DetectorBox(
                            x1=float(box_raw["x1"]),
                            y1=float(box_raw["y1"]),
                            x2=float(box_raw["x2"]),
                            y2=float(box_raw["y2"]),
                            class_id=int(box_raw.get("class_id", 0)),
                        )
                    )
                except ValueError as exc:
                    raise InputValidationError(
                        f"Invalid detector ground-truth box[{idx}] for {rec.rel_path!r}: {exc}"
                    ) from exc
            total_boxes += len(parsed_boxes)
            box_tuple = tuple(parsed_boxes)
            det_samples.append(DetectorEvalSample(image=rec, boxes=box_tuple))
            canonical_entries.append((rec.sha256, _canonical_detector_label(box_tuple)))

        if total_boxes < 1:
            raise InputValidationError(
                f"Detector evaluation labels in {eval_dir / 'labels.json'} must contain at least "
                "one ground-truth bounding box."
            )

        eval_hash = _compute_eval_dataset_hash(canonical_entries)
        provenance = DatasetProvenance(
            calib_images=calib_images,
            eval_images=eval_images,
            calibration_dataset_hash=calib_hash,
            eval_dataset_hash=eval_hash,
            overlap_count=0,
        )
        return LoadedDatasets(provenance=provenance, detector_samples=tuple(det_samples))

    if charset is None or blank_token_index is None:
        raise InputValidationError("OCR dataset validation requires charset and blank_token_index.")
    blank_token = charset[blank_token_index]
    allowed_tokens = set(charset) - {blank_token}

    ocr_samples: list[OcrEvalSample] = []
    total_chars = 0
    for rec in eval_images:
        text = str(samples_map[rec.rel_path]["text"])
        if not text:
            raise InputValidationError(
                f"OCR ground-truth text for {rec.rel_path!r} must not be empty."
            )
        bad_chars = [ch for ch in text if ch not in allowed_tokens]
        if bad_chars:
            raise InputValidationError(
                f"OCR ground-truth text {text!r} for {rec.rel_path!r} contains character(s) "
                f"not in declared non-blank charset: {bad_chars}"
            )
        total_chars += len(text)
        ocr_samples.append(OcrEvalSample(image=rec, text=text))
        canonical_entries.append((rec.sha256, _canonical_ocr_label(text)))

    if total_chars < 1:
        raise InputValidationError(
            f"OCR evaluation labels in {eval_dir / 'labels.json'} must contain at least one "
            "non-empty target character."
        )

    eval_hash = _compute_eval_dataset_hash(canonical_entries)
    provenance = DatasetProvenance(
        calib_images=calib_images,
        eval_images=eval_images,
        calibration_dataset_hash=calib_hash,
        eval_dataset_hash=eval_hash,
        overlap_count=0,
    )
    return LoadedDatasets(provenance=provenance, ocr_samples=tuple(ocr_samples))

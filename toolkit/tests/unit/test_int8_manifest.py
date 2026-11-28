"""Unit tests for FP32 fragment loading and INT8 manifest fragment building/validation."""

from __future__ import annotations

from pathlib import Path

import pytest

from edgealpr_export.errors import ManifestValidationError
from edgealpr_export.manifest_fragment.builder import (
    build_int8_manifest_fragment,
    load_fp32_fragment,
    write_int8_fragment_file,
)
from edgealpr_export.manifest_fragment.provenance import collect_quantize_provenance, compute_sha256
from edgealpr_export.manifest_fragment.validator import validate_int8_manifest_fragment
from edgealpr_export.quantize.calibration import ImageCalibrationDataReader  # noqa: F401
from edgealpr_export.quantize.quantizer import quantize_fp32_to_int8
from edgealpr_export.types import (
    AccuracyGateResult,
    DetectorAccuracyMetrics,
    ImageFileRecord,
    ModelEntry,
    OcrAccuracyMetrics,
)


def _records_from_dir(directory: Path) -> list[ImageFileRecord]:
    return [
        ImageFileRecord(
            rel_path=p.name,
            abs_path=p,
            sha256=compute_sha256(p),
            size_bytes=p.stat().st_size,
        )
        for p in sorted(directory.glob("*.png"))
    ]


def test_load_fp32_fragment_detector_and_ocr(
    tmp_path: Path,
    exported_detector_dir: Path,
    exported_ocr_dir: Path,
) -> None:
    """load_fp32_fragment parses detector and OCR fragments into typed domain models."""
    det = load_fp32_fragment(
        exported_detector_dir / "detector.onnx",
        exported_detector_dir / "manifest.fragment.json",
    )
    assert det.model.role == "detector"
    assert det.model.precision == "fp32"
    assert det.charset is None

    ocr = load_fp32_fragment(
        exported_ocr_dir / "ocr.onnx",
        exported_ocr_dir / "manifest.fragment.json",
    )
    assert ocr.model.role == "ocr"
    assert ocr.charset is not None
    assert len(ocr.charset) == 37

    # Reject invalid JSON and SHA-256 mismatch when loading FP32 fragment.
    bad_json_frag = tmp_path / "bad.fragment.json"
    bad_json_frag.write_text("{broken", encoding="utf-8")
    with pytest.raises(ManifestValidationError, match="Invalid JSON"):
        load_fp32_fragment(exported_detector_dir / "detector.onnx", bad_json_frag)

    tampered_model = tmp_path / "tampered.onnx"
    tampered_model.write_bytes(b"wrong-onnx-bytes")
    with pytest.raises(ManifestValidationError, match="SHA-256 mismatch"):
        load_fp32_fragment(tampered_model, exported_detector_dir / "manifest.fragment.json")


def test_model_entry_enforces_calibration_hash_by_precision(exported_detector_dir: Path) -> None:
    """ModelEntry requires calibration_dataset_hash for int8 and forbids it for fp32."""
    det = load_fp32_fragment(
        exported_detector_dir / "detector.onnx",
        exported_detector_dir / "manifest.fragment.json",
    )
    sample_hash = "a" * 64

    with pytest.raises(ValueError, match="requires calibration_dataset_hash"):
        ModelEntry(
            role="detector",
            file="detector.int8.onnx",
            sha256=det.model.sha256,
            precision="int8",
            input=det.model.input,
            output=det.model.output,
            postprocess=det.model.postprocess,
        )

    with pytest.raises(ValueError, match="must not set calibration_dataset_hash"):
        ModelEntry(
            role="detector",
            file="detector.onnx",
            sha256=det.model.sha256,
            precision="fp32",
            calibration_dataset_hash=sample_hash,
            input=det.model.input,
            output=det.model.output,
            postprocess=det.model.postprocess,
        )


def test_build_and_validate_int8_manifest_fragment_for_both_roles(
    tmp_path: Path,
    exported_detector_dir: Path,
    exported_ocr_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """build_int8_manifest_fragment emits schema-valid fragments and rejects .engine/.cache."""
    calib_hash = "b" * 64
    eval_hash = "c" * 64

    # Detector
    det_fp32 = load_fp32_fragment(
        exported_detector_dir / "detector.onnx",
        exported_detector_dir / "manifest.fragment.json",
    )
    det_stage = tmp_path / "det_stage"
    det_int8_art, _ = quantize_fp32_to_int8(
        fp32_model_path=det_fp32.model_path,
        input_spec=det_fp32.model.input,
        calib_images=_records_from_dir(detector_calib_and_eval_dirs[0]),
        output_onnx_path=det_stage / "detector.int8.onnx",
    )
    det_frag = build_int8_manifest_fragment(
        fp32_fragment=det_fp32,
        int8_artifact=det_int8_art,
        calibration_dataset_hash=calib_hash,
        eval_dataset_hash=eval_hash,
        fp32_metrics=DetectorAccuracyMetrics(map_50=0.90),
        int8_metrics=DetectorAccuracyMetrics(map_50=0.89),
        gate=AccuracyGateResult(
            role="detector",
            metric_name="map_50",
            fp32_value=0.90,
            int8_value=0.89,
            observed_drop=0.01,
            max_allowed_drop=0.02,
            passed=True,
        ),
        provenance=collect_quantize_provenance(det_fp32.model_path),
    )
    write_int8_fragment_file(det_frag, det_stage / "manifest.int8.fragment.json")
    validate_int8_manifest_fragment(det_frag.to_dict(), det_stage)

    # Reject forbidden TensorRT cache/engine artifacts.
    (det_stage / "trt.cache").write_bytes(b"cache")
    with pytest.raises(ManifestValidationError, match="Forbidden"):
        validate_int8_manifest_fragment(det_frag.to_dict(), det_stage)

    # OCR
    ocr_fp32 = load_fp32_fragment(
        exported_ocr_dir / "ocr.onnx",
        exported_ocr_dir / "manifest.fragment.json",
    )
    ocr_stage = tmp_path / "ocr_stage"
    ocr_int8_art, _ = quantize_fp32_to_int8(
        fp32_model_path=ocr_fp32.model_path,
        input_spec=ocr_fp32.model.input,
        calib_images=_records_from_dir(ocr_calib_and_eval_dirs[0]),
        output_onnx_path=ocr_stage / "ocr.int8.onnx",
    )
    assert ocr_fp32.charset_path is not None
    (ocr_stage / "charset.txt").write_bytes(ocr_fp32.charset_path.read_bytes())
    ocr_frag = build_int8_manifest_fragment(
        fp32_fragment=ocr_fp32,
        int8_artifact=ocr_int8_art,
        calibration_dataset_hash=calib_hash,
        eval_dataset_hash=eval_hash,
        fp32_metrics=OcrAccuracyMetrics(plate_exact_match=0.88, char_accuracy=0.95),
        int8_metrics=OcrAccuracyMetrics(plate_exact_match=0.86, char_accuracy=0.94),
        gate=AccuracyGateResult(
            role="ocr",
            metric_name="plate_exact_match",
            fp32_value=0.88,
            int8_value=0.86,
            observed_drop=0.02,
            max_allowed_drop=0.03,
            passed=True,
        ),
        provenance=collect_quantize_provenance(ocr_fp32.model_path),
    )
    write_int8_fragment_file(ocr_frag, ocr_stage / "manifest.int8.fragment.json")
    validate_int8_manifest_fragment(ocr_frag.to_dict(), ocr_stage)

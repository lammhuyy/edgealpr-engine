"""Unit tests for PyTorch-vs-ONNX Runtime numerical parity verifier."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edgealpr_export.errors import ParityError
from edgealpr_export.export.checkpoints import load_checkpoint
from edgealpr_export.export.exporter import export_fp32_onnx
from edgealpr_export.parity.verifier import compare_output_arrays, verify_parity


def test_verify_parity_detector_and_ocr_pass(
    tmp_path: Path,
    detector_checkpoint_path: Path,
    ocr_checkpoint_path: Path,
) -> None:
    """Built-in sample verification passes for both detector and OCR FP32 models."""
    det_loaded = load_checkpoint(detector_checkpoint_path, expected_role="detector")
    det_onnx = export_fp32_onnx(det_loaded, tmp_path / "detector.onnx")
    det_report = verify_parity(det_loaded, det_onnx)
    assert det_report.passed is True
    assert det_report.num_samples == 3
    assert det_report.sample_source == "builtin"
    assert det_report.max_abs_diff <= det_report.atol + det_report.rtol

    ocr_loaded = load_checkpoint(ocr_checkpoint_path, expected_role="ocr")
    ocr_onnx = export_fp32_onnx(ocr_loaded, tmp_path / "ocr.onnx")
    ocr_report = verify_parity(ocr_loaded, ocr_onnx)
    assert ocr_report.passed is True
    assert ocr_report.num_samples == 3
    assert ocr_report.sample_source == "builtin"


def test_compare_output_arrays_rejects_nan_and_inf() -> None:
    """Non-finite values in either runtime fail parity immediately."""
    pt = [np.zeros((1, 4, 6), dtype=np.float32)]
    ort_nan = [np.array([[[np.nan] * 6] * 4], dtype=np.float32)]
    res_nan = compare_output_arrays(pt, ort_nan, sample_id="s_nan", atol=1e-4, rtol=1e-3)
    assert res_nan.passed is False
    assert res_nan.has_non_finite is True
    assert res_nan.failure_reason is not None and "NaN or Inf" in res_nan.failure_reason

    pt_inf = [np.full((1, 4, 6), np.inf, dtype=np.float32)]
    ort_ok = [np.zeros((1, 4, 6), dtype=np.float32)]
    res_inf = compare_output_arrays(pt_inf, ort_ok, sample_id="s_inf", atol=1e-4, rtol=1e-3)
    assert res_inf.passed is False
    assert res_inf.has_non_finite is True


def test_compare_output_arrays_handles_empty_detections_and_tolerance_failure() -> None:
    """Zero-element tensors compare cleanly; excess deviation fails with diagnostic."""
    empty_pt = [np.zeros((1, 0, 6), dtype=np.float32)]
    empty_ort = [np.zeros((1, 0, 6), dtype=np.float32)]
    empty_res = compare_output_arrays(empty_pt, empty_ort, sample_id="empty", atol=1e-4, rtol=1e-3)
    assert empty_res.passed is True
    assert empty_res.max_abs_diff == 0.0

    pt_arr = [np.ones((1, 3, 6), dtype=np.float32)]
    ort_arr = [np.ones((1, 3, 6), dtype=np.float32) + np.float32(0.05)]
    bad_res = compare_output_arrays(pt_arr, ort_arr, sample_id="drift", atol=1e-4, rtol=1e-3)
    assert bad_res.passed is False
    assert bad_res.max_abs_diff == pytest.approx(0.05, abs=1e-6)
    assert bad_res.failure_reason is not None and "exceeded tolerance" in bad_res.failure_reason


def test_verify_parity_rejects_unreadable_user_sample_image(
    tmp_path: Path,
    detector_checkpoint_path: Path,
    invalid_sample_images_dir: Path,
) -> None:
    """Corrupted user sample images raise ParityError naming the bad path."""
    loaded = load_checkpoint(detector_checkpoint_path, expected_role="detector")
    artifact = export_fp32_onnx(loaded, tmp_path / "detector.onnx")

    with pytest.raises(ParityError, match="broken.png"):
        verify_parity(loaded, artifact, samples_dir=invalid_sample_images_dir)

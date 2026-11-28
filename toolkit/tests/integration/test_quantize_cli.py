"""End-to-end CLI integration tests for `edgealpr-export quantize`."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from typer.testing import CliRunner

from edgealpr_export.cli import app
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.manifest_fragment.validator import (
    validate_accuracy_report,
    validate_int8_manifest_fragment,
)


def test_quantize_cli_detector_and_ocr_happy_path(
    tmp_path: Path,
    exported_detector_dir: Path,
    exported_ocr_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Detector and OCR quantize end-to-end with exit 0, report, and INT8 fragment."""
    runner = CliRunner()

    det_calib, det_eval = detector_calib_and_eval_dirs
    det_out = tmp_path / "nested" / "det_int8_out"
    res_det = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(exported_detector_dir / "detector.onnx"),
            "--calib-dir",
            str(det_calib),
            "--eval-dir",
            str(det_eval),
            "--out",
            str(det_out),
            "--latency-warmup",
            "1",
            "--latency-runs",
            "3",
        ],
    )
    assert res_det.exit_code == 0, res_det.output
    assert str(det_out / "detector.int8.onnx") in res_det.output
    assert (det_out / "detector.int8.onnx").is_file()
    det_report = json.loads((det_out / "accuracy-report.json").read_text(encoding="utf-8"))
    validate_accuracy_report(det_report)
    assert det_report["releasable"] is True
    assert det_report["gate"]["passed"] is True
    assert det_report["int8_model_sha256"] == compute_sha256(det_out / "detector.int8.onnx")

    det_frag = json.loads((det_out / "manifest.int8.fragment.json").read_text(encoding="utf-8"))
    validate_int8_manifest_fragment(det_frag, det_out)
    assert det_frag["model"]["precision"] == "int8"
    assert det_frag["model"]["calibration_dataset_hash"] == det_report["calibration_dataset_hash"]
    assert det_frag["eval_dataset_hash"] == det_report["eval_dataset_hash"]

    ocr_calib, ocr_eval = ocr_calib_and_eval_dirs
    ocr_out = tmp_path / "ocr_int8_out"
    res_ocr = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(exported_ocr_dir / "ocr.onnx"),
            "--fragment",
            str(exported_ocr_dir / "manifest.fragment.json"),
            "--calib-dir",
            str(ocr_calib),
            "--eval-dir",
            str(ocr_eval),
            "--out",
            str(ocr_out),
            "--latency-warmup",
            "1",
            "--latency-runs",
            "3",
        ],
    )
    assert res_ocr.exit_code == 0, res_ocr.output
    assert str(ocr_out / "ocr.int8.onnx") in res_ocr.output
    assert (ocr_out / "ocr.int8.onnx").is_file()
    assert (ocr_out / "charset.txt").is_file()
    ocr_report = json.loads((ocr_out / "accuracy-report.json").read_text(encoding="utf-8"))
    validate_accuracy_report(ocr_report)
    assert ocr_report["releasable"] is True
    ocr_frag = json.loads((ocr_out / "manifest.int8.fragment.json").read_text(encoding="utf-8"))
    validate_int8_manifest_fragment(ocr_frag, ocr_out)


def test_quantize_cli_rejects_dataset_overlap_with_exit_3(
    tmp_path: Path,
    exported_detector_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Renamed calibration image inside eval-dir exits 3 and writes nothing to --out."""
    calib_dir, eval_dir = detector_calib_and_eval_dirs
    calib_first = sorted(calib_dir.glob("*.png"))[0]
    shutil.copy2(calib_first, eval_dir / "copied_from_calib.png")
    labels_path = eval_dir / "labels.json"
    labels = json.loads(labels_path.read_text(encoding="utf-8"))
    labels["samples"]["copied_from_calib.png"] = {"boxes": []}
    labels_path.write_text(json.dumps(labels), encoding="utf-8")

    out_dir = tmp_path / "overlap_out"
    res = CliRunner().invoke(
        app,
        [
            "quantize",
            "--model",
            str(exported_detector_dir / "detector.onnx"),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 3
    assert "overlap" in res.output.lower()
    assert not out_dir.exists()


def test_quantize_cli_gate_failure_exits_4_and_cleans_stale_releasable(
    tmp_path: Path,
    exported_detector_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    monkeypatch: object,
) -> None:
    """Exceeded accuracy drop exits 4, marks releasable=false, and clears stale artifacts."""
    calib_dir, eval_dir = detector_calib_and_eval_dirs
    out_dir = tmp_path / "gate_out"
    runner = CliRunner()

    # First run passes and leaves releasable detector.int8.onnx + manifest.int8.fragment.json.
    pass_res = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(exported_detector_dir / "detector.onnx"),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(out_dir),
            "--latency-warmup",
            "1",
            "--latency-runs",
            "2",
        ],
    )
    assert pass_res.exit_code == 0, pass_res.output
    assert (out_dir / "detector.int8.onnx").is_file()
    assert (out_dir / "manifest.int8.fragment.json").is_file()

    # Simulate INT8 drop exceeding custom threshold (fp32=0.90, int8=0.80, drop=0.10 > 0.01).
    from edgealpr_export import cli as cli_mod
    from edgealpr_export.types import DetectorAccuracyMetrics

    call_count = 0

    def fake_eval(**kwargs: object) -> DetectorAccuracyMetrics:
        nonlocal call_count
        call_count += 1
        return DetectorAccuracyMetrics(map_50=0.90 if call_count == 1 else 0.80)

    monkeypatch.setattr(cli_mod, "evaluate_model", fake_eval)  # type: ignore[attr-defined]

    fail_res = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(exported_detector_dir / "detector.onnx"),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(out_dir),
            "--max-map-drop",
            "0.01",
            "--latency-warmup",
            "1",
            "--latency-runs",
            "2",
        ],
    )
    assert fail_res.exit_code == 4, fail_res.output
    assert "NOT marked releasable" in fail_res.output
    assert not (out_dir / "detector.int8.onnx").exists()
    assert not (out_dir / "manifest.int8.fragment.json").exists()

    report = json.loads((out_dir / "accuracy-report.json").read_text(encoding="utf-8"))
    validate_accuracy_report(report)
    assert report["releasable"] is False
    assert report["gate"]["passed"] is False
    assert report["gate"]["max_allowed_drop"] == 0.01
    assert abs(report["gate"]["observed_drop"] - 0.10) < 1e-9


def test_quantize_cli_negative_input_and_malformed_dataset_errors(
    tmp_path: Path,
    exported_detector_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    existing_regular_file: Path,
) -> None:
    """Bad paths, invalid thresholds, corrupted ONNX, and bad labels fail fast non-zero."""
    runner = CliRunner()
    calib_dir, eval_dir = detector_calib_and_eval_dirs
    valid_model = exported_detector_dir / "detector.onnx"

    # 1. Missing model path -> exit 2
    res_missing = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(tmp_path / "missing.onnx"),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(tmp_path / "out1"),
        ],
    )
    assert res_missing.exit_code == 2
    assert "does not exist" in res_missing.output

    # 2. Invalid --max-map-drop > 1.0 -> exit 2
    res_bad_thresh = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(valid_model),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(tmp_path / "out2"),
            "--max-map-drop",
            "1.5",
        ],
    )
    assert res_bad_thresh.exit_code == 2
    assert "--max-map-drop" in res_bad_thresh.output

    # 3. Regular file as --out -> exit 2
    res_bad_out = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(valid_model),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(existing_regular_file),
        ],
    )
    assert res_bad_out.exit_code == 2
    assert "not a directory" in res_bad_out.output

    # 4. Corrupted ONNX matching fragment sha256 -> exit 1 (QuantizationError)
    corrupt_dir = tmp_path / "corrupt_model_dir"
    corrupt_dir.mkdir()
    corrupt_onnx = corrupt_dir / "detector.onnx"
    corrupt_onnx.write_bytes(b"corrupted-onnx-content")
    frag_data = json.loads(
        (exported_detector_dir / "manifest.fragment.json").read_text(encoding="utf-8")
    )
    frag_data["model"]["sha256"] = compute_sha256(corrupt_onnx)
    (corrupt_dir / "manifest.fragment.json").write_text(json.dumps(frag_data), encoding="utf-8")

    res_corrupt = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(corrupt_onnx),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(tmp_path / "out4"),
        ],
    )
    assert res_corrupt.exit_code == 1
    assert "Invalid FP32 ONNX" in res_corrupt.output

    # 5. Missing labels.json in eval-dir -> exit 2
    no_labels_eval = tmp_path / "no_labels"
    shutil.copytree(eval_dir, no_labels_eval)
    (no_labels_eval / "labels.json").unlink()
    res_no_labels = runner.invoke(
        app,
        [
            "quantize",
            "--model",
            str(valid_model),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(no_labels_eval),
            "--out",
            str(tmp_path / "out5"),
        ],
    )
    assert res_no_labels.exit_code == 2
    assert "labels file not found" in res_no_labels.output

"""Double-run determinism integration tests for detector and OCR ONNX exports."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import onnx
from typer.testing import CliRunner

from edgealpr_export.cli import app


def _sha256_bytes(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_detector_double_run_determinism(tmp_path: Path, detector_checkpoint_path: Path) -> None:
    """Running detector export twice yields identical ONNX hashes and byte-identical fragments."""
    runner = CliRunner()
    out1 = tmp_path / "det_run1"
    out2 = tmp_path / "det_run2"

    res1 = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--out",
            str(out1),
        ],
    )
    res2 = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--out",
            str(out2),
        ],
    )

    assert res1.exit_code == 0, res1.output
    assert res2.exit_code == 0, res2.output

    onnx1 = out1 / "detector.onnx"
    onnx2 = out2 / "detector.onnx"
    assert _sha256_bytes(onnx1) == _sha256_bytes(onnx2)
    assert onnx1.read_bytes() == onnx2.read_bytes()

    proto = onnx.load(str(onnx1))
    assert proto.producer_name == "edgealpr-export"

    frag1 = out1 / "manifest.fragment.json"
    frag2 = out2 / "manifest.fragment.json"
    assert frag1.read_bytes() == frag2.read_bytes()

    parsed = json.loads(frag1.read_text(encoding="utf-8"))
    assert "created_utc" not in parsed
    assert parsed["model"]["sha256"] == _sha256_bytes(onnx1)


def test_ocr_double_run_determinism(tmp_path: Path, ocr_checkpoint_path: Path) -> None:
    """Running OCR export twice yields identical ONNX, charset, and manifest fragment bytes."""
    runner = CliRunner()
    out1 = tmp_path / "ocr_run1"
    out2 = tmp_path / "ocr_run2"

    res1 = runner.invoke(
        app,
        ["export", "--role", "ocr", "--weights", str(ocr_checkpoint_path), "--out", str(out1)],
    )
    res2 = runner.invoke(
        app,
        ["export", "--role", "ocr", "--weights", str(ocr_checkpoint_path), "--out", str(out2)],
    )

    assert res1.exit_code == 0, res1.output
    assert res2.exit_code == 0, res2.output

    onnx1 = out1 / "ocr.onnx"
    onnx2 = out2 / "ocr.onnx"
    assert _sha256_bytes(onnx1) == _sha256_bytes(onnx2)
    assert onnx1.read_bytes() == onnx2.read_bytes()

    assert (out1 / "charset.txt").read_bytes() == (out2 / "charset.txt").read_bytes()
    assert (out1 / "manifest.fragment.json").read_bytes() == (
        out2 / "manifest.fragment.json"
    ).read_bytes()

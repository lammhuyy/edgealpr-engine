"""CLI end-to-end integration tests for edgealpr-export export (US1)."""

from __future__ import annotations

from pathlib import Path

import onnx
from typer.testing import CliRunner

from edgealpr_export.cli import app


def test_cli_export_detector_success(tmp_path: Path, detector_checkpoint_path: Path) -> None:
    """Exporting --role detector creates a validated detector.onnx in --out."""
    runner = CliRunner()
    out_dir = tmp_path / "detector_out"
    result = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    exported_onnx = out_dir / "detector.onnx"
    assert exported_onnx.is_file()
    proto = onnx.load(str(exported_onnx))
    onnx.checker.check_model(proto, full_check=True)


def test_cli_export_ocr_success(tmp_path: Path, ocr_checkpoint_path: Path) -> None:
    """Exporting --role ocr creates a validated ocr.onnx in --out."""
    runner = CliRunner()
    out_dir = tmp_path / "ocr_out"
    result = runner.invoke(
        app,
        [
            "export",
            "--role",
            "ocr",
            "--weights",
            str(ocr_checkpoint_path),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    exported_onnx = out_dir / "ocr.onnx"
    assert exported_onnx.is_file()
    proto = onnx.load(str(exported_onnx))
    onnx.checker.check_model(proto, full_check=True)


def test_cli_export_creates_nested_out_directory(
    tmp_path: Path,
    detector_checkpoint_path: Path,
) -> None:
    """Missing nested --out directories are created automatically on valid export."""
    runner = CliRunner()
    nested_out = tmp_path / "nested" / "exports" / "detector"
    assert not nested_out.exists()

    result = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--out",
            str(nested_out),
        ],
    )

    assert result.exit_code == 0, result.output
    assert (nested_out / "detector.onnx").is_file()


def test_cli_export_with_raw_state_dict_and_config(
    tmp_path: Path,
    ocr_raw_state_dict_and_config: tuple[Path, Path],
) -> None:
    """Raw state_dict paired with --config exports successfully via CLI."""
    weights_path, config_path = ocr_raw_state_dict_and_config
    runner = CliRunner()
    out_dir = tmp_path / "ocr_raw_out"

    result = runner.invoke(
        app,
        [
            "export",
            "--role",
            "ocr",
            "--weights",
            str(weights_path),
            "--config",
            str(config_path),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    exported_onnx = out_dir / "ocr.onnx"
    assert exported_onnx.is_file()
    onnx.checker.check_model(onnx.load(str(exported_onnx)), full_check=True)

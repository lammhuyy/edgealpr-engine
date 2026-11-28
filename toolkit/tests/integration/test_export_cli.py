"""CLI end-to-end integration tests for edgealpr-export export (US1)."""

from __future__ import annotations

import json
import os
from pathlib import Path

import onnx
import pytest
import torch
from typer.testing import CliRunner

import edgealpr_export.cli as cli_module
from edgealpr_export.cli import app
from edgealpr_export.export.checkpoints import LoadedCheckpoint
from edgealpr_export.export.exporter import ExportedOnnxArtifact, export_fp32_onnx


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
    assert (out_dir / "manifest.fragment.json").is_file()
    assert (out_dir / "charset.txt").is_file()


def test_cli_export_custom_samples_and_parity_summary(
    tmp_path: Path,
    detector_checkpoint_path: Path,
    sample_images_dir: Path,
) -> None:
    """Custom --samples directory runs parity and records sample_source='user'."""
    runner = CliRunner()
    out_dir = tmp_path / "detector_custom_samples"
    result = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--samples",
            str(sample_images_dir),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 0, result.output
    fragment = json.loads((out_dir / "manifest.fragment.json").read_text(encoding="utf-8"))
    assert fragment["parity"]["passed"] is True
    assert fragment["parity"]["sample_source"] == "user"
    assert fragment["parity"]["num_samples"] == 3
    assert fragment["model"]["output"]["semantics"]["nms_applied"] is False


def test_cli_export_parity_failure_exits_nonzero_and_leaves_out_clean(
    tmp_path: Path,
    ocr_checkpoint_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Parity divergence fails with exit code 1 and writes zero finalized artifacts to --out."""

    def _perturbed_export(loaded: LoadedCheckpoint, output_onnx_path: Path) -> ExportedOnnxArtifact:
        artifact = export_fp32_onnx(loaded, output_onnx_path)
        proto = onnx.load(str(output_onnx_path))
        # Shift final classifier bias by +10.0 so ONNX Runtime diverges from PyTorch
        for init in proto.graph.initializer:
            if init.name == "classifier.bias":
                arr = onnx.numpy_helper.to_array(init).copy()
                arr = arr + 10.0
                init.CopyFrom(onnx.numpy_helper.from_array(arr, name=init.name))
        onnx.save(proto, str(output_onnx_path))
        return artifact

    monkeypatch.setattr(cli_module, "export_fp32_onnx", _perturbed_export)

    runner = CliRunner()
    out_dir = tmp_path / "parity_fail_out"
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

    assert result.exit_code == 1
    assert "Parity verification failed" in result.output
    assert not out_dir.exists()


def test_cli_export_outside_git_repo_and_null_dynamic_dims(
    tmp_path: Path,
    ocr_checkpoint_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Running outside a git repo succeeds with null git fields and null dynamic dims."""
    outside_cwd = tmp_path / "outside_git"
    outside_cwd.mkdir()
    monkeypatch.chdir(outside_cwd)

    runner = CliRunner()
    out_dir = tmp_path / "ocr_outside_git"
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
    fragment = json.loads((out_dir / "manifest.fragment.json").read_text(encoding="utf-8"))
    assert fragment["source_git_hash"] is None
    assert fragment["provenance"]["source_git_hash"] is None
    assert fragment["provenance"]["git_dirty"] is None
    assert fragment["model"]["input"]["shape"][0] is None
    assert fragment["model"]["output"]["tensors"][0]["shape"][0] is None
    assert fragment["model"]["postprocess"]["charset_file"] == "charset.txt"
    assert (out_dir / "charset.txt").read_text(encoding="utf-8").splitlines()[0] == "-"


def test_cli_export_fails_when_required_spec_field_missing(
    tmp_path: Path,
    detector_checkpoint_path: Path,
) -> None:
    """Missing mandatory preprocessing/postprocessing metadata fails hard without writing --out."""
    payload = torch.load(detector_checkpoint_path, map_location="cpu", weights_only=True)
    del payload["spec"]["input"]["color_order"]
    bad_weights = tmp_path / "missing_color_order.pt"
    torch.save(payload, bad_weights)

    runner = CliRunner()
    out_dir = tmp_path / "missing_spec_out"
    result = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(bad_weights),
            "--out",
            str(out_dir),
        ],
    )

    assert result.exit_code == 1
    assert "color_order" in result.output
    assert not out_dir.exists()


def test_cli_invalid_arguments_and_paths_return_exit_2(
    tmp_path: Path,
    detector_checkpoint_path: Path,
    existing_regular_file: Path,
) -> None:
    """Missing flags, bad role, bad paths, negative tolerances, and unwritable --out exit 2."""
    runner = CliRunner()

    # Missing required options
    res_missing = runner.invoke(app, ["export", "--role", "detector"])
    assert res_missing.exit_code == 2

    # Invalid role
    res_role = runner.invoke(
        app,
        [
            "export",
            "--role",
            "classifier",
            "--weights",
            str(detector_checkpoint_path),
            "--out",
            str(tmp_path / "out_bad_role"),
        ],
    )
    assert res_role.exit_code == 2

    # Nonexistent weights
    res_no_weights = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(tmp_path / "does_not_exist.pt"),
            "--out",
            str(tmp_path / "out_no_weights"),
        ],
    )
    assert res_no_weights.exit_code == 2
    assert "does not exist" in res_no_weights.output

    # Directory passed as --weights
    weights_dir = tmp_path / "weights_dir"
    weights_dir.mkdir()
    res_dir_weights = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(weights_dir),
            "--out",
            str(tmp_path / "out_dir_weights"),
        ],
    )
    assert res_dir_weights.exit_code == 2
    assert "not a regular file" in res_dir_weights.output

    # Negative tolerance
    res_neg_tol = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--atol",
            "-0.1",
            "--out",
            str(tmp_path / "out_neg_tol"),
        ],
    )
    assert res_neg_tol.exit_code == 2
    assert "--atol" in res_neg_tol.output

    # Regular file passed as --out
    res_file_out = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--out",
            str(existing_regular_file),
        ],
    )
    assert res_file_out.exit_code == 2
    assert "not a directory" in res_file_out.output

    # Unwritable --out directory (non-root)
    if os.geteuid() != 0:
        readonly_dir = tmp_path / "readonly_out"
        readonly_dir.mkdir()
        readonly_dir.chmod(0o555)
        try:
            res_unwritable = runner.invoke(
                app,
                [
                    "export",
                    "--role",
                    "detector",
                    "--weights",
                    str(detector_checkpoint_path),
                    "--out",
                    str(readonly_dir),
                ],
            )
            assert res_unwritable.exit_code == 2
            assert "not writable" in res_unwritable.output
        finally:
            readonly_dir.chmod(0o755)


def test_cli_corrupt_empty_and_role_mismatch_weights_exit_1(
    tmp_path: Path,
    empty_weights_file: Path,
    corrupt_weights_file: Path,
    detector_checkpoint_path: Path,
) -> None:
    """Empty, corrupted, and role-mismatched weights exit 1 with clear errors and clean --out."""
    runner = CliRunner()

    for label, weights, role, expected_msg in (
        ("empty", empty_weights_file, "detector", "empty"),
        ("corrupt", corrupt_weights_file, "ocr", "invalid or corrupted"),
        ("mismatch", detector_checkpoint_path, "ocr", "Role mismatch"),
    ):
        out_dir = tmp_path / f"fail_{label}"
        res = runner.invoke(
            app,
            ["export", "--role", role, "--weights", str(weights), "--out", str(out_dir)],
        )
        assert res.exit_code == 1
        assert expected_msg in res.output
        assert not out_dir.exists()


def test_cli_existing_out_rollback_on_failure_and_atomic_replace_on_success(
    tmp_path: Path,
    detector_checkpoint_path: Path,
    corrupt_weights_file: Path,
) -> None:
    """Failed re-export leaves existing --out untouched; valid re-export replaces cleanly."""
    runner = CliRunner()
    out_dir = tmp_path / "existing_out"

    first_res = runner.invoke(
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
    assert first_res.exit_code == 0, first_res.output
    initial_onnx = (out_dir / "detector.onnx").read_bytes()
    initial_frag = (out_dir / "manifest.fragment.json").read_bytes()

    # Failing subsequent export must not alter existing files
    fail_res = runner.invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(corrupt_weights_file),
            "--out",
            str(out_dir),
        ],
    )
    assert fail_res.exit_code == 1
    assert (out_dir / "detector.onnx").read_bytes() == initial_onnx
    assert (out_dir / "manifest.fragment.json").read_bytes() == initial_frag

    # Succeeding subsequent export replaces cleanly with no leftover .tmp files
    second_res = runner.invoke(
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
    assert second_res.exit_code == 0, second_res.output
    assert (out_dir / "detector.onnx").read_bytes() == initial_onnx
    assert (out_dir / "manifest.fragment.json").read_bytes() == initial_frag
    assert not list(out_dir.glob("*.tmp"))

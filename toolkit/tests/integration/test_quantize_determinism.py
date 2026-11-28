"""Cross-run and cross-PYTHONHASHSEED determinism integration tests for quantization."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from edgealpr_export.manifest_fragment.provenance import compute_sha256


@pytest.mark.parametrize(
    ("role", "model_name"),
    [("detector", "detector.onnx"), ("ocr", "ocr.onnx")],
)
def test_quantize_cli_deterministic_across_runs_and_pythonhashseed(
    role: str,
    model_name: str,
    tmp_path: Path,
    exported_detector_dir: Path,
    exported_ocr_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Two CLI invocations with distinct PYTHONHASHSEED produce bit-identical INT8 outputs."""
    src_dir = exported_detector_dir if role == "detector" else exported_ocr_dir
    calib_dir, eval_dir = (
        detector_calib_and_eval_dirs if role == "detector" else ocr_calib_and_eval_dirs
    )

    out_1 = tmp_path / f"{role}_run1"
    out_2 = tmp_path / f"{role}_run2"

    for out_dir, hash_seed in ((out_1, "1"), (out_2, "999")):
        env = dict(os.environ)
        env["PYTHONHASHSEED"] = hash_seed
        proc = subprocess.run(
            [
                sys.executable,
                "-c",
                "from edgealpr_export.cli import app; app()",
                "quantize",
                "--model",
                str(src_dir / model_name),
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
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr + proc.stdout

    int8_name = f"{role}.int8.onnx"
    assert compute_sha256(out_1 / int8_name) == compute_sha256(out_2 / int8_name)
    assert (out_1 / "manifest.int8.fragment.json").read_bytes() == (
        out_2 / "manifest.int8.fragment.json"
    ).read_bytes()

    report_1 = json.loads((out_1 / "accuracy-report.json").read_text(encoding="utf-8"))
    report_2 = json.loads((out_2 / "accuracy-report.json").read_text(encoding="utf-8"))
    for key in (
        "contract_version",
        "role",
        "fp32_model_sha256",
        "int8_model_sha256",
        "calibration_dataset_hash",
        "eval_dataset_hash",
        "quantization_config",
        "fp32_metrics",
        "int8_metrics",
        "metric_deltas",
        "gate",
        "releasable",
        "model_size",
    ):
        assert report_1[key] == report_2[key]

"""Unit tests for programmatic toy ONNX models and golden fixture generation."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from edgealpr_export.errors import GoldenGenerationError
from edgealpr_export.golden.generator import generate_golden_package
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.package.assembler import serialize_package_manifest_deterministic
from edgealpr_export.types import GoldenRequest
from edgealpr_export.validate.validator import _read_npy_header, validate_package


def test_golden_package_generation_size_npy_headers_and_validation(tmp_path: Path) -> None:
    """Golden fixture requires no external weights/data, is < 1 MB, and passes validate."""
    golden_dir = tmp_path / "golden_pkg"
    req = GoldenRequest(
        out_dir=golden_dir,
        source_git_hash="a1b2c3d",
        include_int8=True,
        created_utc="2026-11-28T12:00:00Z",
    )
    manifest, suite, report = generate_golden_package(req)

    assert report.valid is True
    assert report.model_count == 4
    assert report.golden_case_count == 4
    assert len(manifest.models) == 4
    assert len(suite.cases) == 4

    total_bytes = sum(p.stat().st_size for p in golden_dir.rglob("*") if p.is_file())
    assert total_bytes < 1_000_000

    # Verify every .npy tensor uses v1.0+ C-contiguous little-endian formatting
    for npy_file in sorted((golden_dir / "golden").glob("*.npy")):
        version, fortran_order, descr = _read_npy_header(npy_file)
        assert version >= (1, 0)
        assert fortran_order is False
        assert descr.startswith(("<", "|"))

    assert validate_package(golden_dir, check_golden=True).valid is True


def test_golden_validator_rejects_perturbed_output_bad_npy_and_non_finite(tmp_path: Path) -> None:
    """Golden validation rejects tolerance violations, bad .npy formats, and NaN/Inf tensors."""
    base_dir = tmp_path / "golden_base"
    generate_golden_package(
        GoldenRequest(
            out_dir=base_dir,
            source_git_hash="a1b2c3d",
            include_int8=True,
            created_utc="2026-11-28T12:00:00Z",
        )
    )

    # 1. Perturb output beyond FP32 tolerance
    perturbed = tmp_path / "golden_perturbed"
    shutil.copytree(base_dir, perturbed)
    out_npy = perturbed / "golden" / "detector_fp32_case0_out0.npy"
    arr = np.load(out_npy, allow_pickle=False)
    arr_bad = arr + np.float32(0.5)
    np.save(out_npy, arr_bad, allow_pickle=False)
    r_pert = validate_package(perturbed, check_golden=True)
    assert r_pert.valid is False
    assert any(i.category == "golden" and "exceeded tolerance" in i.message for i in r_pert.issues)

    # 2. Wrong shape
    wrong_shape = tmp_path / "golden_wrong_shape"
    shutil.copytree(base_dir, wrong_shape)
    out_npy_ws = wrong_shape / "golden" / "ocr_fp32_case0_out0.npy"
    np.save(out_npy_ws, np.zeros((1, 4, 12), dtype=np.float32), allow_pickle=False)
    r_ws = validate_package(wrong_shape, check_golden=True)
    assert r_ws.valid is False
    assert any(i.category == "golden" and "shape mismatch" in i.message for i in r_ws.issues)

    # 3. Big-endian + Fortran-order .npy
    bad_fmt = tmp_path / "golden_bad_fmt"
    shutil.copytree(base_dir, bad_fmt)
    out_npy_bf = bad_fmt / "golden" / "detector_fp32_case0_out0.npy"
    arr_f = np.asfortranarray(np.load(out_npy_bf, allow_pickle=False).astype(">f4"))
    np.save(out_npy_bf, arr_f, allow_pickle=False)
    r_bf = validate_package(bad_fmt, check_golden=True)
    assert r_bf.valid is False
    msgs_bf = "\n".join(i.message for i in r_bf.issues if i.category == "golden")
    assert "C-contiguous" in msgs_bf
    assert "little-endian" in msgs_bf

    # 4. Non-finite NaN values
    nan_dir = tmp_path / "golden_nan"
    shutil.copytree(base_dir, nan_dir)
    out_npy_nan = nan_dir / "golden" / "detector_fp32_case0_out0.npy"
    arr_nan = np.load(out_npy_nan, allow_pickle=False).copy()
    arr_nan.flat[0] = np.nan
    np.save(out_npy_nan, arr_nan, allow_pickle=False)
    r_nan = validate_package(nan_dir, check_golden=True)
    assert r_nan.valid is False
    assert any(i.category == "golden" and "non-finite" in i.message for i in r_nan.issues)

    # 5. Missing golden case field in suite.json
    bad_suite = tmp_path / "golden_bad_suite"
    shutil.copytree(base_dir, bad_suite)
    suite_json: dict[str, Any] = json.loads(
        (bad_suite / "golden" / "suite.json").read_text(encoding="utf-8")
    )
    del suite_json["tolerances"]["fp32"]
    (bad_suite / "golden" / "suite.json").write_text(json.dumps(suite_json), encoding="utf-8")
    r_suite = validate_package(bad_suite, check_golden=True)
    assert r_suite.valid is False
    assert any(i.category == "golden" for i in r_suite.issues)


def test_golden_generation_deterministic_across_runs_and_pythonhashseed(tmp_path: Path) -> None:
    """Golden generation is bit-identical across runs and varied PYTHONHASHSEED."""
    out_a = tmp_path / "golden_seed_a"
    out_b = tmp_path / "golden_seed_b"

    m_a, _, _ = generate_golden_package(
        GoldenRequest(
            out_dir=out_a,
            source_git_hash="a1b2c3d",
            include_int8=True,
            created_utc="2026-11-28T01:00:00Z",
        )
    )
    m_b, _, _ = generate_golden_package(
        GoldenRequest(
            out_dir=out_b,
            source_git_hash="a1b2c3d",
            include_int8=True,
            created_utc="2026-11-28T02:00:00Z",
        )
    )
    assert serialize_package_manifest_deterministic(
        m_a
    ) == serialize_package_manifest_deterministic(m_b)
    assert (out_a / "golden" / "suite.json").read_bytes() == (
        out_b / "golden" / "suite.json"
    ).read_bytes()

    # Cross-process PYTHONHASHSEED=777
    out_c = tmp_path / "golden_seed_c"
    env = dict(os.environ)
    env["PYTHONHASHSEED"] = "777"
    cli_bin = str(Path(sys.executable).parent / "edgealpr-export")
    proc = subprocess.run(
        [
            cli_bin,
            "golden",
            "--out",
            str(out_c),
            "--source-git-hash",
            "a1b2c3d",
            "--created-utc",
            "2026-11-28T01:00:00Z",
        ],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    for rel in (
        "manifest.json",
        "detector.onnx",
        "detector.int8.onnx",
        "ocr.onnx",
        "ocr.int8.onnx",
        "charset.txt",
        "golden/suite.json",
        "golden/detector_fp32_case0_input.npy",
        "golden/detector_fp32_case0_out0.npy",
        "golden/ocr_int8_case0_out0.npy",
    ):
        assert compute_sha256(out_a / rel) == compute_sha256(out_c / rel), f"mismatch on {rel}"


def test_golden_rejects_preexisting_engine_in_out_and_malformed_npy_descr(tmp_path: Path) -> None:
    """Pre-existing .plan in --out fails generation; malformed .npy descr fails cleanly."""
    import struct

    dirty_out = tmp_path / "dirty_golden_out"
    dirty_out.mkdir()
    (dirty_out / "stale.plan").write_bytes(b"trt")
    with pytest.raises(GoldenGenerationError, match="Forbidden TensorRT engine artifact"):
        generate_golden_package(
            GoldenRequest(
                out_dir=dirty_out,
                source_git_hash="a1b2c3d",
                include_int8=False,
                created_utc="2026-11-28T12:00:00Z",
            )
        )
    assert not (dirty_out / "manifest.json").exists()

    valid_out = tmp_path / "valid_for_descr"
    generate_golden_package(
        GoldenRequest(
            out_dir=valid_out,
            source_git_hash="a1b2c3d",
            include_int8=False,
            created_utc="2026-11-28T12:00:00Z",
        )
    )
    bad_npy = valid_out / "golden" / "detector_fp32_case0_out0.npy"
    header_dict = b"{'descr': 'not_a_dtype', 'fortran_order': False, 'shape': (1, 5, 16), }\n"
    pad_len = (-((10 + len(header_dict)) % 64)) % 64
    padded_header = header_dict[:-1] + (b" " * pad_len) + b"\n"
    bad_npy.write_bytes(
        b"\x93NUMPY\x01\x00" + struct.pack("<H", len(padded_header)) + padded_header
    )
    report = validate_package(valid_out, check_golden=True)
    assert report.valid is False
    assert any(
        i.category == "golden" and "Invalid .npy dtype descriptor" in i.message
        for i in report.issues
    )

"""Unit tests for Contract A 0.1.0 package validation and defect diagnostics."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import onnx
import pytest

from edgealpr_export.package.assembler import assemble_package
from edgealpr_export.types import PackageRequest
from edgealpr_export.validate.validator import validate_package


@pytest.fixture
def valid_full_package(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> Path:
    """Assemble a valid 4-model package in tmp_path/valid_pkg."""
    pkg_dir = tmp_path / "valid_pkg"
    req = PackageRequest(
        package_name="edgealpr-val-test",
        package_version="1.0.0",
        out_dir=pkg_dir,
        detector_fp32=exported_detector_dir / "detector.onnx",
        detector_int8=quantized_detector_dir / "detector.int8.onnx",
        detector_report=quantized_detector_dir / "accuracy-report.json",
        ocr_fp32=exported_ocr_dir / "ocr.onnx",
        ocr_int8=quantized_ocr_dir / "ocr.int8.onnx",
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
        source_git_hash="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        created_utc="2026-11-28T12:00:00Z",
    )
    _, report = assemble_package(req)
    assert report.valid is True
    return pkg_dir


def _copy_pkg(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst)
    return dst


def _load_manifest(pkg_dir: Path) -> dict[str, Any]:
    return dict(json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8")))


def _save_manifest(pkg_dir: Path, data: dict[str, Any]) -> None:
    (pkg_dir / "manifest.json").write_text(json.dumps(data, indent=2), encoding="utf-8")


def test_validate_valid_package_passes(valid_full_package: Path) -> None:
    """Valid assembled package passes with zero issues."""
    report = validate_package(valid_full_package)
    assert report.valid is True
    assert report.issues == ()
    assert report.model_count == 4


def test_validate_corrupted_onnx_hash_fails_with_file_and_hashes(
    tmp_path: Path,
    valid_full_package: Path,
) -> None:
    """Deliberately corrupting an ONNX file triggers checksum failure with expected/actual hash."""
    pkg = _copy_pkg(valid_full_package, tmp_path / "corrupt_hash")
    manifest = _load_manifest(pkg)
    expected_sha = manifest["models"][0]["sha256"]

    onnx_file = pkg / "detector.onnx"
    onnx_file.write_bytes(onnx_file.read_bytes() + b"\x00")

    report = validate_package(pkg)
    assert report.valid is False
    checksum_issues = [i for i in report.issues if i.category == "checksum"]
    assert len(checksum_issues) == 1
    msg = checksum_issues[0].message
    assert "detector.onnx" in msg
    assert expected_sha in msg
    assert "got " in msg


@pytest.mark.parametrize(
    "field_spec",
    [
        "contract_version",
        "package_name",
        "package_version",
        "created_utc",
        "source_git_hash",
        "models",
        "metrics",
        "metrics.eval_dataset_hash",
        "metrics.detector",
        "metrics.ocr",
        "metrics.detector.fp32",
        "metrics.ocr.fp32",
        "models.1.calibration_dataset_hash",
        "metrics.detector.int8",
        "metrics.ocr.int8",
    ],
)
def test_validate_removed_required_field_fails_with_specific_path(
    tmp_path: Path,
    valid_full_package: Path,
    field_spec: str,
) -> None:
    """Removing any required top-level, nested, or conditional field fails with clear path."""
    pkg = _copy_pkg(valid_full_package, tmp_path / f"missing_{field_spec.replace('.', '_')}")
    manifest = _load_manifest(pkg)

    parts = field_spec.split(".")
    target: Any = manifest
    for part in parts[:-1]:
        target = target[int(part)] if part.isdigit() else target[part]
    leaf = parts[-1]
    del target[leaf]
    _save_manifest(pkg, manifest)

    report = validate_package(pkg)
    assert report.valid is False
    assert report.issues
    combined = "\n".join(i.format_line() for i in report.issues)
    assert leaf in combined


def test_validate_extra_property_and_wrong_contract_major(
    tmp_path: Path,
    valid_full_package: Path,
) -> None:
    """Extra unknown fields and unsupported contract major versions are rejected."""
    pkg_extra = _copy_pkg(valid_full_package, tmp_path / "extra_prop")
    m1 = _load_manifest(pkg_extra)
    m1["unexpected_field"] = 123
    _save_manifest(pkg_extra, m1)
    r1 = validate_package(pkg_extra)
    assert r1.valid is False
    assert any(i.category == "schema" and "unexpected_field" in i.message for i in r1.issues)

    pkg_major = _copy_pkg(valid_full_package, tmp_path / "bad_major")
    m2 = _load_manifest(pkg_major)
    m2["contract_version"] = "1.0.0"
    _save_manifest(pkg_major, m2)
    r2 = validate_package(pkg_major)
    assert r2.valid is False
    assert any(
        i.category == "semantic" and "Unsupported contract_version major 1" in i.message
        for i in r2.issues
    )


def test_validate_missing_role_duplicate_pair_and_mean_std_mismatch(
    tmp_path: Path,
    valid_full_package: Path,
) -> None:
    """Semantic checks catch missing roles, duplicate (role, precision), and mean/std mismatch."""
    pkg_dup = _copy_pkg(valid_full_package, tmp_path / "dup_and_missing_role")
    m = _load_manifest(pkg_dup)
    # Keep only two identical detector/fp32 entries -> missing ocr + duplicate (detector, fp32)
    m["models"] = [m["models"][0], dict(m["models"][0])]
    _save_manifest(pkg_dup, m)
    r_dup = validate_package(pkg_dup)
    assert r_dup.valid is False
    msgs = "\n".join(i.message for i in r_dup.issues)
    assert "Duplicate model entry" in msgs
    assert "Missing required model role 'ocr'" in msgs

    pkg_norm = _copy_pkg(valid_full_package, tmp_path / "norm_mismatch")
    m_norm = _load_manifest(pkg_norm)
    m_norm["models"][2]["input"]["normalization"] = {"mean": [0.5, 0.5], "std": [0.5, 0.5, 0.5]}
    _save_manifest(pkg_norm, m_norm)
    r_norm = validate_package(pkg_norm)
    assert r_norm.valid is False
    assert any("mean and std array lengths must match" in i.message for i in r_norm.issues)


def test_validate_onnx_tensor_contract_mismatch_and_dynamic_null_accepted(
    tmp_path: Path,
    valid_full_package: Path,
) -> None:
    """ONNX input/output tensor mismatches fail while dynamic null dims pass."""
    # Note: OCR in valid_full_package already uses dynamic null batch dim [None, 3, 24, 94].
    pkg_shape = _copy_pkg(valid_full_package, tmp_path / "bad_onnx_shape")
    m = _load_manifest(pkg_shape)
    m["models"][0]["input"]["tensor_name"] = "wrong_name"
    m["models"][0]["input"]["shape"] = [1, 3, 320, 320]
    m["models"][0]["output"]["tensors"][0]["dtype"] = "float16"
    _save_manifest(pkg_shape, m)

    r_shape = validate_package(pkg_shape)
    assert r_shape.valid is False
    onnx_msgs = [i.message for i in r_shape.issues if i.category == "onnx"]
    assert any("tensor name mismatch" in msg for msg in onnx_msgs)
    assert any("shape mismatch" in msg for msg in onnx_msgs)
    assert any("dtype mismatch" in msg for msg in onnx_msgs)

    # Corrupted ONNX file with matching manifest sha256 fails ONNX structural check
    pkg_bad_onnx = _copy_pkg(valid_full_package, tmp_path / "corrupt_onnx_proto")
    m2 = _load_manifest(pkg_bad_onnx)
    bad_onnx = pkg_bad_onnx / "detector.onnx"
    proto = onnx.load(str(bad_onnx))
    del proto.graph.output[:]
    onnx.save_model(proto, str(bad_onnx))
    from edgealpr_export.manifest_fragment.provenance import compute_sha256

    m2["models"][0]["sha256"] = compute_sha256(bad_onnx)
    _save_manifest(pkg_bad_onnx, m2)
    r_bad = validate_package(pkg_bad_onnx)
    assert r_bad.valid is False
    assert any(i.category == "onnx" for i in r_bad.issues)


def test_validate_charset_defects_path_escape_and_forbidden_engine_files(
    tmp_path: Path,
    valid_full_package: Path,
) -> None:
    """Charset errors, symlink escapes, and .engine/.plan files all fail validation."""
    # 1. Empty charset.txt
    pkg_empty_cs = _copy_pkg(valid_full_package, tmp_path / "empty_charset")
    (pkg_empty_cs / "charset.txt").write_text("", encoding="utf-8")
    r_cs = validate_package(pkg_empty_cs)
    assert r_cs.valid is False
    assert any(i.category == "charset" and "must not be empty" in i.message for i in r_cs.issues)

    # 2. Out-of-range blank_token_index
    pkg_blank = _copy_pkg(valid_full_package, tmp_path / "bad_blank_idx")
    m_blank = _load_manifest(pkg_blank)
    m_blank["models"][2]["postprocess"]["blank_token_index"] = 999
    _save_manifest(pkg_blank, m_blank)
    r_blank = validate_package(pkg_blank)
    assert r_blank.valid is False
    assert any(i.category == "charset" and "blank_token_index" in i.message for i in r_blank.issues)

    # 3. Path traversal in manifest.json
    pkg_trav = _copy_pkg(valid_full_package, tmp_path / "traversal")
    m_trav = _load_manifest(pkg_trav)
    m_trav["models"][0]["file"] = "../outside.onnx"
    _save_manifest(pkg_trav, m_trav)
    r_trav = validate_package(pkg_trav)
    assert r_trav.valid is False

    # 4. Symlink escape inside package directory
    outside_onnx = tmp_path / "outside.onnx"
    shutil.copy2(valid_full_package / "detector.onnx", outside_onnx)
    pkg_sym = _copy_pkg(valid_full_package, tmp_path / "symlink_escape")
    (pkg_sym / "detector.onnx").unlink()
    (pkg_sym / "detector.onnx").symlink_to(outside_onnx)
    r_sym = validate_package(pkg_sym)
    assert r_sym.valid is False
    assert any("escapes package directory" in i.message for i in r_sym.issues)

    # 5. Forbidden .engine / .plan files
    pkg_eng = _copy_pkg(valid_full_package, tmp_path / "forbidden_engine")
    (pkg_eng / "detector.engine").write_bytes(b"trt")
    (pkg_eng / "sub").mkdir()
    (pkg_eng / "sub" / "ocr.plan").write_bytes(b"trt")
    r_eng = validate_package(pkg_eng)
    assert r_eng.valid is False
    eng_issues = [i for i in r_eng.issues if i.category == "forbidden_file"]
    assert len(eng_issues) == 2


def test_validate_rejects_manifest_and_golden_symlink_escapes(
    tmp_path: Path,
    valid_full_package: Path,
) -> None:
    """Symlink escapes on manifest.json, golden/, and golden/suite.json fail validation."""
    from edgealpr_export.golden.generator import generate_golden_package
    from edgealpr_export.types import GoldenRequest

    # 1. manifest.json symlink escape
    outside_manifest = tmp_path / "outside_manifest.json"
    shutil.copy2(valid_full_package / "manifest.json", outside_manifest)
    pkg_manifest_sym = _copy_pkg(valid_full_package, tmp_path / "manifest_symlink_escape")
    (pkg_manifest_sym / "manifest.json").unlink()
    (pkg_manifest_sym / "manifest.json").symlink_to(outside_manifest)
    r_manifest = validate_package(pkg_manifest_sym)
    assert r_manifest.valid is False
    assert any(
        i.category == "semantic" and "escapes package directory" in i.message
        for i in r_manifest.issues
    )

    # Generate valid golden fixture to reuse for golden symlink tests
    golden_base = tmp_path / "golden_base"
    generate_golden_package(
        GoldenRequest(
            out_dir=golden_base,
            source_git_hash="a1b2c3d",
            include_int8=False,
            created_utc="2026-11-28T12:00:00Z",
        )
    )

    # 2. golden/ directory symlink escape
    outside_golden_dir = tmp_path / "outside_golden"
    shutil.copytree(golden_base / "golden", outside_golden_dir)
    pkg_golden_dir_sym = _copy_pkg(golden_base, tmp_path / "golden_dir_symlink_escape")
    shutil.rmtree(pkg_golden_dir_sym / "golden")
    (pkg_golden_dir_sym / "golden").symlink_to(outside_golden_dir)
    r_gdir = validate_package(pkg_golden_dir_sym, check_golden=True)
    assert r_gdir.valid is False
    assert any(
        i.category == "golden" and "escapes package directory" in i.message for i in r_gdir.issues
    )

    # 3. golden/suite.json symlink escape
    outside_suite = tmp_path / "outside_suite.json"
    shutil.copy2(golden_base / "golden" / "suite.json", outside_suite)
    pkg_suite_sym = _copy_pkg(golden_base, tmp_path / "golden_suite_symlink_escape")
    (pkg_suite_sym / "golden" / "suite.json").unlink()
    (pkg_suite_sym / "golden" / "suite.json").symlink_to(outside_suite)
    r_gsuite = validate_package(pkg_suite_sym, check_golden=True)
    assert r_gsuite.valid is False
    assert any(
        i.category == "golden" and "escapes package directory" in i.message for i in r_gsuite.issues
    )

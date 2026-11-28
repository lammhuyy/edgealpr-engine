"""Unit tests for package assembly, upstream input loading, and validate-before-emit."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import pytest

from edgealpr_export.errors import (
    AccuracyGateError,
    InputValidationError,
    PackageValidationError,
)
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.package.assembler import (
    assemble_package,
    serialize_package_manifest_deterministic,
)
from edgealpr_export.package.inputs import derive_eval_dataset_hash
from edgealpr_export.types import PackageRequest

GIT_HASH = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


def _make_request(
    *,
    out_dir: Path,
    exported_detector_dir: Path | None = None,
    quantized_detector_dir: Path | None = None,
    detector_report: Path,
    exported_ocr_dir: Path | None = None,
    quantized_ocr_dir: Path | None = None,
    ocr_report: Path,
    source_git_hash: str | None = GIT_HASH,
    created_utc: str = "2026-11-28T12:00:00Z",
) -> PackageRequest:
    return PackageRequest(
        package_name="edgealpr-eu-plates",
        package_version="1.0.0",
        out_dir=out_dir,
        detector_fp32=(exported_detector_dir / "detector.onnx" if exported_detector_dir else None),
        detector_int8=(
            quantized_detector_dir / "detector.int8.onnx" if quantized_detector_dir else None
        ),
        detector_report=detector_report,
        ocr_fp32=(exported_ocr_dir / "ocr.onnx" if exported_ocr_dir else None),
        ocr_int8=(quantized_ocr_dir / "ocr.int8.onnx" if quantized_ocr_dir else None),
        ocr_report=ocr_report,
        source_git_hash=source_git_hash,
        created_utc=created_utc,
    )


def test_derive_eval_dataset_hash_shared_and_distinct() -> None:
    """Shared hashes pass through verbatim; distinct hashes combine deterministically."""
    h1 = "a" * 64
    h2 = "b" * 64
    assert derive_eval_dataset_hash(h1, h1) == h1
    expected = hashlib.sha256(f"detector:{h1}\nocr:{h2}\n".encode()).hexdigest()
    assert derive_eval_dataset_hash(h1, h2) == expected
    assert derive_eval_dataset_hash(h1, h2) != derive_eval_dataset_hash(h2, h1)


def test_assemble_full_fp32_and_int8_package(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Assembling FP32+INT8 detector and OCR yields a valid 4-model package."""
    out_dir = tmp_path / "pkg_full"
    req = _make_request(
        out_dir=out_dir,
        exported_detector_dir=exported_detector_dir,
        quantized_detector_dir=quantized_detector_dir,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        exported_ocr_dir=exported_ocr_dir,
        quantized_ocr_dir=quantized_ocr_dir,
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
    )
    manifest, report = assemble_package(req)

    assert report.valid is True
    assert report.model_count == 4
    assert [(m.role, m.precision, m.file) for m in manifest.models] == [
        ("detector", "fp32", "detector.onnx"),
        ("detector", "int8", "detector.int8.onnx"),
        ("ocr", "fp32", "ocr.onnx"),
        ("ocr", "int8", "ocr.int8.onnx"),
    ]
    for fname in (
        "manifest.json",
        "detector.onnx",
        "detector.int8.onnx",
        "ocr.onnx",
        "ocr.int8.onnx",
        "charset.txt",
    ):
        assert (out_dir / fname).is_file()


def test_assemble_fp32_only_int8_only_and_mixed_precision(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Packaging supports FP32-only, INT8-only, and mixed precision combinations."""
    det_rep = quantized_detector_dir / "accuracy-report.json"
    ocr_rep = quantized_ocr_dir / "accuracy-report.json"

    fp32_out = tmp_path / "pkg_fp32"
    m_fp32, r_fp32 = assemble_package(
        _make_request(
            out_dir=fp32_out,
            exported_detector_dir=exported_detector_dir,
            detector_report=det_rep,
            exported_ocr_dir=exported_ocr_dir,
            ocr_report=ocr_rep,
        )
    )
    assert r_fp32.valid is True
    assert len(m_fp32.models) == 2
    assert m_fp32.metrics.detector.int8 is None
    assert m_fp32.metrics.ocr.int8 is None

    int8_out = tmp_path / "pkg_int8"
    m_int8, r_int8 = assemble_package(
        _make_request(
            out_dir=int8_out,
            quantized_detector_dir=quantized_detector_dir,
            detector_report=det_rep,
            quantized_ocr_dir=quantized_ocr_dir,
            ocr_report=ocr_rep,
        )
    )
    assert r_int8.valid is True
    assert len(m_int8.models) == 2
    assert m_int8.metrics.detector.int8 is not None
    assert m_int8.metrics.ocr.int8 is not None

    mixed_out = tmp_path / "pkg_mixed"
    m_mixed, r_mixed = assemble_package(
        _make_request(
            out_dir=mixed_out,
            exported_detector_dir=exported_detector_dir,
            detector_report=det_rep,
            quantized_ocr_dir=quantized_ocr_dir,
            ocr_report=ocr_rep,
        )
    )
    assert r_mixed.valid is True
    assert [(m.role, m.precision) for m in m_mixed.models] == [
        ("detector", "fp32"),
        ("ocr", "int8"),
    ]
    assert m_mixed.metrics.detector.int8 is None
    assert m_mixed.metrics.ocr.int8 is not None


def test_validate_before_emit_leaves_out_untouched_on_staging_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """When staging validation fails, nothing is created or modified in --out."""
    from edgealpr_export.types import ValidationIssue, ValidationReport

    def _failing_validate(*args: Any, **kwargs: Any) -> ValidationReport:
        return ValidationReport(
            package_dir=args[0],
            valid=False,
            issues=(
                ValidationIssue(
                    category="schema",
                    path="manifest.json",
                    message="Simulated staging failure",
                ),
            ),
        )

    monkeypatch.setattr("edgealpr_export.package.assembler.validate_package", _failing_validate)

    fresh_out = tmp_path / "never_created"
    req = _make_request(
        out_dir=fresh_out,
        exported_detector_dir=exported_detector_dir,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        exported_ocr_dir=exported_ocr_dir,
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
    )
    with pytest.raises(PackageValidationError, match="Simulated staging failure"):
        assemble_package(req)
    assert not fresh_out.exists()

    # Existing output directory must also remain untouched
    existing_out = tmp_path / "existing_pkg"
    existing_out.mkdir()
    sentinel = existing_out / "manifest.json"
    sentinel.write_text(json.dumps({"keep": True}), encoding="utf-8")
    req_existing = _make_request(
        out_dir=existing_out,
        exported_detector_dir=exported_detector_dir,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        exported_ocr_dir=exported_ocr_dir,
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
    )
    with pytest.raises(PackageValidationError):
        assemble_package(req_existing)
    assert json.loads(sentinel.read_text(encoding="utf-8")) == {"keep": True}


def test_assemble_package_is_deterministic_across_repeated_runs(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Repeated package assembly emits identical file hashes and manifests excluding created_utc."""
    out_a = tmp_path / "det_a"
    out_b = tmp_path / "det_b"

    m_a, _ = assemble_package(
        _make_request(
            out_dir=out_a,
            exported_detector_dir=exported_detector_dir,
            quantized_detector_dir=quantized_detector_dir,
            detector_report=quantized_detector_dir / "accuracy-report.json",
            exported_ocr_dir=exported_ocr_dir,
            quantized_ocr_dir=quantized_ocr_dir,
            ocr_report=quantized_ocr_dir / "accuracy-report.json",
            created_utc="2026-11-28T01:00:00Z",
        )
    )
    m_b, _ = assemble_package(
        _make_request(
            out_dir=out_b,
            exported_detector_dir=exported_detector_dir,
            quantized_detector_dir=quantized_detector_dir,
            detector_report=quantized_detector_dir / "accuracy-report.json",
            exported_ocr_dir=exported_ocr_dir,
            quantized_ocr_dir=quantized_ocr_dir,
            ocr_report=quantized_ocr_dir / "accuracy-report.json",
            created_utc="2026-11-28T02:00:00Z",
        )
    )

    assert serialize_package_manifest_deterministic(
        m_a
    ) == serialize_package_manifest_deterministic(m_b)
    for fname in (
        "detector.onnx",
        "detector.int8.onnx",
        "ocr.onnx",
        "ocr.int8.onnx",
        "charset.txt",
    ):
        assert compute_sha256(out_a / fname) == compute_sha256(out_b / fname)


def test_package_rejects_gate_failed_int8_and_preserves_existing_out(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Non-releasable INT8 reports raise AccuracyGateError and leave existing --out untouched."""
    bad_report = tmp_path / "failed_report.json"
    report_data = json.loads(
        (quantized_detector_dir / "accuracy-report.json").read_text(encoding="utf-8")
    )
    report_data["releasable"] = False
    report_data["gate"]["passed"] = False
    bad_report.write_text(json.dumps(report_data), encoding="utf-8")

    existing_out = tmp_path / "existing_keep"
    existing_out.mkdir()
    sentinel = existing_out / "keep.txt"
    sentinel.write_text("do-not-touch", encoding="utf-8")

    req = _make_request(
        out_dir=existing_out,
        exported_detector_dir=exported_detector_dir,
        quantized_detector_dir=quantized_detector_dir,
        detector_report=bad_report,
        exported_ocr_dir=exported_ocr_dir,
        quantized_ocr_dir=quantized_ocr_dir,
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
    )
    with pytest.raises(AccuracyGateError, match="accuracy gate did not pass"):
        assemble_package(req)
    assert sentinel.read_text(encoding="utf-8") == "do-not-touch"
    assert not (existing_out / "manifest.json").exists()


def test_package_rejects_hash_mismatches_conflicting_charsets_bad_metadata_and_missing_git(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Negative provenance, hash, charset, and git resolution checks raise typed errors."""
    # 1. Invalid package name & semver
    with pytest.raises(ValueError, match="package_name"):
        PackageRequest(
            package_name="INVALID_UPPERCASE",
            package_version="1.0.0",
            out_dir=tmp_path / "x",
            detector_fp32=exported_detector_dir / "detector.onnx",
            ocr_fp32=exported_ocr_dir / "ocr.onnx",
        )
    with pytest.raises(ValueError, match="package_version"):
        PackageRequest(
            package_name="valid-name",
            package_version="not-semver",
            out_dir=tmp_path / "x",
            detector_fp32=exported_detector_dir / "detector.onnx",
            ocr_fp32=exported_ocr_dir / "ocr.onnx",
        )

    # 2. Missing git hash outside a git repository
    non_git_dir = tmp_path / "no_git"
    non_git_dir.mkdir()
    req_no_git = _make_request(
        out_dir=tmp_path / "out_no_git",
        exported_detector_dir=exported_detector_dir,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        exported_ocr_dir=exported_ocr_dir,
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
        source_git_hash=None,
    )
    with pytest.raises(InputValidationError, match="Unable to detect git commit hash"):
        assemble_package(req_no_git, repo_dir=non_git_dir)

    # 3. Report SHA-256 mismatch against ONNX
    bad_hash_report = tmp_path / "mismatch_report.json"
    rep = json.loads((quantized_detector_dir / "accuracy-report.json").read_text(encoding="utf-8"))
    rep["fp32_model_sha256"] = "f" * 64
    bad_hash_report.write_text(json.dumps(rep), encoding="utf-8")
    with pytest.raises(PackageValidationError, match="does not match accuracy report"):
        assemble_package(
            _make_request(
                out_dir=tmp_path / "out_bad_hash",
                exported_detector_dir=exported_detector_dir,
                detector_report=bad_hash_report,
                exported_ocr_dir=exported_ocr_dir,
                ocr_report=quantized_ocr_dir / "accuracy-report.json",
            )
        )

    # 4. Conflicting FP32 and INT8 OCR charset contents
    import shutil

    alt_ocr_dir = tmp_path / "alt_ocr"
    shutil.copytree(quantized_ocr_dir, alt_ocr_dir)
    alt_charset = alt_ocr_dir / "charset.txt"
    lines = alt_charset.read_text(encoding="utf-8").splitlines()
    lines[-1] = "?"
    alt_charset.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(PackageValidationError, match="Conflicting charset.txt contents"):
        assemble_package(
            _make_request(
                out_dir=tmp_path / "out_conflict_charset",
                exported_detector_dir=exported_detector_dir,
                detector_report=quantized_detector_dir / "accuracy-report.json",
                exported_ocr_dir=exported_ocr_dir,
                quantized_ocr_dir=alt_ocr_dir,
                ocr_report=alt_ocr_dir / "accuracy-report.json",
            )
        )

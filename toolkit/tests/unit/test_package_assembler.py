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
    ManifestValidationError,
    PackageValidationError,
)
from edgealpr_export.manifest_fragment.builder import LoadedInt8Fragment, load_int8_fragment
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.package.assembler import (
    assemble_package,
    serialize_package_manifest_deterministic,
)
from edgealpr_export.package.inputs import derive_eval_dataset_hash
from edgealpr_export.types import AccuracyGateResult, PackageRequest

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


def test_package_rejects_int8_fragment_metric_mismatch_and_preexisting_engine_files(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """INT8 fragment/report metric mismatches and pre-existing .engine/.plan files are rejected."""
    frag_path = quantized_detector_dir / "manifest.int8.fragment.json"
    base_frag = json.loads(frag_path.read_text(encoding="utf-8"))

    # 1. fp32_metrics mismatch between INT8 fragment and report
    bad_fp32_frag = tmp_path / "bad_fp32_metrics.int8.fragment.json"
    frag_fp32 = json.loads(json.dumps(base_frag))
    frag_fp32["metrics"]["fp32"]["map_50"] = (
        0.0 if frag_fp32["metrics"]["fp32"]["map_50"] > 0.5 else 1.0
    )
    bad_fp32_frag.write_text(json.dumps(frag_fp32), encoding="utf-8")
    out_fp32_mismatch = tmp_path / "out_fp32_metric_mismatch"
    req_fp32 = PackageRequest(
        package_name="edgealpr-eu-plates",
        package_version="1.0.0",
        out_dir=out_fp32_mismatch,
        detector_fp32=exported_detector_dir / "detector.onnx",
        detector_int8=quantized_detector_dir / "detector.int8.onnx",
        detector_int8_fragment=bad_fp32_frag,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        ocr_fp32=exported_ocr_dir / "ocr.onnx",
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
        source_git_hash=GIT_HASH,
        created_utc="2026-11-28T12:00:00Z",
    )
    with pytest.raises(PackageValidationError, match="fp32_metrics mismatch"):
        assemble_package(req_fp32)
    assert not out_fp32_mismatch.exists()

    # 2. int8_metrics mismatch between INT8 fragment and report
    bad_int8_frag = tmp_path / "bad_int8_metrics.int8.fragment.json"
    frag_int8 = json.loads(json.dumps(base_frag))
    frag_int8["metrics"]["int8"]["map_50"] = (
        0.0 if frag_int8["metrics"]["int8"]["map_50"] > 0.5 else 1.0
    )
    bad_int8_frag.write_text(json.dumps(frag_int8), encoding="utf-8")
    out_int8_mismatch = tmp_path / "out_int8_metric_mismatch"
    req_int8 = PackageRequest(
        package_name="edgealpr-eu-plates",
        package_version="1.0.0",
        out_dir=out_int8_mismatch,
        detector_fp32=exported_detector_dir / "detector.onnx",
        detector_int8=quantized_detector_dir / "detector.int8.onnx",
        detector_int8_fragment=bad_int8_frag,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        ocr_fp32=exported_ocr_dir / "ocr.onnx",
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
        source_git_hash=GIT_HASH,
        created_utc="2026-11-28T12:00:00Z",
    )
    with pytest.raises(PackageValidationError, match="int8_metrics mismatch"):
        assemble_package(req_int8)
    assert not out_int8_mismatch.exists()

    # 3. Pre-existing .engine / .plan files in --out rejected before commit
    dirty_out = tmp_path / "dirty_out"
    dirty_out.mkdir()
    (dirty_out / "stale.engine").write_bytes(b"trt")
    (dirty_out / "sub").mkdir()
    (dirty_out / "sub" / "stale.plan").write_bytes(b"trt")
    req_dirty = _make_request(
        out_dir=dirty_out,
        exported_detector_dir=exported_detector_dir,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        exported_ocr_dir=exported_ocr_dir,
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
    )
    with pytest.raises(PackageValidationError, match="Forbidden TensorRT engine artifact"):
        assemble_package(req_dirty)
    assert not (dirty_out / "manifest.json").exists()


def test_package_explicit_charset_override_without_sibling_charset(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Explicit charset_path overrides missing or invalid sibling charset.txt files."""
    import shutil

    from edgealpr_export.validate.validator import validate_package

    ocr_fp32_no_cs = tmp_path / "ocr_fp32_no_cs"
    shutil.copytree(exported_ocr_dir, ocr_fp32_no_cs)
    (ocr_fp32_no_cs / "charset.txt").unlink()

    ocr_int8_bad_cs = tmp_path / "ocr_int8_bad_cs"
    shutil.copytree(quantized_ocr_dir, ocr_int8_bad_cs)
    (ocr_int8_bad_cs / "charset.txt").write_text("", encoding="utf-8")

    orig_tokens = (exported_ocr_dir / "charset.txt").read_text(encoding="utf-8").splitlines()
    override_charset = tmp_path / "external" / "custom_charset.txt"
    override_charset.parent.mkdir(parents=True, exist_ok=True)
    override_charset.write_text("\n".join([*orig_tokens[:-1], "?"]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "pkg_charset_override"
    req = PackageRequest(
        package_name="edgealpr-charset-override",
        package_version="1.0.0",
        out_dir=out_dir,
        detector_fp32=exported_detector_dir / "detector.onnx",
        detector_report=quantized_detector_dir / "accuracy-report.json",
        ocr_fp32=ocr_fp32_no_cs / "ocr.onnx",
        ocr_int8=ocr_int8_bad_cs / "ocr.int8.onnx",
        ocr_report=ocr_int8_bad_cs / "accuracy-report.json",
        charset_path=override_charset,
        source_git_hash=GIT_HASH,
        created_utc="2026-11-28T12:00:00Z",
    )
    _, report = assemble_package(req)
    assert report.valid is True
    assert (out_dir / "charset.txt").read_bytes() == override_charset.read_bytes()
    assert validate_package(out_dir).valid is True

    bad_override = tmp_path / "external" / "bad_charset.txt"
    bad_override.write_text("-\n0\n", encoding="utf-8")
    bad_out = tmp_path / "pkg_bad_charset_override"
    req_bad = PackageRequest(
        package_name="edgealpr-charset-override",
        package_version="1.0.0",
        out_dir=bad_out,
        detector_fp32=exported_detector_dir / "detector.onnx",
        detector_report=quantized_detector_dir / "accuracy-report.json",
        ocr_fp32=ocr_fp32_no_cs / "ocr.onnx",
        ocr_report=ocr_int8_bad_cs / "accuracy-report.json",
        charset_path=bad_override,
        source_git_hash=GIT_HASH,
        created_utc="2026-11-28T12:00:00Z",
    )
    with pytest.raises(PackageValidationError, match="charset length"):
        assemble_package(req_bad)
    assert not bad_out.exists()


def test_loaded_int8_fragment_enforces_gate_role_and_releasable_invariants(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """LoadedInt8Fragment and load_int8_fragment enforce gate.role, gate.passed, and releasable."""
    det_int8_onnx = quantized_detector_dir / "detector.int8.onnx"
    det_frag_path = quantized_detector_dir / "manifest.int8.fragment.json"

    loaded = load_int8_fragment(det_int8_onnx, det_frag_path)
    assert loaded.gate.role == loaded.model.role == "detector"
    assert loaded.gate.passed is True
    assert loaded.releasable is True

    mismatched_gate = AccuracyGateResult(
        role="ocr",
        metric_name="plate_exact_match",
        fp32_value=loaded.gate.fp32_value,
        int8_value=loaded.gate.int8_value,
        observed_drop=loaded.gate.observed_drop,
        max_allowed_drop=loaded.gate.max_allowed_drop,
        passed=True,
    )
    with pytest.raises(ValueError, match=r"gate\.role"):
        LoadedInt8Fragment(
            fragment_path=loaded.fragment_path,
            model_path=loaded.model_path,
            model=loaded.model,
            source_git_hash=loaded.source_git_hash,
            eval_dataset_hash=loaded.eval_dataset_hash,
            fp32_metrics=loaded.fp32_metrics,
            int8_metrics=loaded.int8_metrics,
            gate=mismatched_gate,
            releasable=True,
            fp32_model_sha256=loaded.fp32_model_sha256,
        )

    failed_gate = AccuracyGateResult(
        role="detector",
        metric_name="map_50",
        fp32_value=loaded.gate.fp32_value,
        int8_value=loaded.gate.int8_value,
        observed_drop=loaded.gate.observed_drop,
        max_allowed_drop=loaded.gate.max_allowed_drop,
        passed=False,
    )
    with pytest.raises(ValueError, match=r"gate\.passed"):
        LoadedInt8Fragment(
            fragment_path=loaded.fragment_path,
            model_path=loaded.model_path,
            model=loaded.model,
            source_git_hash=loaded.source_git_hash,
            eval_dataset_hash=loaded.eval_dataset_hash,
            fp32_metrics=loaded.fp32_metrics,
            int8_metrics=loaded.int8_metrics,
            gate=failed_gate,
            releasable=True,
            fp32_model_sha256=loaded.fp32_model_sha256,
        )

    with pytest.raises(ValueError, match="releasable"):
        LoadedInt8Fragment(
            fragment_path=loaded.fragment_path,
            model_path=loaded.model_path,
            model=loaded.model,
            source_git_hash=loaded.source_git_hash,
            eval_dataset_hash=loaded.eval_dataset_hash,
            fp32_metrics=loaded.fp32_metrics,
            int8_metrics=loaded.int8_metrics,
            gate=loaded.gate,
            releasable=False,
            fp32_model_sha256=loaded.fp32_model_sha256,
        )

    bad_frag = tmp_path / "mismatched_gate_role.int8.fragment.json"
    frag_payload = json.loads(det_frag_path.read_text(encoding="utf-8"))
    frag_payload["gate"]["role"] = "ocr"
    bad_frag.write_text(json.dumps(frag_payload), encoding="utf-8")

    with pytest.raises(ManifestValidationError, match=r"gate\.role"):
        load_int8_fragment(det_int8_onnx, bad_frag)

    out_dir = tmp_path / "out_bad_gate_role"
    req = PackageRequest(
        package_name="edgealpr-bad-gate-role",
        package_version="1.0.0",
        out_dir=out_dir,
        detector_fp32=exported_detector_dir / "detector.onnx",
        detector_int8=det_int8_onnx,
        detector_int8_fragment=bad_frag,
        detector_report=quantized_detector_dir / "accuracy-report.json",
        ocr_fp32=exported_ocr_dir / "ocr.onnx",
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
        source_git_hash=GIT_HASH,
        created_utc="2026-11-28T12:00:00Z",
    )
    with pytest.raises(ManifestValidationError, match=r"gate\.role"):
        assemble_package(req)
    assert not out_dir.exists()

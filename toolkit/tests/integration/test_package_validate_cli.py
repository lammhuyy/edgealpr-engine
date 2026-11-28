"""CLI integration tests for `edgealpr-export package` (and downstream subcommands)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from edgealpr_export.cli import app

GIT_HASH = "a1b2c3d4e5f60718293a4b5c6d7e8f9012345678"


def test_package_cli_full_fp32_only_and_int8_only(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """`edgealpr-export package` succeeds for full, FP32-only, and INT8-only packages."""
    runner = CliRunner()

    # 1. Full FP32 + INT8 into non-existent nested --out
    full_dir = tmp_path / "nested" / "pkg_full"
    res_full = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-eu-plates",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-int8",
            str(quantized_detector_dir / "detector.int8.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-int8",
            str(quantized_ocr_dir / "ocr.int8.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--created-utc",
            "2026-11-28T12:00:00Z",
            "--out",
            str(full_dir),
        ],
    )
    assert res_full.exit_code == 0, res_full.output
    assert "Packaged edgealpr-eu-plates@1.0.0" in res_full.stdout
    manifest = json.loads((full_dir / "manifest.json").read_text(encoding="utf-8"))
    assert len(manifest["models"]) == 4

    # 2. FP32-only
    fp32_dir = tmp_path / "pkg_fp32"
    res_fp32 = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-fp32-only",
            "--version",
            "0.2.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(fp32_dir),
        ],
    )
    assert res_fp32.exit_code == 0, res_fp32.output
    assert (fp32_dir / "detector.onnx").is_file()
    assert not (fp32_dir / "detector.int8.onnx").exists()

    # 3. INT8-only
    int8_dir = tmp_path / "pkg_int8"
    res_int8 = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-int8-only",
            "--version",
            "0.3.0",
            "--detector-int8",
            str(quantized_detector_dir / "detector.int8.onnx"),
            "--ocr-int8",
            str(quantized_ocr_dir / "ocr.int8.onnx"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(int8_dir),
        ],
    )
    assert res_int8.exit_code == 0, res_int8.output
    assert (int8_dir / "detector.int8.onnx").is_file()
    assert not (int8_dir / "detector.onnx").exists()


def test_package_cli_validation_failure_emits_zero_files(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Corrupting a fragment before packaging causes non-zero exit and emits nothing."""
    bad_frag = tmp_path / "bad_det_frag.json"
    frag_data = json.loads(
        (exported_detector_dir / "manifest.fragment.json").read_text(encoding="utf-8")
    )
    frag_data["model"]["sha256"] = "0" * 64
    bad_frag.write_text(json.dumps(frag_data), encoding="utf-8")

    out_dir = tmp_path / "should_not_exist"
    res = CliRunner().invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-bad",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-fp32-fragment",
            str(bad_frag),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 1
    assert "SHA-256 mismatch" in res.output
    assert not out_dir.exists()


def test_validate_cli_passes_and_fails_with_specific_messages(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """`edgealpr-export validate <dir>` passes valid packages and diagnoses each defect."""
    import shutil

    runner = CliRunner()
    valid_dir = tmp_path / "valid_pkg"
    pkg_res = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-cli-val",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-int8",
            str(quantized_detector_dir / "detector.int8.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-int8",
            str(quantized_ocr_dir / "ocr.int8.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(valid_dir),
        ],
    )
    assert pkg_res.exit_code == 0, pkg_res.output

    # 1. Valid package -> exit 0
    val_ok = runner.invoke(app, ["validate", str(valid_dir)])
    assert val_ok.exit_code == 0, val_ok.output
    assert "VALID:" in val_ok.stdout
    assert "edgealpr-cli-val@1.0.0" in val_ok.stdout

    # 2. Corrupted file hash -> exit 1 naming file & expected/actual SHA-256
    corrupt_dir = tmp_path / "corrupt_hash_cli"
    shutil.copytree(valid_dir, corrupt_dir)
    manifest = json.loads((corrupt_dir / "manifest.json").read_text(encoding="utf-8"))
    expected_sha = manifest["models"][0]["sha256"]
    det_file = corrupt_dir / "detector.onnx"
    det_file.write_bytes(det_file.read_bytes() + b"\xff")

    val_hash = runner.invoke(app, ["validate", str(corrupt_dir)])
    assert val_hash.exit_code == 1
    assert "detector.onnx" in val_hash.output
    assert expected_sha in val_hash.output

    # 3. Removed required field -> exit 1 naming field
    missing_field_dir = tmp_path / "missing_field_cli"
    shutil.copytree(valid_dir, missing_field_dir)
    m_missing = json.loads((missing_field_dir / "manifest.json").read_text(encoding="utf-8"))
    del m_missing["source_git_hash"]
    (missing_field_dir / "manifest.json").write_text(json.dumps(m_missing), encoding="utf-8")

    val_missing = runner.invoke(app, ["validate", str(missing_field_dir)])
    assert val_missing.exit_code == 1
    assert "source_git_hash" in val_missing.output

    # 4. Missing referenced file + forbidden .engine file -> exit 1
    missing_file_dir = tmp_path / "missing_file_cli"
    shutil.copytree(valid_dir, missing_file_dir)
    (missing_file_dir / "ocr.int8.onnx").unlink()
    (missing_file_dir / "detector.engine").write_bytes(b"trt")

    val_file = runner.invoke(app, ["validate", str(missing_file_dir)])
    assert val_file.exit_code == 1
    assert "ocr.int8.onnx" in val_file.output
    assert "detector.engine" in val_file.output

    # 5. Nonexistent directory -> exit 2
    val_noexist = runner.invoke(app, ["validate", str(tmp_path / "does_not_exist")])
    assert val_noexist.exit_code == 2


def test_golden_cli_with_and_without_int8_passes_validate(tmp_path: Path) -> None:
    """`edgealpr-export golden` emits compact fixture passing `validate` for FP32 and FP32+INT8."""
    runner = CliRunner()

    full_golden = tmp_path / "golden_full"
    res_full = runner.invoke(
        app,
        [
            "golden",
            "--out",
            str(full_golden),
            "--source-git-hash",
            GIT_HASH,
            "--created-utc",
            "2026-11-28T12:00:00Z",
        ],
    )
    assert res_full.exit_code == 0, res_full.output
    assert "models=4, cases=4" in res_full.stdout

    val_full = runner.invoke(app, ["validate", str(full_golden)])
    assert val_full.exit_code == 0, val_full.output
    assert "golden_cases=4" in val_full.stdout

    fp32_golden = tmp_path / "golden_fp32"
    res_fp32 = runner.invoke(
        app,
        [
            "golden",
            "--out",
            str(fp32_golden),
            "--no-include-int8",
            "--source-git-hash",
            GIT_HASH,
            "--created-utc",
            "2026-11-28T12:00:00Z",
        ],
    )
    assert res_fp32.exit_code == 0, res_fp32.output
    assert "models=2, cases=2" in res_fp32.stdout

    val_fp32 = runner.invoke(app, ["validate", str(fp32_golden)])
    assert val_fp32.exit_code == 0, val_fp32.output
    assert "golden_cases=2" in val_fp32.stdout


def test_package_and_golden_cli_double_run_determinism(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Double CLI runs produce identical artifact hashes and manifests excluding created_utc."""
    from edgealpr_export.manifest_fragment.provenance import compute_sha256

    runner = CliRunner()
    pkg1 = tmp_path / "pkg_det_1"
    pkg2 = tmp_path / "pkg_det_2"
    for out_dir, ts in ((pkg1, "2026-11-28T01:00:00Z"), (pkg2, "2026-11-28T02:00:00Z")):
        res = runner.invoke(
            app,
            [
                "package",
                "--name",
                "edgealpr-det-check",
                "--version",
                "1.0.0",
                "--detector-fp32",
                str(exported_detector_dir / "detector.onnx"),
                "--detector-int8",
                str(quantized_detector_dir / "detector.int8.onnx"),
                "--detector-report",
                str(quantized_detector_dir / "accuracy-report.json"),
                "--ocr-fp32",
                str(exported_ocr_dir / "ocr.onnx"),
                "--ocr-int8",
                str(quantized_ocr_dir / "ocr.int8.onnx"),
                "--ocr-report",
                str(quantized_ocr_dir / "accuracy-report.json"),
                "--source-git-hash",
                GIT_HASH,
                "--created-utc",
                ts,
                "--out",
                str(out_dir),
            ],
        )
        assert res.exit_code == 0, res.output

    for fname in (
        "detector.onnx",
        "detector.int8.onnx",
        "ocr.onnx",
        "ocr.int8.onnx",
        "charset.txt",
    ):
        assert compute_sha256(pkg1 / fname) == compute_sha256(pkg2 / fname)

    m1 = json.loads((pkg1 / "manifest.json").read_text(encoding="utf-8"))
    m2 = json.loads((pkg2 / "manifest.json").read_text(encoding="utf-8"))
    m1.pop("created_utc")
    m2.pop("created_utc")
    assert json.dumps(m1, sort_keys=True) == json.dumps(m2, sort_keys=True)

    g1 = tmp_path / "golden_det_1"
    g2 = tmp_path / "golden_det_2"
    for out_dir, ts in ((g1, "2026-11-28T01:00:00Z"), (g2, "2026-11-28T02:00:00Z")):
        res_g = runner.invoke(
            app,
            [
                "golden",
                "--out",
                str(out_dir),
                "--source-git-hash",
                GIT_HASH,
                "--created-utc",
                ts,
            ],
        )
        assert res_g.exit_code == 0, res_g.output

    assert (g1 / "golden" / "suite.json").read_bytes() == (
        g2 / "golden" / "suite.json"
    ).read_bytes()
    gm1 = json.loads((g1 / "manifest.json").read_text(encoding="utf-8"))
    gm2 = json.loads((g2 / "manifest.json").read_text(encoding="utf-8"))
    gm1.pop("created_utc")
    gm2.pop("created_utc")
    assert json.dumps(gm1, sort_keys=True) == json.dumps(gm2, sort_keys=True)


def test_package_cli_gate_fail_bad_metadata_missing_git_and_no_forbidden_artifacts(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """CLI exits 4 on non-releasable INT8, 2 on invalid metadata/git, and emits zero TRT files."""
    runner = CliRunner()

    # 1. Non-releasable INT8 report -> exit 4
    failed_rep = tmp_path / "failed_report.json"
    rep_data = json.loads(
        (quantized_detector_dir / "accuracy-report.json").read_text(encoding="utf-8")
    )
    rep_data["releasable"] = False
    rep_data["gate"]["passed"] = False
    failed_rep.write_text(json.dumps(rep_data), encoding="utf-8")

    out_gate = tmp_path / "out_gate_fail"
    res_gate = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-gate-fail",
            "--version",
            "1.0.0",
            "--detector-int8",
            str(quantized_detector_dir / "detector.int8.onnx"),
            "--detector-report",
            str(failed_rep),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(out_gate),
        ],
    )
    assert res_gate.exit_code == 4
    assert not out_gate.exists()

    # 2. Invalid package name -> exit 2
    res_bad_name = runner.invoke(
        app,
        [
            "package",
            "--name",
            "InvalidName",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(tmp_path / "out_bad_name"),
        ],
    )
    assert res_bad_name.exit_code == 2

    # 3. Outside git repo without --source-git-hash -> exit 2
    non_git = tmp_path / "non_git_cwd"
    non_git.mkdir()
    monkeypatch.chdir(non_git)
    res_no_git = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-no-git",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--out",
            str(tmp_path / "out_no_git"),
        ],
    )
    assert res_no_git.exit_code == 2

    # 4. Path-escaping charset_file in fragment -> exit 1
    bad_ocr_frag = tmp_path / "bad_ocr_frag.json"
    frag_data = json.loads(
        (exported_ocr_dir / "manifest.fragment.json").read_text(encoding="utf-8")
    )
    frag_data["model"]["postprocess"]["charset_file"] = "../escape.txt"
    bad_ocr_frag.write_text(json.dumps(frag_data), encoding="utf-8")
    res_trav = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-trav",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-fp32-fragment",
            str(bad_ocr_frag),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(tmp_path / "out_trav"),
        ],
    )
    assert res_trav.exit_code == 1

    # 5. Valid package never emits .engine, .plan, or signature files
    ok_pkg = tmp_path / "clean_pkg"
    res_ok = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-clean",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(exported_ocr_dir / "ocr.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--source-git-hash",
            GIT_HASH,
            "--out",
            str(ok_pkg),
        ],
    )
    assert res_ok.exit_code == 0, res_ok.output
    for pattern in ("*.engine", "*.plan", "*.sig", "*.asc"):
        assert list(ok_pkg.rglob(pattern)) == []


def test_package_cli_explicit_charset_override_without_sibling_charset(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """`edgealpr-export package --charset` succeeds even when sibling charset.txt is absent."""
    import shutil

    runner = CliRunner()
    ocr_no_charset = tmp_path / "ocr_no_charset"
    shutil.copytree(exported_ocr_dir, ocr_no_charset)
    (ocr_no_charset / "charset.txt").unlink()

    orig_tokens = (exported_ocr_dir / "charset.txt").read_text(encoding="utf-8").splitlines()
    custom_charset = tmp_path / "external" / "custom_charset.txt"
    custom_charset.parent.mkdir(parents=True, exist_ok=True)
    custom_charset.write_text("\n".join([*orig_tokens[:-1], "?"]) + "\n", encoding="utf-8")

    out_dir = tmp_path / "pkg_cli_charset_override"
    res = runner.invoke(
        app,
        [
            "package",
            "--name",
            "edgealpr-cli-charset",
            "--version",
            "1.0.0",
            "--detector-fp32",
            str(exported_detector_dir / "detector.onnx"),
            "--detector-report",
            str(quantized_detector_dir / "accuracy-report.json"),
            "--ocr-fp32",
            str(ocr_no_charset / "ocr.onnx"),
            "--ocr-report",
            str(quantized_ocr_dir / "accuracy-report.json"),
            "--charset",
            str(custom_charset),
            "--source-git-hash",
            GIT_HASH,
            "--created-utc",
            "2026-11-28T12:00:00Z",
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    assert (out_dir / "charset.txt").read_bytes() == custom_charset.read_bytes()

    val_res = runner.invoke(app, ["validate", str(out_dir)])
    assert val_res.exit_code == 0, val_res.output

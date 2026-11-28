"""Contract tests validating assembled packages against monorepo Contract A 0.1.0."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker

from edgealpr_export.package.assembler import assemble_package
from edgealpr_export.types import PackageRequest
from edgealpr_export.validate.validator import validate_package

TOOLKIT_ROOT = Path(__file__).resolve().parents[2]
MONOREPO_ROOT = TOOLKIT_ROOT.parent
CONTRACT_DIR = MONOREPO_ROOT / "contracts" / "model-package"


def test_assembled_package_conforms_to_monorepo_contract_and_validator(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """Packaged manifest.json passes monorepo manifest.schema.json and validate_manifest.py."""
    pkg_dir = tmp_path / "contract_pkg"
    req = PackageRequest(
        package_name="edgealpr-contract-test",
        package_version="0.1.0",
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

    schema: dict[str, Any] = json.loads(
        (CONTRACT_DIR / "manifest.schema.json").read_text(encoding="utf-8")
    )
    manifest: dict[str, Any] = json.loads((pkg_dir / "manifest.json").read_text(encoding="utf-8"))
    errors = list(
        Draft202012Validator(schema, format_checker=FormatChecker()).iter_errors(manifest)
    )
    assert errors == []

    proc = subprocess.run(
        [
            sys.executable,
            str(CONTRACT_DIR / "validate_manifest.py"),
            "--verify-files",
            str(pkg_dir / "manifest.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout
    assert "VALID:" in proc.stdout


def test_package_validator_agrees_with_standalone_contract_validator(
    tmp_path: Path,
    exported_detector_dir: Path,
    quantized_detector_dir: Path,
    exported_ocr_dir: Path,
    quantized_ocr_dir: Path,
) -> None:
    """validate_package agrees with validate_manifest.py on valid and defective packages."""
    base_pkg = tmp_path / "base_pkg"
    req = PackageRequest(
        package_name="edgealpr-parity-val",
        package_version="0.1.0",
        out_dir=base_pkg,
        detector_fp32=exported_detector_dir / "detector.onnx",
        detector_int8=quantized_detector_dir / "detector.int8.onnx",
        detector_report=quantized_detector_dir / "accuracy-report.json",
        ocr_fp32=exported_ocr_dir / "ocr.onnx",
        ocr_int8=quantized_ocr_dir / "ocr.int8.onnx",
        ocr_report=quantized_ocr_dir / "accuracy-report.json",
        source_git_hash="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
        created_utc="2026-11-28T12:00:00Z",
    )
    assemble_package(req)

    def _run_standalone(pkg: Path) -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            [
                sys.executable,
                str(CONTRACT_DIR / "validate_manifest.py"),
                "--verify-files",
                str(pkg / "manifest.json"),
            ],
            capture_output=True,
            text=True,
            check=False,
        )

    assert validate_package(base_pkg).valid is True
    assert _run_standalone(base_pkg).returncode == 0

    # Corrupt hash
    corrupt_pkg = tmp_path / "corrupt_hash_pkg"
    shutil.copytree(base_pkg, corrupt_pkg)
    (corrupt_pkg / "ocr.onnx").write_bytes((corrupt_pkg / "ocr.onnx").read_bytes() + b"\x01")
    assert validate_package(corrupt_pkg).valid is False
    assert _run_standalone(corrupt_pkg).returncode == 1

    # Remove required field
    missing_pkg = tmp_path / "missing_field_pkg"
    shutil.copytree(base_pkg, missing_pkg)
    manifest = json.loads((missing_pkg / "manifest.json").read_text(encoding="utf-8"))
    del manifest["source_git_hash"]
    (missing_pkg / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    assert validate_package(missing_pkg).valid is False
    assert _run_standalone(missing_pkg).returncode == 1

    # Forbidden .engine file
    engine_pkg = tmp_path / "engine_pkg"
    shutil.copytree(base_pkg, engine_pkg)
    (engine_pkg / "detector.engine").write_bytes(b"engine")
    assert validate_package(engine_pkg).valid is False
    assert _run_standalone(engine_pkg).returncode == 1


def test_golden_package_conforms_to_contract_and_suite_schema(tmp_path: Path) -> None:
    """Generated golden fixture passes Contract A schema, validate_manifest.py, and suite schema."""
    from edgealpr_export.golden.generator import generate_golden_package
    from edgealpr_export.types import GoldenRequest

    golden_dir = tmp_path / "golden_contract"
    _, _, report = generate_golden_package(
        GoldenRequest(
            out_dir=golden_dir,
            source_git_hash="a1b2c3d4e5f60718293a4b5c6d7e8f9012345678",
            include_int8=True,
            created_utc="2026-11-28T12:00:00Z",
        )
    )
    assert report.valid is True

    proc = subprocess.run(
        [
            sys.executable,
            str(CONTRACT_DIR / "validate_manifest.py"),
            "--verify-files",
            str(golden_dir / "manifest.json"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr + proc.stdout

    suite_schema: dict[str, Any] = json.loads(
        (
            TOOLKIT_ROOT
            / "specs"
            / "003-packaging-validation"
            / "contracts"
            / "golden-suite.schema.json"
        ).read_text(encoding="utf-8")
    )
    suite_data: dict[str, Any] = json.loads(
        (golden_dir / "golden" / "suite.json").read_text(encoding="utf-8")
    )
    assert (
        list(
            Draft202012Validator(suite_schema, format_checker=FormatChecker()).iter_errors(
                suite_data
            )
        )
        == []
    )


def test_bundled_package_and_golden_schemas_are_byte_identical_to_canonical() -> None:
    """Bundled manifest and golden-suite schemas stay byte-identical to canonical contracts."""
    bundled_dir = TOOLKIT_ROOT / "src" / "edgealpr_export" / "manifest_fragment" / "schemas"
    assert (bundled_dir / "manifest.schema.json").read_bytes() == (
        CONTRACT_DIR / "manifest.schema.json"
    ).read_bytes()
    assert (bundled_dir / "golden-suite.schema.json").read_bytes() == (
        TOOLKIT_ROOT
        / "specs"
        / "003-packaging-validation"
        / "contracts"
        / "golden-suite.schema.json"
    ).read_bytes()

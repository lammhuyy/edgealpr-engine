"""Contract tests aligning emitted draft manifest fragments with Contract A 0.1.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from jsonschema import Draft202012Validator, FormatChecker
from typer.testing import CliRunner

from edgealpr_export.cli import app
from edgealpr_export.errors import ManifestValidationError
from edgealpr_export.manifest_fragment.validator import validate_draft_manifest_fragment

TOOLKIT_ROOT = Path(__file__).resolve().parents[2]
MONOREPO_ROOT = TOOLKIT_ROOT.parent


def test_bundled_schemas_are_byte_identical_to_canonical_contracts() -> None:
    """Bundled schemas match monorepo Contract A 0.1.0 and spec contract byte-for-byte."""
    bundled_dir = TOOLKIT_ROOT / "src" / "edgealpr_export" / "manifest_fragment" / "schemas"
    canonical_contract = MONOREPO_ROOT / "contracts" / "model-package" / "manifest.schema.json"
    canonical_fragment = (
        TOOLKIT_ROOT
        / "specs"
        / "001-onnx-export"
        / "contracts"
        / "draft-manifest-fragment.schema.json"
    )

    assert (bundled_dir / "manifest.schema.json").read_bytes() == canonical_contract.read_bytes()
    assert (
        bundled_dir / "draft-manifest-fragment.schema.json"
    ).read_bytes() == canonical_fragment.read_bytes()


def test_exported_fragments_conform_to_contract_0_1_0(
    tmp_path: Path,
    detector_checkpoint_path: Path,
    ocr_checkpoint_path: Path,
) -> None:
    """Detector and OCR manifest.fragment.json files validate against Contract A 0.1.0."""
    contract_schema: dict[str, Any] = json.loads(
        (MONOREPO_ROOT / "contracts" / "model-package" / "manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    fragment_schema: dict[str, Any] = json.loads(
        (
            TOOLKIT_ROOT
            / "specs"
            / "001-onnx-export"
            / "contracts"
            / "draft-manifest-fragment.schema.json"
        ).read_text(encoding="utf-8")
    )
    model_entry_schema: dict[str, Any] = {
        "$schema": contract_schema["$schema"],
        "$defs": contract_schema["$defs"],
        "$ref": "#/$defs/modelEntry",
    }

    frag_validator = Draft202012Validator(fragment_schema, format_checker=FormatChecker())
    model_validator = Draft202012Validator(model_entry_schema, format_checker=FormatChecker())

    runner = CliRunner()
    for role, weights in (("detector", detector_checkpoint_path), ("ocr", ocr_checkpoint_path)):
        out_dir = tmp_path / f"out_{role}"
        res = runner.invoke(
            app,
            ["export", "--role", role, "--weights", str(weights), "--out", str(out_dir)],
        )
        assert res.exit_code == 0, res.output

        fragment = json.loads((out_dir / "manifest.fragment.json").read_text(encoding="utf-8"))
        assert list(frag_validator.iter_errors(fragment)) == []
        assert list(model_validator.iter_errors(fragment["model"])) == []
        validate_draft_manifest_fragment(fragment, out_dir)


def test_validator_rejects_engine_files_and_bad_blank_index(
    tmp_path: Path,
    ocr_checkpoint_path: Path,
) -> None:
    """Validator forbids .engine/.plan artifacts and out-of-bounds blank_token_index."""
    runner = CliRunner()
    out_dir = tmp_path / "ocr_out"
    res = runner.invoke(
        app,
        ["export", "--role", "ocr", "--weights", str(ocr_checkpoint_path), "--out", str(out_dir)],
    )
    assert res.exit_code == 0, res.output

    fragment: dict[str, Any] = json.loads(
        (out_dir / "manifest.fragment.json").read_text(encoding="utf-8")
    )

    bad_fragment = json.loads(json.dumps(fragment))
    bad_fragment["model"]["postprocess"]["blank_token_index"] = 999
    with pytest.raises(ManifestValidationError, match="blank_token_index"):
        validate_draft_manifest_fragment(bad_fragment, out_dir)

    (out_dir / "forbidden.engine").write_bytes(b"trt")
    with pytest.raises(ManifestValidationError, match="Forbidden"):
        validate_draft_manifest_fragment(fragment, out_dir)


def test_validator_rejects_ocr_charset_length_mismatch(
    tmp_path: Path,
    ocr_checkpoint_path: Path,
) -> None:
    """Validator rejects OCR fragments whose charset_file length differs from output classes."""
    runner = CliRunner()
    out_dir = tmp_path / "ocr_out"
    res = runner.invoke(
        app,
        ["export", "--role", "ocr", "--weights", str(ocr_checkpoint_path), "--out", str(out_dir)],
    )
    assert res.exit_code == 0, res.output

    fragment: dict[str, Any] = json.loads(
        (out_dir / "manifest.fragment.json").read_text(encoding="utf-8")
    )
    fragment["model"]["output"]["tensors"][0]["shape"] = [None, 18, 10]
    with pytest.raises(ManifestValidationError, match="charset_file length"):
        validate_draft_manifest_fragment(fragment, out_dir)

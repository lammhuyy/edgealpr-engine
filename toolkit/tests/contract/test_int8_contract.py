"""Contract tests validating INT8 fragments against Contract A 0.1.0."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from jsonschema import Draft202012Validator, FormatChecker
from typer.testing import CliRunner

from edgealpr_export.cli import app
from edgealpr_export.manifest_fragment.builder import (
    build_int8_manifest_fragment,
    load_fp32_fragment,
)
from edgealpr_export.manifest_fragment.provenance import collect_quantize_provenance, compute_sha256
from edgealpr_export.quantize.quantizer import quantize_fp32_to_int8
from edgealpr_export.types import (
    AccuracyGateResult,
    DetectorAccuracyMetrics,
    ImageFileRecord,
    OcrAccuracyMetrics,
)

TOOLKIT_ROOT = Path(__file__).resolve().parents[2]
MONOREPO_ROOT = TOOLKIT_ROOT.parent


def _records_from_dir(directory: Path) -> list[ImageFileRecord]:
    return [
        ImageFileRecord(
            rel_path=p.name,
            abs_path=p,
            sha256=compute_sha256(p),
            size_bytes=p.stat().st_size,
        )
        for p in sorted(directory.glob("*.png"))
    ]


def test_int8_manifest_fragment_conforms_to_contract_0_1_0(
    tmp_path: Path,
    exported_detector_dir: Path,
    exported_ocr_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Detector & OCR INT8 model entries pass monorepo Contract A 0.1.0 manifest.schema.json."""
    contract_schema: dict[str, Any] = json.loads(
        (MONOREPO_ROOT / "contracts" / "model-package" / "manifest.schema.json").read_text(
            encoding="utf-8"
        )
    )
    int8_frag_schema: dict[str, Any] = json.loads(
        (
            TOOLKIT_ROOT
            / "specs"
            / "002-int8-quantization"
            / "contracts"
            / "int8-manifest-fragment.schema.json"
        ).read_text(encoding="utf-8")
    )
    model_entry_schema: dict[str, Any] = {
        "$schema": contract_schema["$schema"],
        "$defs": contract_schema["$defs"],
        "$ref": "#/$defs/modelEntry",
    }

    frag_validator = Draft202012Validator(int8_frag_schema, format_checker=FormatChecker())
    model_validator = Draft202012Validator(model_entry_schema, format_checker=FormatChecker())

    calib_hash = "d" * 64
    eval_hash = "e" * 64

    # Detector INT8
    det_fp32 = load_fp32_fragment(
        exported_detector_dir / "detector.onnx",
        exported_detector_dir / "manifest.fragment.json",
    )
    det_art, _ = quantize_fp32_to_int8(
        fp32_model_path=det_fp32.model_path,
        input_spec=det_fp32.model.input,
        calib_images=_records_from_dir(detector_calib_and_eval_dirs[0]),
        output_onnx_path=tmp_path / "detector.int8.onnx",
    )
    det_frag = build_int8_manifest_fragment(
        fp32_fragment=det_fp32,
        int8_artifact=det_art,
        calibration_dataset_hash=calib_hash,
        eval_dataset_hash=eval_hash,
        fp32_metrics=DetectorAccuracyMetrics(map_50=0.80),
        int8_metrics=DetectorAccuracyMetrics(map_50=0.79),
        gate=AccuracyGateResult(
            role="detector",
            metric_name="map_50",
            fp32_value=0.80,
            int8_value=0.79,
            observed_drop=0.01,
            max_allowed_drop=0.02,
            passed=True,
        ),
        provenance=collect_quantize_provenance(det_fp32.model_path),
    ).to_dict()
    assert list(frag_validator.iter_errors(det_frag)) == []
    assert list(model_validator.iter_errors(det_frag["model"])) == []

    # OCR INT8
    ocr_fp32 = load_fp32_fragment(
        exported_ocr_dir / "ocr.onnx",
        exported_ocr_dir / "manifest.fragment.json",
    )
    ocr_art, _ = quantize_fp32_to_int8(
        fp32_model_path=ocr_fp32.model_path,
        input_spec=ocr_fp32.model.input,
        calib_images=_records_from_dir(ocr_calib_and_eval_dirs[0]),
        output_onnx_path=tmp_path / "ocr.int8.onnx",
    )
    ocr_frag = build_int8_manifest_fragment(
        fp32_fragment=ocr_fp32,
        int8_artifact=ocr_art,
        calibration_dataset_hash=calib_hash,
        eval_dataset_hash=eval_hash,
        fp32_metrics=OcrAccuracyMetrics(plate_exact_match=0.85, char_accuracy=0.92),
        int8_metrics=OcrAccuracyMetrics(plate_exact_match=0.84, char_accuracy=0.91),
        gate=AccuracyGateResult(
            role="ocr",
            metric_name="plate_exact_match",
            fp32_value=0.85,
            int8_value=0.84,
            observed_drop=0.01,
            max_allowed_drop=0.03,
            passed=True,
        ),
        provenance=collect_quantize_provenance(ocr_fp32.model_path),
    ).to_dict()
    assert list(frag_validator.iter_errors(ocr_frag)) == []
    assert list(model_validator.iter_errors(ocr_frag["model"])) == []


def test_bundled_int8_schemas_are_byte_identical_to_canonical_contracts() -> None:
    """Bundled INT8 and accuracy-report schemas match specs/002 contracts byte-for-byte."""
    bundled_dir = TOOLKIT_ROOT / "src" / "edgealpr_export" / "manifest_fragment" / "schemas"
    contracts_dir = TOOLKIT_ROOT / "specs" / "002-int8-quantization" / "contracts"

    for name in ("int8-manifest-fragment.schema.json", "accuracy-report.schema.json"):
        assert (bundled_dir / name).read_bytes() == (contracts_dir / name).read_bytes()


def test_quantize_cli_never_emits_forbidden_engine_or_cache_artifacts(
    tmp_path: Path,
    exported_detector_dir: Path,
    exported_ocr_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Quantize CLI outputs zero .engine, .plan, or .cache files for detector and OCR."""
    runner = CliRunner()
    for role, model_dir, (calib_dir, eval_dir) in (
        ("detector", exported_detector_dir, detector_calib_and_eval_dirs),
        ("ocr", exported_ocr_dir, ocr_calib_and_eval_dirs),
    ):
        out_dir = tmp_path / f"no_trt_{role}"
        res = runner.invoke(
            app,
            [
                "quantize",
                "--model",
                str(model_dir / f"{role}.onnx"),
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
        )
        assert res.exit_code == 0, res.output
        for ext in ("*.engine", "*.plan", "*.cache"):
            assert list(out_dir.rglob(ext)) == []

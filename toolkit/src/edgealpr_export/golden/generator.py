"""Self-contained Contract A 0.1.0 + Contract B golden test fixture generator."""

from __future__ import annotations

import hashlib
import json
import tempfile
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from edgealpr_export.errors import GoldenGenerationError
from edgealpr_export.golden.toy_models import (
    GOLDEN_OCR_CHARSET,
    build_toy_detector,
    build_toy_ocr,
    toy_detector_specs,
    toy_ocr_specs,
)
from edgealpr_export.manifest_fragment.builder import write_charset_file
from edgealpr_export.manifest_fragment.provenance import compute_sha256, detect_git_state
from edgealpr_export.package.assembler import commit_staged_files, serialize_package_manifest
from edgealpr_export.types import (
    DetectorAccuracyMetrics,
    GoldenCase,
    GoldenRequest,
    GoldenSuite,
    ModelEntry,
    OcrAccuracyMetrics,
    PackageManifest,
    PackageMetrics,
    Precision,
    PrecisionTolerance,
    RoleMetricsBundle,
    ValidationReport,
)
from edgealpr_export.validate.validator import (
    format_validation_report,
    scan_forbidden_engine_files,
    validate_package,
)

_DEFAULT_FALLBACK_GIT_HASH = "0000000"


def _save_npy_le_c(arr: npt.NDArray[Any], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    contiguous = np.ascontiguousarray(arr, dtype=arr.dtype.newbyteorder("<"))
    with path.open("wb") as fh:
        np.save(fh, contiguous, allow_pickle=False)
    return path


def _run_ort_reference(
    onnx_path: Path,
    input_name: str,
    input_arr: npt.NDArray[np.float32],
) -> list[npt.NDArray[Any]]:
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    session = ort.InferenceSession(
        str(onnx_path),
        sess_options=sess_options,
        providers=["CPUExecutionProvider"],
    )
    outputs = cast(list[object], session.run(None, {input_name: input_arr}))
    return [np.asarray(out) for out in outputs]


def generate_golden_package(
    request: GoldenRequest,
    *,
    repo_dir: Path | None = None,
) -> tuple[PackageManifest, GoldenSuite, ValidationReport]:
    """Generate, validate in staging, and commit a tiny self-contained golden package."""
    if request.out_dir.exists() and request.out_dir.is_dir():
        forbidden = scan_forbidden_engine_files(request.out_dir.resolve())
        if forbidden:
            raise GoldenGenerationError("\n".join(issue.format_line() for issue in forbidden))

    if request.source_git_hash is not None:
        source_git_hash = request.source_git_hash
    else:
        detected_hash, _ = detect_git_state(repo_dir)
        source_git_hash = detected_hash if detected_hash is not None else _DEFAULT_FALLBACK_GIT_HASH

    created_utc = (
        request.created_utc
        if request.created_utc is not None
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    det_calib_hash = hashlib.sha256(b"edgealpr-golden-detector-calib-v1").hexdigest()
    ocr_calib_hash = hashlib.sha256(b"edgealpr-golden-ocr-calib-v1").hexdigest()
    eval_hash = hashlib.sha256(b"edgealpr-golden-eval-v1").hexdigest()

    det_in_spec, det_out_spec, det_post_spec = toy_detector_specs()
    ocr_in_spec, ocr_out_spec, ocr_post_spec = toy_ocr_specs()

    rng = np.random.default_rng(42)
    det_input = rng.uniform(0.0, 1.0, size=(1, 3, 16, 16)).astype(np.float32)
    ocr_input = rng.uniform(-1.0, 1.0, size=(2, 3, 8, 16)).astype(np.float32)

    with tempfile.TemporaryDirectory(prefix="edgealpr-golden-") as tmp_dir_str:
        staging_dir = Path(tmp_dir_str)
        golden_dir = staging_dir / "golden"
        golden_dir.mkdir(parents=True, exist_ok=True)
        staged_files: list[tuple[Path, str]] = []

        det_fp32_path = build_toy_detector(staging_dir / "detector.onnx", int8_qdq=False)
        ocr_fp32_path = build_toy_ocr(staging_dir / "ocr.onnx", int8_qdq=False)
        staged_files.extend(
            [
                (det_fp32_path, "detector.onnx"),
                (ocr_fp32_path, "ocr.onnx"),
            ]
        )

        charset_path = staging_dir / "charset.txt"
        write_charset_file(GOLDEN_OCR_CHARSET, charset_path)
        staged_files.append((charset_path, "charset.txt"))

        models: list[ModelEntry] = [
            ModelEntry(
                role="detector",
                file="detector.onnx",
                sha256=compute_sha256(det_fp32_path),
                precision="fp32",
                input=det_in_spec,
                output=det_out_spec,
                postprocess=det_post_spec,
            )
        ]

        det_int8_path: Path | None = None
        ocr_int8_path: Path | None = None
        if request.include_int8:
            det_int8_path = build_toy_detector(staging_dir / "detector.int8.onnx", int8_qdq=True)
            staged_files.append((det_int8_path, "detector.int8.onnx"))
            models.append(
                ModelEntry(
                    role="detector",
                    file="detector.int8.onnx",
                    sha256=compute_sha256(det_int8_path),
                    precision="int8",
                    calibration_dataset_hash=det_calib_hash,
                    input=det_in_spec,
                    output=det_out_spec,
                    postprocess=det_post_spec,
                )
            )

        models.append(
            ModelEntry(
                role="ocr",
                file="ocr.onnx",
                sha256=compute_sha256(ocr_fp32_path),
                precision="fp32",
                input=ocr_in_spec,
                output=ocr_out_spec,
                postprocess=ocr_post_spec,
            )
        )

        if request.include_int8:
            ocr_int8_path = build_toy_ocr(staging_dir / "ocr.int8.onnx", int8_qdq=True)
            staged_files.append((ocr_int8_path, "ocr.int8.onnx"))
            models.append(
                ModelEntry(
                    role="ocr",
                    file="ocr.int8.onnx",
                    sha256=compute_sha256(ocr_int8_path),
                    precision="int8",
                    calibration_dataset_hash=ocr_calib_hash,
                    input=ocr_in_spec,
                    output=ocr_out_spec,
                    postprocess=ocr_post_spec,
                )
            )

        cases: list[GoldenCase] = []
        case_specs: list[tuple[str, str, Precision, Path, str, npt.NDArray[np.float32]]] = [
            ("detector_fp32_case0", "detector", "fp32", det_fp32_path, "images", det_input),
            ("ocr_fp32_case0", "ocr", "fp32", ocr_fp32_path, "plate_crop", ocr_input),
        ]
        if request.include_int8 and det_int8_path is not None and ocr_int8_path is not None:
            case_specs.extend(
                [
                    ("detector_int8_case0", "detector", "int8", det_int8_path, "images", det_input),
                    ("ocr_int8_case0", "ocr", "int8", ocr_int8_path, "plate_crop", ocr_input),
                ]
            )

        for case_id, role_str, prec, onnx_path, in_name, in_arr in case_specs:
            in_rel = f"{case_id}_input.npy"
            staged_in = _save_npy_le_c(in_arr, golden_dir / in_rel)
            staged_files.append((staged_in, f"golden/{in_rel}"))

            outputs = _run_ort_reference(onnx_path, in_name, in_arr)
            out_rels: list[str] = []
            for out_idx, out_arr in enumerate(outputs):
                out_rel = f"{case_id}_out{out_idx}.npy"
                staged_out = _save_npy_le_c(out_arr, golden_dir / out_rel)
                staged_files.append((staged_out, f"golden/{out_rel}"))
                out_rels.append(out_rel)

            cases.append(
                GoldenCase(
                    id=case_id,
                    role="detector" if role_str == "detector" else "ocr",
                    precision=prec,
                    input=in_rel,
                    outputs=tuple(out_rels),
                )
            )

        tolerances: dict[Precision, PrecisionTolerance] = {
            "fp32": PrecisionTolerance(atol=1e-4, rtol=1e-3),
        }
        if request.include_int8:
            tolerances["int8"] = PrecisionTolerance(atol=1e-2, rtol=5e-2)

        suite = GoldenSuite(
            contract_version="0.1.0",
            tolerances=tolerances,
            cases=tuple(cases),
        )
        suite_path = golden_dir / "suite.json"
        with suite_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(json.dumps(suite.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n")
        staged_files.append((suite_path, "golden/suite.json"))

        metrics = PackageMetrics(
            eval_dataset_hash=eval_hash,
            detector=RoleMetricsBundle(
                fp32=DetectorAccuracyMetrics(map_50=1.0),
                int8=DetectorAccuracyMetrics(map_50=1.0) if request.include_int8 else None,
            ),
            ocr=RoleMetricsBundle(
                fp32=OcrAccuracyMetrics(plate_exact_match=1.0, char_accuracy=1.0),
                int8=(
                    OcrAccuracyMetrics(plate_exact_match=1.0, char_accuracy=1.0)
                    if request.include_int8
                    else None
                ),
            ),
        )
        manifest = PackageManifest(
            contract_version="0.1.0",
            package_name=request.package_name,
            package_version=request.package_version,
            created_utc=created_utc,
            source_git_hash=source_git_hash,
            models=tuple(models),
            metrics=metrics,
        )
        manifest_path = staging_dir / "manifest.json"
        with manifest_path.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialize_package_manifest(manifest))
        staged_files.append((manifest_path, "manifest.json"))

        report = validate_package(
            staging_dir,
            schema_path=request.schema_path,
            check_golden=True,
        )
        if not report.valid:
            raise GoldenGenerationError(format_validation_report(report))

        commit_staged_files(staged_files, request.out_dir)

    return manifest, suite, report

"""Upstream fragment, accuracy report, charset, and provenance loader for packaging."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import cast

from edgealpr_export.errors import (
    AccuracyGateError,
    InputValidationError,
    PackageValidationError,
)
from edgealpr_export.manifest_fragment.builder import (
    LoadedFp32Fragment,
    LoadedInt8Fragment,
    load_accuracy_report,
    load_fp32_fragment,
    load_int8_fragment,
)
from edgealpr_export.manifest_fragment.provenance import compute_sha256, detect_git_state
from edgealpr_export.types import (
    AccuracyReport,
    DetectorAccuracyMetrics,
    ModelEntry,
    ModelRole,
    OcrAccuracyMetrics,
    OcrOutputSpec,
    OcrPostprocessSpec,
    PackageMetrics,
    PackageRequest,
    RoleMetricsBundle,
)


@dataclass(frozen=True, slots=True)
class ResolvedPackageInputs:
    """Validated upstream artifacts ready to stage into a Contract A 0.1.0 package."""

    models: tuple[ModelEntry, ...]
    model_source_paths: dict[str, Path]
    metrics: PackageMetrics
    charset_rel_path: str
    charset_source_path: Path
    source_git_hash: str


def derive_eval_dataset_hash(detector_eval_hash: str, ocr_eval_hash: str) -> str:
    """Return shared eval hash verbatim or deterministic domain-separated SHA-256 when distinct."""
    if detector_eval_hash == ocr_eval_hash:
        return detector_eval_hash
    payload = f"detector:{detector_eval_hash}\nocr:{ocr_eval_hash}\n".encode()
    return hashlib.sha256(payload).hexdigest()


def _validate_readable_input_file(path: Path, label: str) -> None:
    if not path.exists():
        raise InputValidationError(f"{label} path does not exist: {path}")
    if not path.is_file():
        raise InputValidationError(f"{label} path is not a regular file: {path}")
    if not os.access(path, os.R_OK):
        raise InputValidationError(f"{label} file is not readable: {path}")


def _resolve_role_artifacts(
    *,
    role: ModelRole,
    fp32_model: Path | None,
    fp32_fragment: Path | None,
    int8_model: Path | None,
    int8_fragment: Path | None,
    report_path: Path | None,
    load_charset: bool = True,
) -> tuple[
    LoadedFp32Fragment | None,
    LoadedInt8Fragment | None,
    AccuracyReport,
]:
    if fp32_model is not None:
        _validate_readable_input_file(fp32_model, f"{role} FP32 ONNX")
    if int8_model is not None:
        _validate_readable_input_file(int8_model, f"{role} INT8 ONNX")

    resolved_fp32_frag: Path | None = None
    if fp32_model is not None:
        resolved_fp32_frag = (
            fp32_fragment
            if fp32_fragment is not None
            else fp32_model.parent / "manifest.fragment.json"
        )
        _validate_readable_input_file(resolved_fp32_frag, f"{role} FP32 fragment")
    elif fp32_fragment is not None:
        raise InputValidationError(
            f"--{role}-fp32-fragment requires --{role}-fp32 to also be specified."
        )

    resolved_int8_frag: Path | None = None
    if int8_model is not None:
        resolved_int8_frag = (
            int8_fragment
            if int8_fragment is not None
            else int8_model.parent / "manifest.int8.fragment.json"
        )
        _validate_readable_input_file(resolved_int8_frag, f"{role} INT8 fragment")
    elif int8_fragment is not None:
        raise InputValidationError(
            f"--{role}-int8-fragment requires --{role}-int8 to also be specified."
        )

    default_report_anchor = int8_model if int8_model is not None else fp32_model
    assert default_report_anchor is not None
    resolved_report = (
        report_path
        if report_path is not None
        else default_report_anchor.parent / "accuracy-report.json"
    )
    _validate_readable_input_file(resolved_report, f"{role} accuracy report")

    report = load_accuracy_report(resolved_report)
    if report.role != role:
        raise PackageValidationError(
            f"{role} accuracy report {resolved_report} declares mismatched role {report.role!r}."
        )

    loaded_fp32: LoadedFp32Fragment | None = None
    if fp32_model is not None:
        assert resolved_fp32_frag is not None
        loaded_fp32 = load_fp32_fragment(
            fp32_model,
            resolved_fp32_frag,
            load_charset=load_charset,
        )
        if loaded_fp32.model.role != role:
            raise PackageValidationError(
                f"{role} FP32 fragment {resolved_fp32_frag} declares mismatched role "
                f"{loaded_fp32.model.role!r}."
            )
        if loaded_fp32.model.sha256 != report.fp32_model_sha256:
            raise PackageValidationError(
                f"{role} FP32 ONNX SHA-256 ({loaded_fp32.model.sha256}) does not match "
                f"accuracy report fp32_model_sha256 ({report.fp32_model_sha256})."
            )

    loaded_int8: LoadedInt8Fragment | None = None
    if int8_model is not None:
        if not report.releasable or not report.gate.passed:
            raise AccuracyGateError(
                f"Refusing to package {role} INT8 model: accuracy gate did not pass "
                f"(releasable={report.releasable}, gate.passed={report.gate.passed}, "
                f"metric={report.gate.metric_name}, drop={report.gate.observed_drop:.4f} > "
                f"max={report.gate.max_allowed_drop:.4f})."
            )
        assert resolved_int8_frag is not None
        loaded_int8 = load_int8_fragment(
            int8_model,
            resolved_int8_frag,
            load_charset=load_charset,
        )
        if loaded_int8.model.role != role:
            raise PackageValidationError(
                f"{role} INT8 fragment {resolved_int8_frag} declares mismatched role "
                f"{loaded_int8.model.role!r}."
            )
        if not loaded_int8.releasable or not loaded_int8.gate.passed:
            raise AccuracyGateError(
                f"Refusing to package {role} INT8 model: INT8 fragment is not releasable."
            )
        if loaded_int8.model.sha256 != report.int8_model_sha256:
            raise PackageValidationError(
                f"{role} INT8 ONNX SHA-256 ({loaded_int8.model.sha256}) does not match "
                f"accuracy report int8_model_sha256 ({report.int8_model_sha256})."
            )
        if loaded_int8.model.calibration_dataset_hash != report.calibration_dataset_hash:
            raise PackageValidationError(
                f"{role} INT8 calibration_dataset_hash mismatch between fragment "
                f"({loaded_int8.model.calibration_dataset_hash}) and report "
                f"({report.calibration_dataset_hash})."
            )
        if loaded_int8.eval_dataset_hash != report.eval_dataset_hash:
            raise PackageValidationError(
                f"{role} INT8 eval_dataset_hash mismatch between fragment "
                f"({loaded_int8.eval_dataset_hash}) and report ({report.eval_dataset_hash})."
            )
        if loaded_int8.fp32_metrics != report.fp32_metrics:
            raise PackageValidationError(
                f"{role} INT8 fp32_metrics mismatch between fragment "
                f"({loaded_int8.fp32_metrics.to_dict()}) and report "
                f"({report.fp32_metrics.to_dict()})."
            )
        if loaded_int8.int8_metrics != report.int8_metrics:
            raise PackageValidationError(
                f"{role} INT8 int8_metrics mismatch between fragment "
                f"({loaded_int8.int8_metrics.to_dict()}) and report "
                f"({report.int8_metrics.to_dict()})."
            )
        if loaded_fp32 is not None and loaded_int8.fp32_model_sha256 != loaded_fp32.model.sha256:
            raise PackageValidationError(
                f"{role} INT8 fragment provenance.fp32_model_sha256 "
                f"({loaded_int8.fp32_model_sha256}) does not match supplied FP32 model "
                f"({loaded_fp32.model.sha256})."
            )

    return loaded_fp32, loaded_int8, report


def _canonical_package_entry(entry: ModelEntry, canonical_filename: str) -> ModelEntry:
    return ModelEntry(
        role=entry.role,
        file=canonical_filename,
        sha256=entry.sha256,
        precision=entry.precision,
        calibration_dataset_hash=entry.calibration_dataset_hash,
        input=entry.input,
        output=entry.output,
        postprocess=entry.postprocess,
    )


def _resolve_ocr_charset(
    *,
    ocr_fp32: LoadedFp32Fragment | None,
    ocr_int8: LoadedInt8Fragment | None,
    explicit_charset: Path | None,
) -> tuple[str, Path]:
    ocr_entries: list[ModelEntry] = []
    fragment_charsets: list[Path] = []
    if ocr_fp32 is not None:
        ocr_entries.append(ocr_fp32.model)
        if ocr_fp32.charset_path is not None:
            fragment_charsets.append(ocr_fp32.charset_path)
    if ocr_int8 is not None:
        ocr_entries.append(ocr_int8.model)
        if ocr_int8.charset_path is not None:
            fragment_charsets.append(ocr_int8.charset_path)

    first_post = cast(OcrPostprocessSpec, ocr_entries[0].postprocess)
    charset_rel_path = first_post.charset_file
    blank_index = first_post.blank_token_index

    for entry in ocr_entries[1:]:
        post = cast(OcrPostprocessSpec, entry.postprocess)
        if post.charset_file != charset_rel_path:
            raise PackageValidationError(
                f"Conflicting OCR charset_file between FP32 ({charset_rel_path!r}) "
                f"and INT8 ({post.charset_file!r})."
            )
        if post.blank_token_index != blank_index:
            raise PackageValidationError(
                f"Conflicting OCR blank_token_index between FP32 ({blank_index}) "
                f"and INT8 ({post.blank_token_index})."
            )

    if explicit_charset is not None:
        _validate_readable_input_file(explicit_charset, "OCR charset")
        source_path = explicit_charset
    else:
        if not fragment_charsets:
            raise PackageValidationError("OCR fragment did not resolve a charset.txt path.")
        if len(fragment_charsets) > 1:
            hashes = {compute_sha256(p) for p in fragment_charsets}
            if len(hashes) != 1:
                raise PackageValidationError(
                    "Conflicting charset.txt contents between FP32 and INT8 OCR fragments."
                )
        source_path = fragment_charsets[0]

    try:
        lines = source_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise PackageValidationError(f"Unable to read UTF-8 charset {source_path}: {exc}") from exc

    if not lines:
        raise PackageValidationError(f"OCR charset file is empty: {source_path}")
    if not (0 <= blank_index < len(lines)):
        raise PackageValidationError(
            f"OCR blank_token_index ({blank_index}) out of range [0, {len(lines) - 1}] "
            f"for {source_path}"
        )
    for entry in ocr_entries:
        ocr_out = cast(OcrOutputSpec, entry.output)
        last_dim = ocr_out.tensors[0].shape[-1]
        if last_dim is not None and len(lines) != last_dim:
            raise PackageValidationError(
                f"OCR charset length ({len(lines)}) does not match output class dim ({last_dim})."
            )

    return charset_rel_path, source_path


def load_package_inputs(
    request: PackageRequest,
    *,
    repo_dir: Path | None = None,
) -> ResolvedPackageInputs:
    """Load and cross-validate all upstream artifacts required to assemble a model package."""
    if request.source_git_hash is not None:
        source_git_hash = request.source_git_hash
    else:
        detected_hash, _ = detect_git_state(repo_dir)
        if detected_hash is None:
            raise InputValidationError(
                "Unable to detect git commit hash; pass --source-git-hash <7..40 hex chars>."
            )
        source_git_hash = detected_hash

    det_fp32, det_int8, det_report = _resolve_role_artifacts(
        role="detector",
        fp32_model=request.detector_fp32,
        fp32_fragment=request.detector_fp32_fragment,
        int8_model=request.detector_int8,
        int8_fragment=request.detector_int8_fragment,
        report_path=request.detector_report,
    )
    ocr_fp32, ocr_int8, ocr_report = _resolve_role_artifacts(
        role="ocr",
        fp32_model=request.ocr_fp32,
        fp32_fragment=request.ocr_fp32_fragment,
        int8_model=request.ocr_int8,
        int8_fragment=request.ocr_int8_fragment,
        report_path=request.ocr_report,
        load_charset=request.charset_path is None,
    )

    charset_rel_path, charset_source_path = _resolve_ocr_charset(
        ocr_fp32=ocr_fp32,
        ocr_int8=ocr_int8,
        explicit_charset=request.charset_path,
    )

    models: list[ModelEntry] = []
    model_source_paths: dict[str, Path] = {}

    if det_fp32 is not None:
        models.append(_canonical_package_entry(det_fp32.model, "detector.onnx"))
        model_source_paths["detector.onnx"] = det_fp32.model_path
    if det_int8 is not None:
        models.append(_canonical_package_entry(det_int8.model, "detector.int8.onnx"))
        model_source_paths["detector.int8.onnx"] = det_int8.model_path
    if ocr_fp32 is not None:
        models.append(_canonical_package_entry(ocr_fp32.model, "ocr.onnx"))
        model_source_paths["ocr.onnx"] = ocr_fp32.model_path
    if ocr_int8 is not None:
        models.append(_canonical_package_entry(ocr_int8.model, "ocr.int8.onnx"))
        model_source_paths["ocr.int8.onnx"] = ocr_int8.model_path

    det_fp32_metrics = cast(DetectorAccuracyMetrics, det_report.fp32_metrics)
    det_int8_metrics = (
        cast(DetectorAccuracyMetrics, det_report.int8_metrics) if det_int8 is not None else None
    )
    ocr_fp32_metrics = cast(OcrAccuracyMetrics, ocr_report.fp32_metrics)
    ocr_int8_metrics = (
        cast(OcrAccuracyMetrics, ocr_report.int8_metrics) if ocr_int8 is not None else None
    )

    metrics = PackageMetrics(
        eval_dataset_hash=derive_eval_dataset_hash(
            det_report.eval_dataset_hash,
            ocr_report.eval_dataset_hash,
        ),
        detector=RoleMetricsBundle(fp32=det_fp32_metrics, int8=det_int8_metrics),
        ocr=RoleMetricsBundle(fp32=ocr_fp32_metrics, int8=ocr_int8_metrics),
    )

    return ResolvedPackageInputs(
        models=tuple(models),
        model_source_paths=model_source_paths,
        metrics=metrics,
        charset_rel_path=charset_rel_path,
        charset_source_path=charset_source_path,
        source_git_hash=source_git_hash,
    )

"""Typer CLI entry point for edgealpr-export."""

from __future__ import annotations

import math
import os
import shutil
import tempfile
from enum import Enum
from pathlib import Path
from typing import Annotated, cast

import typer
from PIL import Image

from edgealpr_export.errors import (
    AccuracyGateError,
    ExportError,
    GoldenGenerationError,
    InputValidationError,
    ManifestValidationError,
    PackageValidationError,
)
from edgealpr_export.evaluate.benchmark import benchmark_fp32_vs_int8
from edgealpr_export.evaluate.runner import evaluate_model
from edgealpr_export.export.checkpoints import load_checkpoint
from edgealpr_export.export.exporter import export_fp32_onnx
from edgealpr_export.golden.generator import generate_golden_package
from edgealpr_export.manifest_fragment.builder import (
    build_draft_manifest_fragment,
    build_int8_manifest_fragment,
    load_fp32_fragment,
    write_charset_file,
    write_fragment_file,
    write_int8_fragment_file,
)
from edgealpr_export.manifest_fragment.provenance import (
    collect_provenance,
    collect_quantize_provenance,
)
from edgealpr_export.manifest_fragment.validator import (
    validate_draft_manifest_fragment,
    validate_int8_manifest_fragment,
)
from edgealpr_export.package.assembler import assemble_package
from edgealpr_export.parity.preprocess import preprocess_image
from edgealpr_export.parity.verifier import verify_parity
from edgealpr_export.quantize.datasets import load_and_validate_datasets
from edgealpr_export.quantize.quantizer import quantize_fp32_to_int8
from edgealpr_export.report.gate import evaluate_accuracy_gate
from edgealpr_export.report.generator import (
    build_accuracy_report,
    compute_model_size_comparison,
    format_report_summary,
    write_accuracy_report,
)
from edgealpr_export.types import (
    DetectorOutputSpec,
    ExportRequest,
    GoldenRequest,
    ModelEntry,
    ModelRole,
    OcrOutputSpec,
    OcrPostprocessSpec,
    PackageRequest,
    QuantizeRequest,
)
from edgealpr_export.validate.validator import format_validation_report, validate_package

app = typer.Typer(
    name="edgealpr-export",
    help="Deterministic FP32 ONNX export toolkit for EdgeALPR.",
    no_args_is_help=True,
    add_completion=False,
)


class RoleChoice(str, Enum):
    """Supported model roles for ONNX export."""

    DETECTOR = "detector"
    OCR = "ocr"


def _is_creatable_dir(target: Path) -> bool:
    """Return True when target exists as a writable dir or has a writable existing ancestor."""
    if target.exists():
        return target.is_dir() and os.access(target, os.W_OK | os.X_OK)
    current = target.parent
    while not current.exists():
        if current == current.parent:
            return False
        current = current.parent
    return current.is_dir() and os.access(current, os.W_OK | os.X_OK)


def build_export_request(
    *,
    role: ModelRole,
    weights: Path,
    out: Path,
    config: Path | None,
    samples: Path | None,
    atol: float,
    rtol: float,
) -> ExportRequest:
    """Validate CLI inputs and paths before building an immutable ExportRequest."""
    if not math.isfinite(atol) or atol < 0.0:
        raise InputValidationError(
            f"Invalid --atol value {atol!r}: must be a finite number >= 0.0."
        )
    if not math.isfinite(rtol) or rtol < 0.0:
        raise InputValidationError(
            f"Invalid --rtol value {rtol!r}: must be a finite number >= 0.0."
        )

    if not weights.exists():
        raise InputValidationError(f"Weights path does not exist: {weights}")
    if not weights.is_file():
        raise InputValidationError(f"Weights path is not a regular file: {weights}")
    if not os.access(weights, os.R_OK):
        raise InputValidationError(f"Weights file is not readable: {weights}")

    if out.exists() and not out.is_dir():
        raise InputValidationError(f"Output path exists and is not a directory: {out}")
    if not _is_creatable_dir(out):
        raise InputValidationError(f"Output directory is not writable: {out}")

    if config is not None:
        if not config.exists():
            raise InputValidationError(f"Config path does not exist: {config}")
        if not config.is_file():
            raise InputValidationError(f"Config path is not a regular file: {config}")
        if not os.access(config, os.R_OK):
            raise InputValidationError(f"Config file is not readable: {config}")

    if samples is not None:
        if not samples.exists():
            raise InputValidationError(f"Samples path does not exist: {samples}")
        if not samples.is_dir():
            raise InputValidationError(f"Samples path is not a directory: {samples}")
        if not os.access(samples, os.R_OK | os.X_OK):
            raise InputValidationError(f"Samples directory is not readable: {samples}")

    return ExportRequest(
        role=role,
        weights_path=weights,
        out_dir=out,
        config_path=config,
        samples_dir=samples,
        atol=atol,
        rtol=rtol,
    )


def _commit_staged_file(staged_path: Path, final_path: Path) -> None:
    """Atomically commit a staged artifact into its destination directory."""
    tmp_dest = final_path.parent / f".{final_path.name}.tmp"
    try:
        shutil.copy2(staged_path, tmp_dest)
        os.replace(tmp_dest, final_path)
    except OSError as exc:
        raise InputValidationError(f"Failed to write export output to {final_path}: {exc}") from exc
    finally:
        if tmp_dest.exists():
            tmp_dest.unlink(missing_ok=True)


def _run_export(request: ExportRequest) -> None:
    """Execute staged FP32 export, parity verification, and manifest commit."""
    loaded = load_checkpoint(
        request.weights_path,
        expected_role=request.role,
        config_path=request.config_path,
    )
    onnx_filename = "detector.onnx" if request.role == "detector" else "ocr.onnx"

    with tempfile.TemporaryDirectory(prefix="edgealpr-export-") as tmp_dir_str:
        staging_dir = Path(tmp_dir_str)
        staged_onnx = staging_dir / onnx_filename
        artifact = export_fp32_onnx(loaded, staged_onnx)

        parity_report = verify_parity(
            loaded,
            artifact,
            samples_dir=request.samples_dir,
            atol=request.atol,
            rtol=request.rtol,
        )
        provenance = collect_provenance(request.weights_path)

        staged_files: list[tuple[Path, str]] = [(staged_onnx, onnx_filename)]
        if (
            loaded.role == "ocr"
            and isinstance(loaded.postprocess_spec, OcrPostprocessSpec)
            and loaded.charset is not None
        ):
            charset_rel = loaded.postprocess_spec.charset_file
            staged_charset = staging_dir / charset_rel
            write_charset_file(loaded.charset, staged_charset)
            staged_files.append((staged_charset, charset_rel))

        fragment = build_draft_manifest_fragment(
            loaded=loaded,
            artifact=artifact,
            provenance=provenance,
            parity=parity_report,
        )
        staged_fragment = staging_dir / "manifest.fragment.json"
        write_fragment_file(fragment, staged_fragment)
        staged_files.append((staged_fragment, "manifest.fragment.json"))

        validate_draft_manifest_fragment(fragment.to_dict(), staging_dir)

        try:
            request.out_dir.mkdir(parents=True, exist_ok=True)
            for staged_path, rel_name in staged_files:
                dest_path = request.out_dir / rel_name
                dest_path.parent.mkdir(parents=True, exist_ok=True)
                _commit_staged_file(staged_path, dest_path)
        except OSError as exc:
            raise InputValidationError(
                f"Unable to create or write output directory {request.out_dir}: {exc}"
            ) from exc

    typer.echo(
        f"Exported {request.role} FP32 ONNX model to {request.out_dir / onnx_filename} "
        f"(sha256={fragment.model.sha256[:12]}..., "
        f"parity=PASS max_abs_diff={parity_report.max_abs_diff:.2e}, "
        f"max_rel_diff={parity_report.max_rel_diff:.2e})"
    )


@app.callback()
def main() -> None:
    """EdgeALPR model export toolkit."""


@app.command("export")
def export_command(
    role: Annotated[
        RoleChoice,
        typer.Option("--role", help="Model role to export ('detector' or 'ocr')."),
    ],
    weights: Annotated[
        Path,
        typer.Option("--weights", help="Path to PyTorch checkpoint weights file."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for exported ONNX and manifest fragment."),
    ],
    config: Annotated[
        Path | None,
        typer.Option("--config", help="Optional JSON metadata sidecar for raw state_dict files."),
    ] = None,
    samples: Annotated[
        Path | None,
        typer.Option("--samples", help="Optional directory of sample images for parity check."),
    ] = None,
    atol: Annotated[
        float,
        typer.Option("--atol", help="Absolute tolerance for FP32 numerical parity check."),
    ] = 1e-4,
    rtol: Annotated[
        float,
        typer.Option("--rtol", help="Relative tolerance for FP32 numerical parity check."),
    ] = 1e-3,
) -> None:
    """Export a detector or OCR model checkpoint to a parity-verified FP32 ONNX model."""
    try:
        missing: list[str] = []
        if cast(RoleChoice | None, role) is None:
            missing.append("--role")
        if cast(Path | None, weights) is None:
            missing.append("--weights")
        if cast(Path | None, out) is None:
            missing.append("--out")
        if missing:
            raise InputValidationError(
                f"Missing required option(s): {', '.join(missing)}. "
                "Run 'edgealpr-export export --help' for usage."
            )

        role_literal: ModelRole = "detector" if role is RoleChoice.DETECTOR else "ocr"
        request = build_export_request(
            role=role_literal,
            weights=weights,
            out=out,
            config=config,
            samples=samples,
            atol=atol,
            rtol=rtol,
        )
        _run_export(request)
    except ExportError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=exc.exit_code) from exc


def _validate_readable_file(path: Path, label: str) -> None:
    if not path.exists():
        raise InputValidationError(f"{label} path does not exist: {path}")
    if not path.is_file():
        raise InputValidationError(f"{label} path is not a regular file: {path}")
    if not os.access(path, os.R_OK):
        raise InputValidationError(f"{label} file is not readable: {path}")


def _validate_readable_dir(path: Path, label: str) -> None:
    if not path.exists():
        raise InputValidationError(f"{label} path does not exist: {path}")
    if not path.is_dir():
        raise InputValidationError(f"{label} path is not a directory: {path}")
    if not os.access(path, os.R_OK | os.X_OK):
        raise InputValidationError(f"{label} directory is not readable: {path}")


def build_quantize_request(
    *,
    model: Path,
    fragment: Path | None,
    calib_dir: Path,
    eval_dir: Path,
    out: Path,
    max_map_drop: float,
    max_exact_match_drop: float,
    latency_warmup: int,
    latency_runs: int,
) -> QuantizeRequest:
    """Validate quantize CLI inputs and build an immutable QuantizeRequest."""
    for name, val in (
        ("--max-map-drop", max_map_drop),
        ("--max-exact-match-drop", max_exact_match_drop),
    ):
        if not math.isfinite(val) or not (0.0 <= val <= 1.0):
            raise InputValidationError(
                f"Invalid {name} value {val!r}: must be a finite number in [0.0, 1.0]."
            )
    if latency_warmup < 0:
        raise InputValidationError(
            f"Invalid --latency-warmup value {latency_warmup!r}: must be >= 0."
        )
    if latency_runs < 1:
        raise InputValidationError(f"Invalid --latency-runs value {latency_runs!r}: must be >= 1.")

    _validate_readable_file(model, "Model")
    resolved_fragment = (
        fragment if fragment is not None else model.parent / "manifest.fragment.json"
    )
    _validate_readable_file(resolved_fragment, "Fragment")
    _validate_readable_dir(calib_dir, "Calibration")
    _validate_readable_dir(eval_dir, "Evaluation")

    if out.exists() and not out.is_dir():
        raise InputValidationError(f"Output path exists and is not a directory: {out}")
    if not _is_creatable_dir(out):
        raise InputValidationError(f"Output directory is not writable: {out}")

    return QuantizeRequest(
        model_path=model,
        fragment_path=resolved_fragment,
        calib_dir=calib_dir,
        eval_dir=eval_dir,
        out_dir=out,
        max_map_drop=max_map_drop,
        max_exact_match_drop=max_exact_match_drop,
        latency_warmup=latency_warmup,
        latency_runs=latency_runs,
    )


def _commit_files_to_out(staged_files: list[tuple[Path, str]], out_dir: Path) -> None:
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        for staged_path, rel_name in staged_files:
            dest_path = out_dir / rel_name
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            _commit_staged_file(staged_path, dest_path)
    except OSError as exc:
        raise InputValidationError(
            f"Unable to create or write output directory {out_dir}: {exc}"
        ) from exc


def _run_quantize(request: QuantizeRequest) -> None:
    """Execute staged INT8 quantization, held-out evaluation, and accuracy gating."""
    fp32_frag = load_fp32_fragment(request.model_path, request.fragment_path)
    role = fp32_frag.model.role
    blank_idx = (
        fp32_frag.model.postprocess.blank_token_index
        if isinstance(fp32_frag.model.postprocess, OcrPostprocessSpec)
        else None
    )
    datasets = load_and_validate_datasets(
        request.calib_dir,
        request.eval_dir,
        role=role,
        charset=fp32_frag.charset,
        blank_token_index=blank_idx,
    )

    int8_filename = "detector.int8.onnx" if role == "detector" else "ocr.int8.onnx"
    with tempfile.TemporaryDirectory(prefix="edgealpr-quantize-") as tmp_dir_str:
        staging_dir = Path(tmp_dir_str)
        staged_onnx = staging_dir / int8_filename
        int8_artifact, q_config = quantize_fp32_to_int8(
            fp32_model_path=request.model_path,
            input_spec=fp32_frag.model.input,
            calib_images=datasets.provenance.calib_images,
            output_onnx_path=staged_onnx,
        )

        fp32_metrics = evaluate_model(
            onnx_path=request.model_path,
            model_entry=fp32_frag.model,
            datasets=datasets,
            charset=fp32_frag.charset,
        )

        int8_eval_output: DetectorOutputSpec | OcrOutputSpec
        if role == "detector":
            if not isinstance(fp32_frag.model.output, DetectorOutputSpec):
                raise ManifestValidationError("Detector fragment requires DetectorOutputSpec.")
            int8_eval_output = DetectorOutputSpec(
                tensors=int8_artifact.output_tensors,
                semantics=fp32_frag.model.output.semantics,
            )
        else:
            if not isinstance(fp32_frag.model.output, OcrOutputSpec):
                raise ManifestValidationError("OCR fragment requires OcrOutputSpec.")
            int8_eval_output = OcrOutputSpec(
                tensors=int8_artifact.output_tensors,
                semantics=fp32_frag.model.output.semantics,
            )

        int8_eval_entry = ModelEntry(
            role=role,
            file=int8_filename,
            sha256=int8_artifact.sha256,
            precision="int8",
            calibration_dataset_hash=datasets.provenance.calibration_dataset_hash,
            input=fp32_frag.model.input,
            output=int8_eval_output,
            postprocess=fp32_frag.model.postprocess,
        )
        int8_metrics = evaluate_model(
            onnx_path=staged_onnx,
            model_entry=int8_eval_entry,
            datasets=datasets,
            charset=fp32_frag.charset,
        )

        first_eval_path = (
            datasets.detector_samples[0].image.abs_path
            if role == "detector"
            else datasets.ocr_samples[0].image.abs_path
        )
        with Image.open(first_eval_path) as sample_img:
            sample_img.load()
            sample_tensor = preprocess_image(sample_img, fp32_frag.model.input)

        latency = benchmark_fp32_vs_int8(
            fp32_onnx_path=request.model_path,
            int8_onnx_path=staged_onnx,
            input_name=fp32_frag.model.input.tensor_name,
            sample_tensor=sample_tensor,
            warmup_runs=request.latency_warmup,
            timed_runs=request.latency_runs,
        )
        model_size = compute_model_size_comparison(request.model_path, staged_onnx)
        gate = evaluate_accuracy_gate(
            role=role,
            fp32_metrics=fp32_metrics,
            int8_metrics=int8_metrics,
            max_map_drop=request.max_map_drop,
            max_exact_match_drop=request.max_exact_match_drop,
        )
        report = build_accuracy_report(
            role=role,
            fp32_model_sha256=fp32_frag.model.sha256,
            int8_model_sha256=int8_artifact.sha256,
            calibration_dataset_hash=datasets.provenance.calibration_dataset_hash,
            eval_dataset_hash=datasets.provenance.eval_dataset_hash,
            quantization_config=q_config,
            fp32_metrics=fp32_metrics,
            int8_metrics=int8_metrics,
            gate=gate,
            model_size=model_size,
            host_cpu_latency=latency,
        )
        staged_report = staging_dir / "accuracy-report.json"
        write_accuracy_report(report, staged_report)

        if not gate.passed:
            if request.out_dir.exists() and request.out_dir.is_dir():
                for stale_name in (int8_filename, "manifest.int8.fragment.json"):
                    (request.out_dir / stale_name).unlink(missing_ok=True)
            _commit_files_to_out([(staged_report, "accuracy-report.json")], request.out_dir)
            report_path = request.out_dir / "accuracy-report.json"
            raise AccuracyGateError(
                f"Accuracy gate FAILED for {role}: {gate.metric_name} dropped by "
                f"{gate.observed_drop:.4f} (fp32={gate.fp32_value:.4f}, "
                f"int8={gate.int8_value:.4f}, max_allowed_drop={gate.max_allowed_drop:.4f}); "
                f"report written to {report_path}; INT8 model NOT marked releasable."
            )

        provenance = collect_quantize_provenance(request.model_path)
        staged_files: list[tuple[Path, str]] = [
            (staged_onnx, int8_filename),
            (staged_report, "accuracy-report.json"),
        ]
        if (
            role == "ocr"
            and isinstance(fp32_frag.model.postprocess, OcrPostprocessSpec)
            and fp32_frag.charset_path is not None
        ):
            charset_rel = fp32_frag.model.postprocess.charset_file
            staged_charset = staging_dir / charset_rel
            staged_charset.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(fp32_frag.charset_path, staged_charset)
            staged_files.append((staged_charset, charset_rel))

        int8_fragment = build_int8_manifest_fragment(
            fp32_fragment=fp32_frag,
            int8_artifact=int8_artifact,
            calibration_dataset_hash=datasets.provenance.calibration_dataset_hash,
            eval_dataset_hash=datasets.provenance.eval_dataset_hash,
            fp32_metrics=fp32_metrics,
            int8_metrics=int8_metrics,
            gate=gate,
            provenance=provenance,
        )
        staged_fragment = staging_dir / "manifest.int8.fragment.json"
        write_int8_fragment_file(int8_fragment, staged_fragment)
        staged_files.append((staged_fragment, "manifest.int8.fragment.json"))

        validate_int8_manifest_fragment(int8_fragment.to_dict(), staging_dir)
        _commit_files_to_out(staged_files, request.out_dir)

    typer.echo(format_report_summary(report, int8_model_path=request.out_dir / int8_filename))


@app.command("quantize")
def quantize_command(
    model: Annotated[
        Path,
        typer.Option("--model", help="Path to Feature 001 FP32 ONNX model."),
    ],
    calib_dir: Annotated[
        Path,
        typer.Option("--calib-dir", help="Directory of calibration images."),
    ],
    eval_dir: Annotated[
        Path,
        typer.Option("--eval-dir", help="Directory of held-out evaluation images and labels.json."),
    ],
    out: Annotated[
        Path,
        typer.Option(
            "--out",
            help="Output directory for INT8 ONNX, report, and manifest fragment.",
        ),
    ],
    fragment: Annotated[
        Path | None,
        typer.Option(
            "--fragment",
            help="Path to Feature 001 manifest.fragment.json (defaults alongside --model).",
        ),
    ] = None,
    max_map_drop: Annotated[
        float,
        typer.Option(
            "--max-map-drop",
            help="Maximum allowed detector mAP@0.5 drop on [0.0, 1.0] scale (0.02 = 2 points).",
        ),
    ] = 0.02,
    max_exact_match_drop: Annotated[
        float,
        typer.Option(
            "--max-exact-match-drop",
            help="Maximum allowed OCR exact-match drop on [0.0, 1.0] scale (0.03 = 3 points).",
        ),
    ] = 0.03,
    latency_warmup: Annotated[
        int,
        typer.Option("--latency-warmup", help="Warmup runs for host CPU latency measurement."),
    ] = 5,
    latency_runs: Annotated[
        int,
        typer.Option("--latency-runs", help="Timed runs for host CPU latency measurement."),
    ] = 30,
) -> None:
    """Quantize an FP32 detector or OCR ONNX model to ARM-suitable INT8 and run accuracy gates."""
    try:
        request = build_quantize_request(
            model=model,
            fragment=fragment,
            calib_dir=calib_dir,
            eval_dir=eval_dir,
            out=out,
            max_map_drop=max_map_drop,
            max_exact_match_drop=max_exact_match_drop,
            latency_warmup=latency_warmup,
            latency_runs=latency_runs,
        )
        _run_quantize(request)
    except ExportError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=exc.exit_code) from exc


def build_package_request(
    *,
    name: str,
    version: str,
    out: Path,
    detector_fp32: Path | None,
    detector_fp32_fragment: Path | None,
    detector_int8: Path | None,
    detector_int8_fragment: Path | None,
    detector_report: Path | None,
    ocr_fp32: Path | None,
    ocr_fp32_fragment: Path | None,
    ocr_int8: Path | None,
    ocr_int8_fragment: Path | None,
    ocr_report: Path | None,
    charset: Path | None,
    source_git_hash: str | None,
    schema: Path | None,
    created_utc: str | None,
) -> PackageRequest:
    """Validate package CLI inputs and construct an immutable PackageRequest."""
    if out.exists() and not out.is_dir():
        raise InputValidationError(f"Output path exists and is not a directory: {out}")
    if not _is_creatable_dir(out):
        raise InputValidationError(f"Output directory is not writable: {out}")

    for path_opt, label in (
        (detector_fp32, "Detector FP32 ONNX"),
        (detector_fp32_fragment, "Detector FP32 fragment"),
        (detector_int8, "Detector INT8 ONNX"),
        (detector_int8_fragment, "Detector INT8 fragment"),
        (detector_report, "Detector accuracy report"),
        (ocr_fp32, "OCR FP32 ONNX"),
        (ocr_fp32_fragment, "OCR FP32 fragment"),
        (ocr_int8, "OCR INT8 ONNX"),
        (ocr_int8_fragment, "OCR INT8 fragment"),
        (ocr_report, "OCR accuracy report"),
        (charset, "OCR charset"),
        (schema, "Manifest schema"),
    ):
        if path_opt is not None:
            _validate_readable_file(path_opt, label)

    try:
        return PackageRequest(
            package_name=name,
            package_version=version,
            out_dir=out,
            detector_fp32=detector_fp32,
            detector_fp32_fragment=detector_fp32_fragment,
            detector_int8=detector_int8,
            detector_int8_fragment=detector_int8_fragment,
            detector_report=detector_report,
            ocr_fp32=ocr_fp32,
            ocr_fp32_fragment=ocr_fp32_fragment,
            ocr_int8=ocr_int8,
            ocr_int8_fragment=ocr_int8_fragment,
            ocr_report=ocr_report,
            charset_path=charset,
            source_git_hash=source_git_hash.lower() if source_git_hash is not None else None,
            schema_path=schema,
            created_utc=created_utc,
        )
    except ValueError as exc:
        raise InputValidationError(str(exc)) from exc


@app.command("package")
def package_command(
    name: Annotated[
        str,
        typer.Option("--name", help="Package name (^[a-z0-9][a-z0-9._-]{0,63}$)."),
    ],
    version: Annotated[
        str,
        typer.Option("--version", help="Package semantic version (e.g., 1.0.0)."),
    ],
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for the assembled model package."),
    ],
    detector_fp32: Annotated[
        Path | None,
        typer.Option("--detector-fp32", help="Path to FP32 detector ONNX model."),
    ] = None,
    detector_fp32_fragment: Annotated[
        Path | None,
        typer.Option(
            "--detector-fp32-fragment",
            help="Path to detector FP32 manifest.fragment.json (defaults alongside ONNX).",
        ),
    ] = None,
    detector_int8: Annotated[
        Path | None,
        typer.Option("--detector-int8", help="Path to INT8 detector ONNX model."),
    ] = None,
    detector_int8_fragment: Annotated[
        Path | None,
        typer.Option(
            "--detector-int8-fragment",
            help="Path to detector INT8 manifest.int8.fragment.json (defaults alongside ONNX).",
        ),
    ] = None,
    detector_report: Annotated[
        Path | None,
        typer.Option("--detector-report", help="Path to detector accuracy-report.json."),
    ] = None,
    ocr_fp32: Annotated[
        Path | None,
        typer.Option("--ocr-fp32", help="Path to FP32 OCR ONNX model."),
    ] = None,
    ocr_fp32_fragment: Annotated[
        Path | None,
        typer.Option(
            "--ocr-fp32-fragment",
            help="Path to OCR FP32 manifest.fragment.json (defaults alongside ONNX).",
        ),
    ] = None,
    ocr_int8: Annotated[
        Path | None,
        typer.Option("--ocr-int8", help="Path to INT8 OCR ONNX model."),
    ] = None,
    ocr_int8_fragment: Annotated[
        Path | None,
        typer.Option(
            "--ocr-int8-fragment",
            help="Path to OCR INT8 manifest.int8.fragment.json (defaults alongside ONNX).",
        ),
    ] = None,
    ocr_report: Annotated[
        Path | None,
        typer.Option("--ocr-report", help="Path to OCR accuracy-report.json."),
    ] = None,
    charset: Annotated[
        Path | None,
        typer.Option("--charset", help="Optional override path for OCR charset.txt."),
    ] = None,
    source_git_hash: Annotated[
        str | None,
        typer.Option("--source-git-hash", help="Optional 7-40 hex git commit hash override."),
    ] = None,
    schema: Annotated[
        Path | None,
        typer.Option("--schema", help="Optional path to Contract A manifest.schema.json."),
    ] = None,
    created_utc: Annotated[
        str | None,
        typer.Option(
            "--created-utc", help="Optional UTC timestamp override (YYYY-MM-DDTHH:MM:SSZ)."
        ),
    ] = None,
) -> None:
    """Assemble and validate a Contract A 0.1.0 model package before emission."""
    try:
        request = build_package_request(
            name=name,
            version=version,
            out=out,
            detector_fp32=detector_fp32,
            detector_fp32_fragment=detector_fp32_fragment,
            detector_int8=detector_int8,
            detector_int8_fragment=detector_int8_fragment,
            detector_report=detector_report,
            ocr_fp32=ocr_fp32,
            ocr_fp32_fragment=ocr_fp32_fragment,
            ocr_int8=ocr_int8,
            ocr_int8_fragment=ocr_int8_fragment,
            ocr_report=ocr_report,
            charset=charset,
            source_git_hash=source_git_hash,
            schema=schema,
            created_utc=created_utc,
        )
        manifest, validation_report = assemble_package(request)
        if not validation_report.valid:
            raise PackageValidationError(format_validation_report(validation_report))
        typer.echo(
            f"Packaged {manifest.package_name}@{manifest.package_version} to {request.out_dir} "
            f"(models={len(manifest.models)}, git={manifest.source_git_hash[:12]})"
        )
    except ExportError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=exc.exit_code) from exc


@app.command("validate")
def validate_command(
    package_dir: Annotated[
        Path,
        typer.Argument(help="Path to model package directory to validate."),
    ],
    schema: Annotated[
        Path | None,
        typer.Option("--schema", help="Optional path to Contract A manifest.schema.json."),
    ] = None,
    golden: Annotated[
        bool,
        typer.Option(
            "--golden/--no-golden",
            help="Validate golden/suite.json and .npy outputs when present.",
        ),
    ] = True,
) -> None:
    """Validate an existing Contract A 0.1.0 model package directory."""
    try:
        report = validate_package(package_dir, schema_path=schema, check_golden=golden)
        if not report.valid:
            for issue in report.issues:
                typer.echo(f"ERROR: {issue.format_line()}", err=True)
            raise typer.Exit(code=PackageValidationError.exit_code)
        typer.echo(format_validation_report(report))
    except ExportError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=exc.exit_code) from exc


def build_golden_request(
    *,
    out: Path,
    name: str,
    version: str,
    source_git_hash: str | None,
    include_int8: bool,
    schema: Path | None,
    created_utc: str | None,
) -> GoldenRequest:
    """Validate golden CLI inputs and construct an immutable GoldenRequest."""
    if out.exists() and not out.is_dir():
        raise InputValidationError(f"Output path exists and is not a directory: {out}")
    if not _is_creatable_dir(out):
        raise InputValidationError(f"Output directory is not writable: {out}")
    if schema is not None:
        _validate_readable_file(schema, "Manifest schema")

    try:
        return GoldenRequest(
            out_dir=out,
            package_name=name,
            package_version=version,
            source_git_hash=source_git_hash.lower() if source_git_hash is not None else None,
            include_int8=include_int8,
            schema_path=schema,
            created_utc=created_utc,
        )
    except ValueError as exc:
        raise InputValidationError(str(exc)) from exc


@app.command("golden")
def golden_command(
    out: Annotated[
        Path,
        typer.Option("--out", help="Output directory for the self-contained golden test package."),
    ],
    name: Annotated[
        str,
        typer.Option("--name", help="Golden package name."),
    ] = "edgealpr-golden-fixture",
    version: Annotated[
        str,
        typer.Option("--version", help="Golden package semantic version."),
    ] = "0.1.0",
    source_git_hash: Annotated[
        str | None,
        typer.Option("--source-git-hash", help="Optional 7-40 hex git commit hash override."),
    ] = None,
    include_int8: Annotated[
        bool,
        typer.Option(
            "--include-int8/--no-include-int8",
            help="Include QDQ INT8 toy models and golden cases.",
        ),
    ] = True,
    schema: Annotated[
        Path | None,
        typer.Option("--schema", help="Optional path to Contract A manifest.schema.json."),
    ] = None,
    created_utc: Annotated[
        str | None,
        typer.Option(
            "--created-utc", help="Optional UTC timestamp override (YYYY-MM-DDTHH:MM:SSZ)."
        ),
    ] = None,
) -> None:
    """Generate a self-contained golden test package with toy ONNX models and .npy tensors."""
    try:
        request = build_golden_request(
            out=out,
            name=name,
            version=version,
            source_git_hash=source_git_hash,
            include_int8=include_int8,
            schema=schema,
            created_utc=created_utc,
        )
        manifest, suite, report = generate_golden_package(request)
        if not report.valid:
            raise GoldenGenerationError(format_validation_report(report))
        typer.echo(
            f"Generated golden package {manifest.package_name}@{manifest.package_version} "
            f"to {request.out_dir} (models={len(manifest.models)}, cases={len(suite.cases)})"
        )
    except ExportError as exc:
        typer.echo(f"ERROR: {exc}", err=True)
        raise typer.Exit(code=exc.exit_code) from exc

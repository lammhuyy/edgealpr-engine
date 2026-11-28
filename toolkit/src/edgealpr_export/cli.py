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

from edgealpr_export.errors import ExportError, InputValidationError
from edgealpr_export.export.checkpoints import load_checkpoint
from edgealpr_export.export.exporter import export_fp32_onnx
from edgealpr_export.manifest_fragment.builder import (
    build_draft_manifest_fragment,
    write_charset_file,
    write_fragment_file,
)
from edgealpr_export.manifest_fragment.provenance import collect_provenance
from edgealpr_export.manifest_fragment.validator import validate_draft_manifest_fragment
from edgealpr_export.parity.verifier import verify_parity
from edgealpr_export.types import ExportRequest, ModelRole, OcrPostprocessSpec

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

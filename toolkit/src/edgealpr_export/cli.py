"""Typer CLI entry point for edgealpr-export."""

from __future__ import annotations

import math
import os
from enum import Enum
from pathlib import Path
from typing import Annotated

import typer

from edgealpr_export.errors import ExportError, InputValidationError
from edgealpr_export.types import ExportRequest, ModelRole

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


def _run_export(request: ExportRequest) -> None:
    """Execute staged FP32 export, parity verification, and manifest commit."""
    raise ExportError(
        f"Export pipeline not yet implemented for role={request.role!r}; pending Phase 3 (US1)."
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

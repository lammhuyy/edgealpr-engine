"""Contract A 0.1.0 model package staging, validate-before-emit, and atomic commit."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path

from edgealpr_export.errors import InputValidationError, PackageValidationError
from edgealpr_export.package.inputs import load_package_inputs
from edgealpr_export.types import ModelEntry, PackageManifest, PackageRequest, ValidationReport
from edgealpr_export.validate.validator import (
    format_validation_report,
    scan_forbidden_engine_files,
    validate_package,
)


def serialize_package_manifest(manifest: PackageManifest) -> str:
    """Serialize PackageManifest deterministically with sorted keys and LF newline."""
    return json.dumps(manifest.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


def serialize_package_manifest_deterministic(manifest: PackageManifest) -> str:
    """Serialize PackageManifest deterministically excluding created_utc."""
    return (
        json.dumps(manifest.to_deterministic_dict(), indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    )


def _canonical_model_order(models: Sequence[ModelEntry]) -> tuple[ModelEntry, ...]:
    return tuple(
        sorted(
            models,
            key=lambda m: (0 if m.role == "detector" else 1, 0 if m.precision == "fp32" else 1),
        )
    )


def _resolve_staging_target(staging_root: Path, rel_path: str) -> Path:
    if not rel_path or rel_path.startswith("/"):
        raise PackageValidationError(f"Package path must be relative: {rel_path!r}")
    candidate = Path(rel_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        raise PackageValidationError(f"Package path escapes staging directory: {rel_path!r}")
    resolved = (staging_root / candidate).resolve()
    if not resolved.is_relative_to(staging_root.resolve()):
        raise PackageValidationError(f"Package path escapes staging directory: {rel_path!r}")
    return resolved


def commit_staged_files(staged_files: Sequence[tuple[Path, str]], out_dir: Path) -> None:
    """Atomically commit validated staged files into out_dir."""
    try:
        out_dir.mkdir(parents=True, exist_ok=True)
        for staged_path, rel_name in staged_files:
            dest_path = out_dir / rel_name
            dest_path.parent.mkdir(parents=True, exist_ok=True)
            tmp_dest = dest_path.parent / f".{dest_path.name}.tmp"
            try:
                shutil.copy2(staged_path, tmp_dest)
                os.replace(tmp_dest, dest_path)
            finally:
                if tmp_dest.exists():
                    tmp_dest.unlink(missing_ok=True)
    except OSError as exc:
        raise InputValidationError(
            f"Unable to create or write package output directory {out_dir}: {exc}"
        ) from exc


def assemble_package(
    request: PackageRequest,
    *,
    repo_dir: Path | None = None,
) -> tuple[PackageManifest, ValidationReport]:
    """Assemble, validate in isolated staging, and atomically commit a model package."""
    if request.out_dir.exists() and request.out_dir.is_dir():
        forbidden = scan_forbidden_engine_files(request.out_dir.resolve())
        if forbidden:
            raise PackageValidationError("\n".join(issue.format_line() for issue in forbidden))

    resolved = load_package_inputs(request, repo_dir=repo_dir)
    created_utc = (
        request.created_utc
        if request.created_utc is not None
        else datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    )

    try:
        manifest = PackageManifest(
            contract_version="0.1.0",
            package_name=request.package_name,
            package_version=request.package_version,
            created_utc=created_utc,
            source_git_hash=resolved.source_git_hash,
            models=_canonical_model_order(resolved.models),
            metrics=resolved.metrics,
        )
    except ValueError as exc:
        raise PackageValidationError(f"Invalid package manifest metadata: {exc}") from exc

    with tempfile.TemporaryDirectory(prefix="edgealpr-package-") as tmp_dir_str:
        staging_dir = Path(tmp_dir_str)
        staged_files: list[tuple[Path, str]] = []

        for rel_onnx, src_onnx in sorted(resolved.model_source_paths.items()):
            dest_onnx = _resolve_staging_target(staging_dir, rel_onnx)
            dest_onnx.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src_onnx, dest_onnx)
            staged_files.append((dest_onnx, rel_onnx))

        dest_charset = _resolve_staging_target(staging_dir, resolved.charset_rel_path)
        dest_charset.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(resolved.charset_source_path, dest_charset)
        staged_files.append((dest_charset, resolved.charset_rel_path))

        staged_manifest = staging_dir / "manifest.json"
        with staged_manifest.open("w", encoding="utf-8", newline="\n") as fh:
            fh.write(serialize_package_manifest(manifest))
        staged_files.append((staged_manifest, "manifest.json"))

        report = validate_package(
            staging_dir,
            schema_path=request.schema_path,
            check_golden=False,
        )
        if not report.valid:
            raise PackageValidationError(format_validation_report(report))

        commit_staged_files(staged_files, request.out_dir)

    return manifest, report

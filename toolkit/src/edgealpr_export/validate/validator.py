"""Full Contract A 0.1.0 model package validator."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any, cast

from edgealpr_export.errors import InputValidationError
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.types import ValidationIssue, ValidationReport
from edgealpr_export.validate.onnx_checker import check_onnx_model_contract
from edgealpr_export.validate.schema import (
    SUPPORTED_CONTRACT_MAJOR,
    load_golden_suite_schema,
    load_manifest_schema,
    validate_json_against_schema,
)

_FORBIDDEN_ENGINE_GLOBS: tuple[str, ...] = ("*.engine", "*.plan")


def _reject_json_constant(constant: str) -> object:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed")


def _resolve_contained_path(package_root: Path, rel_path: str) -> Path | None:
    if not rel_path or rel_path.startswith("/"):
        return None
    candidate = Path(rel_path)
    if candidate.is_absolute() or ".." in candidate.parts:
        return None
    resolved = (package_root / candidate).resolve()
    if not resolved.is_relative_to(package_root):
        return None
    return resolved


def _scan_forbidden_engine_files(package_dir: Path) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    seen: set[Path] = set()
    for pattern in _FORBIDDEN_ENGINE_GLOBS:
        for found in sorted(package_dir.rglob(pattern)):
            if found in seen:
                continue
            seen.add(found)
            rel = str(found.relative_to(package_dir))
            issues.append(
                ValidationIssue(
                    category="forbidden_file",
                    path=rel,
                    message=f"Forbidden TensorRT engine artifact in package directory: {rel}",
                )
            )
    return issues


def _extract_ocr_class_dim(model_obj: Mapping[str, Any]) -> int | None:
    output_obj = model_obj.get("output")
    if not isinstance(output_obj, Mapping):
        return None
    tensors = output_obj.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        return None
    shape = tensors[0].get("shape") if isinstance(tensors[0], Mapping) else None
    if not isinstance(shape, list) or not shape:
        return None
    last_dim = shape[-1]
    if isinstance(last_dim, int) and not isinstance(last_dim, bool):
        return last_dim
    return None


def _validate_ocr_charset(
    package_root: Path,
    model_obj: Mapping[str, Any],
    *,
    model_index: int,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    post = cast(Mapping[str, Any], model_obj["postprocess"])
    charset_rel = str(post["charset_file"])
    blank_idx = int(post["blank_token_index"])
    charset_issue_path = f"models[{model_index}].postprocess.charset_file"

    charset_path = _resolve_contained_path(package_root, charset_rel)
    if charset_path is None:
        issues.append(
            ValidationIssue(
                category="charset",
                path=charset_issue_path,
                message=f"charset_file escapes package directory: {charset_rel}",
            )
        )
        return issues

    if not charset_path.is_file():
        issues.append(
            ValidationIssue(
                category="charset",
                path=charset_issue_path,
                message=f"Referenced charset_file not found: {charset_rel}",
            )
        )
        return issues

    try:
        lines = charset_path.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        issues.append(
            ValidationIssue(
                category="charset",
                path=charset_issue_path,
                message=f"Unable to decode UTF-8 charset_file {charset_rel}: {exc}",
            )
        )
        return issues

    if not lines:
        issues.append(
            ValidationIssue(
                category="charset",
                path=charset_issue_path,
                message=f"charset_file {charset_rel} must not be empty",
            )
        )
        return issues

    if not (0 <= blank_idx < len(lines)):
        issues.append(
            ValidationIssue(
                category="charset",
                path=f"models[{model_index}].postprocess.blank_token_index",
                message=(
                    f"blank_token_index ({blank_idx}) out of range [0, {len(lines) - 1}] "
                    f"for {charset_rel}"
                ),
            )
        )

    expected_classes = _extract_ocr_class_dim(model_obj)
    if expected_classes is not None and len(lines) != expected_classes:
        issues.append(
            ValidationIssue(
                category="charset",
                path=charset_issue_path,
                message=(
                    f"charset_file {charset_rel} has {len(lines)} tokens, "
                    f"expected {expected_classes} from OCR output tensor shape"
                ),
            )
        )
    return issues


def _validate_golden_suite_schema_only(
    package_root: Path,
    models_by_pair: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[int, list[ValidationIssue]]:
    """Validate golden/suite.json structure and case references (T021 adds .npy & ORT checks)."""
    suite_path = package_root / "golden" / "suite.json"
    issues: list[ValidationIssue] = []

    try:
        raw_text = suite_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        issues.append(
            ValidationIssue(
                category="golden",
                path="golden/suite.json",
                message=f"Failed to read or parse golden/suite.json: {exc}",
            )
        )
        return 0, issues

    if not isinstance(parsed, dict):
        issues.append(
            ValidationIssue(
                category="golden",
                path="golden/suite.json",
                message="golden/suite.json must contain a JSON object",
            )
        )
        return 0, issues

    suite_schema = load_golden_suite_schema()
    schema_issues = validate_json_against_schema(parsed, suite_schema, category="golden")
    if schema_issues:
        return 0, [
            ValidationIssue(
                category="golden",
                path=f"golden/suite.json:{iss.path}",
                message=iss.message,
            )
            for iss in schema_issues
        ]

    cases = cast(list[Mapping[str, Any]], parsed["cases"])
    tolerances = cast(Mapping[str, Any], parsed["tolerances"])
    seen_ids: set[str] = set()
    for idx, case in enumerate(cases):
        case_id = str(case["id"])
        role = str(case["role"])
        precision = str(case["precision"])
        if case_id in seen_ids:
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:cases[{idx}].id",
                    message=f"Duplicate golden case id {case_id!r}",
                )
            )
        seen_ids.add(case_id)
        if precision not in tolerances:
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:cases[{idx}].precision",
                    message=f"No tolerance entry for precision {precision!r} in suite.json",
                )
            )
        if (role, precision) not in models_by_pair:
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:cases[{idx}]",
                    message=(
                        f"Golden case {case_id!r} references ({role!r}, {precision!r}) "
                        "missing from manifest.json"
                    ),
                )
            )

    return len(cases), issues


def validate_package(
    package_dir: Path,
    *,
    schema_path: Path | None = None,
    check_golden: bool = True,
) -> ValidationReport:
    """Validate a Contract A 0.1.0 model package directory without raising on defects."""
    if not package_dir.exists():
        raise InputValidationError(f"Package path does not exist: {package_dir}")
    if not package_dir.is_dir():
        raise InputValidationError(f"Package path is not a directory: {package_dir}")
    if not os.access(package_dir, os.R_OK | os.X_OK):
        raise InputValidationError(f"Package directory is not readable: {package_dir}")

    schema_dict, _ = load_manifest_schema(schema_path)
    pkg_root = package_dir.resolve()
    issues: list[ValidationIssue] = []

    issues.extend(_scan_forbidden_engine_files(pkg_root))

    manifest_path = pkg_root / "manifest.json"
    if not manifest_path.is_file():
        issues.append(
            ValidationIssue(
                category="json",
                path="manifest.json",
                message=f"manifest.json not found in {package_dir}",
            )
        )
        return ValidationReport(
            package_dir=package_dir,
            valid=False,
            issues=tuple(issues),
        )

    try:
        manifest_text = manifest_path.read_text(encoding="utf-8")
        parsed_raw = json.loads(manifest_text, parse_constant=_reject_json_constant)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError) as exc:
        issues.append(
            ValidationIssue(
                category="json",
                path="manifest.json",
                message=f"Invalid JSON in manifest.json: {exc}",
            )
        )
        return ValidationReport(
            package_dir=package_dir,
            valid=False,
            issues=tuple(issues),
        )

    if not isinstance(parsed_raw, dict):
        issues.append(
            ValidationIssue(
                category="json",
                path="manifest.json",
                message="manifest.json root must be a JSON object",
            )
        )
        return ValidationReport(
            package_dir=package_dir,
            valid=False,
            issues=tuple(issues),
        )

    manifest = cast(dict[str, Any], parsed_raw)
    raw_name = manifest.get("package_name")
    raw_ver = manifest.get("package_version")
    pkg_name = raw_name if isinstance(raw_name, str) else None
    pkg_ver = raw_ver if isinstance(raw_ver, str) else None
    models_raw = manifest.get("models")
    model_count = len(models_raw) if isinstance(models_raw, list) else 0

    schema_issues = validate_json_against_schema(manifest, schema_dict, category="schema")
    if schema_issues:
        issues.extend(schema_issues)
        return ValidationReport(
            package_dir=package_dir,
            valid=False,
            package_name=pkg_name,
            package_version=pkg_ver,
            model_count=model_count,
            issues=tuple(issues),
        )

    contract_major = int(str(manifest["contract_version"]).split(".", 1)[0])
    if contract_major != SUPPORTED_CONTRACT_MAJOR:
        issues.append(
            ValidationIssue(
                category="semantic",
                path="contract_version",
                message=(
                    f"Unsupported contract_version major {contract_major} "
                    f"(expected {SUPPORTED_CONTRACT_MAJOR})"
                ),
            )
        )

    seen_pairs: dict[tuple[str, str], Mapping[str, Any]] = {}
    roles_present: set[str] = set()
    int8_roles: set[str] = set()

    for idx, model_obj in enumerate(cast(list[Mapping[str, Any]], manifest["models"])):
        role = str(model_obj["role"])
        precision = str(model_obj["precision"])
        roles_present.add(role)
        if precision == "int8":
            int8_roles.add(role)

        pair = (role, precision)
        if pair in seen_pairs:
            issues.append(
                ValidationIssue(
                    category="semantic",
                    path=f"models[{idx}]",
                    message=f"Duplicate model entry for (role={role!r}, precision={precision!r})",
                )
            )
        else:
            seen_pairs[pair] = model_obj

        norm = cast(Mapping[str, Any], model_obj["input"]["normalization"])
        if "mean" in norm and len(norm["mean"]) != len(norm["std"]):
            issues.append(
                ValidationIssue(
                    category="semantic",
                    path=f"models[{idx}].input.normalization",
                    message="mean and std array lengths must match",
                )
            )

        rel_file = str(model_obj["file"])
        resolved_model = _resolve_contained_path(pkg_root, rel_file)
        if resolved_model is None:
            issues.append(
                ValidationIssue(
                    category="semantic",
                    path=f"models[{idx}].file",
                    message=f"Model file path escapes package directory: {rel_file}",
                )
            )
        elif not resolved_model.is_file():
            issues.append(
                ValidationIssue(
                    category="checksum",
                    path=f"models[{idx}].file",
                    message=f"Referenced model file not found: {rel_file}",
                )
            )
        else:
            actual_sha256 = compute_sha256(resolved_model)
            expected_sha256 = str(model_obj["sha256"])
            if actual_sha256 != expected_sha256:
                issues.append(
                    ValidationIssue(
                        category="checksum",
                        path=f"models[{idx}].sha256",
                        message=(
                            f"SHA-256 mismatch for {rel_file}: "
                            f"expected {expected_sha256}, got {actual_sha256}"
                        ),
                    )
                )
            issues.extend(check_onnx_model_contract(resolved_model, model_obj, model_index=idx))

        if role == "ocr":
            issues.extend(_validate_ocr_charset(pkg_root, model_obj, model_index=idx))

    for required_role in ("detector", "ocr"):
        if required_role not in roles_present:
            issues.append(
                ValidationIssue(
                    category="semantic",
                    path="models",
                    message=f"Missing required model role {required_role!r}",
                )
            )

    metrics_obj = cast(Mapping[str, Any], manifest["metrics"])
    for role in sorted(int8_roles):
        role_metrics = cast(Mapping[str, Any], metrics_obj.get(role, {}))
        if "int8" not in role_metrics:
            issues.append(
                ValidationIssue(
                    category="semantic",
                    path=f"metrics.{role}.int8",
                    message=f"metrics.{role}.int8 is required when an int8 {role} model is present",
                )
            )

    golden_cases = 0
    if check_golden and (pkg_root / "golden" / "suite.json").is_file():
        golden_cases, golden_issues = _validate_golden_suite_schema_only(pkg_root, seen_pairs)
        issues.extend(golden_issues)

    return ValidationReport(
        package_dir=package_dir,
        valid=len(issues) == 0,
        package_name=pkg_name,
        package_version=pkg_ver,
        model_count=model_count,
        golden_case_count=golden_cases,
        issues=tuple(issues),
    )


def format_validation_report(report: ValidationReport) -> str:
    """Format a ValidationReport for stdout (valid) or stderr diagnostics (invalid)."""
    if report.valid:
        golden_part = (
            f", golden_cases={report.golden_case_count}" if report.golden_case_count > 0 else ""
        )
        return (
            f"VALID: {report.package_dir} "
            f"(package={report.package_name}@{report.package_version}, "
            f"models={report.model_count}{golden_part})"
        )
    return "\n".join(issue.format_line() for issue in report.issues)

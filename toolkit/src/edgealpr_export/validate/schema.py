"""Contract A 0.1.0 and Golden Suite Draft 2020-12 JSON Schema loading and validation."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any, cast

import jsonschema
from jsonschema import Draft202012Validator, FormatChecker

from edgealpr_export.errors import InputValidationError, ManifestValidationError
from edgealpr_export.types import ValidationCategory, ValidationIssue

SUPPORTED_CONTRACT_MAJOR = 0
_SCHEMAS_PACKAGE = "edgealpr_export.manifest_fragment.schemas"
_MONOREPO_RELATIVE_SCHEMA = Path("contracts") / "model-package" / "manifest.schema.json"


def _reject_json_constant(constant: str) -> object:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed")


def resolve_manifest_schema_path(override: Path | None = None) -> Path | None:
    """Resolve Contract A manifest.schema.json: explicit override, monorepo sibling, or None."""
    if override is not None:
        if not override.exists():
            raise InputValidationError(f"Schema path does not exist: {override}")
        if not override.is_file():
            raise InputValidationError(f"Schema path is not a regular file: {override}")
        if not os.access(override, os.R_OK):
            raise InputValidationError(f"Schema file is not readable: {override}")
        return override

    here = Path(__file__).resolve()
    for ancestor in here.parents:
        candidate = ancestor / _MONOREPO_RELATIVE_SCHEMA
        if candidate.is_file():
            return candidate
    return None


def load_manifest_schema(schema_path: Path | None = None) -> tuple[dict[str, Any], str]:
    """Load and validate Contract A manifest.schema.json with bundled fallback."""
    resolved = resolve_manifest_schema_path(schema_path)
    if resolved is not None:
        try:
            raw_text = resolved.read_text(encoding="utf-8")
            parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise InputValidationError(f"Unable to load schema {resolved}: {exc}") from exc
        source_label = str(resolved)
    else:
        resource = resources.files(_SCHEMAS_PACKAGE).joinpath("manifest.schema.json")
        try:
            raw_text = resource.read_text(encoding="utf-8")
            parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
        except (OSError, json.JSONDecodeError, ValueError) as exc:
            raise ManifestValidationError(
                f"Unable to load bundled manifest.schema.json: {exc}"
            ) from exc
        source_label = f"bundled:{_SCHEMAS_PACKAGE}/manifest.schema.json"

    if not isinstance(parsed, dict):
        raise InputValidationError(f"Schema {source_label} must contain a JSON object.")

    schema_dict = cast(dict[str, Any], parsed)
    try:
        Draft202012Validator.check_schema(schema_dict)
    except jsonschema.SchemaError as exc:
        raise InputValidationError(f"Invalid JSON Schema {source_label}: {exc.message}") from exc
    return schema_dict, source_label


def load_golden_suite_schema() -> dict[str, Any]:
    """Load and check bundled golden-suite.schema.json."""
    resource = resources.files(_SCHEMAS_PACKAGE).joinpath("golden-suite.schema.json")
    try:
        raw_text = resource.read_text(encoding="utf-8")
        parsed = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        raise ManifestValidationError(
            f"Unable to load bundled golden-suite.schema.json: {exc}"
        ) from exc

    if not isinstance(parsed, dict):
        raise ManifestValidationError(
            "Bundled golden-suite.schema.json must contain a JSON object."
        )

    schema_dict = cast(dict[str, Any], parsed)
    try:
        Draft202012Validator.check_schema(schema_dict)
    except jsonschema.SchemaError as exc:
        raise ManifestValidationError(
            f"Invalid bundled golden-suite.schema.json: {exc.message}"
        ) from exc
    return schema_dict


def validate_json_against_schema(
    payload: Mapping[str, Any],
    schema: Mapping[str, Any],
    *,
    category: ValidationCategory = "schema",
) -> list[ValidationIssue]:
    """Validate a JSON mapping against a Draft 2020-12 JSON Schema."""
    validator = Draft202012Validator(dict(schema), format_checker=FormatChecker())
    issues: list[ValidationIssue] = []
    errors = sorted(validator.iter_errors(payload), key=lambda e: [str(p) for p in e.absolute_path])
    for err in errors:
        path = ".".join(str(p) for p in err.absolute_path) or "<root>"
        issues.append(ValidationIssue(category=category, path=path, message=err.message))
    return issues

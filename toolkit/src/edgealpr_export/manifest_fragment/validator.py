"""Draft 2020-12 schema and semantic validation for manifest.fragment.json."""

from __future__ import annotations

import json
from collections.abc import Mapping
from importlib import resources
from pathlib import Path
from typing import Any, cast

from jsonschema import Draft202012Validator, FormatChecker

from edgealpr_export.errors import ManifestValidationError
from edgealpr_export.manifest_fragment.provenance import compute_sha256

_SCHEMAS_PACKAGE = "edgealpr_export.manifest_fragment.schemas"


def _load_bundled_schema(filename: str) -> dict[str, Any]:
    resource = resources.files(_SCHEMAS_PACKAGE).joinpath(filename)
    raw = resource.read_text(encoding="utf-8")
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ManifestValidationError(f"Bundled schema {filename} must be a JSON object.")
    return cast(dict[str, Any], parsed)


def _extract_ocr_class_dim(model_obj: Mapping[str, Any]) -> int | None:
    output_obj = model_obj.get("output")
    if not isinstance(output_obj, Mapping):
        return None
    tensors = output_obj.get("tensors")
    if not isinstance(tensors, list) or not tensors:
        return None
    first_tensor = tensors[0]
    if not isinstance(first_tensor, Mapping):
        return None
    out_shape = first_tensor.get("shape")
    if not isinstance(out_shape, list) or not out_shape:
        return None
    last_dim = out_shape[-1]
    if isinstance(last_dim, int) and not isinstance(last_dim, bool):
        return last_dim
    return None


def validate_schema_payload(
    payload: Mapping[str, Any],
    schema_filename: str,
    *,
    label: str = "payload",
) -> list[str]:
    """Validate a JSON mapping against a bundled Draft 2020-12 schema."""
    schema = _load_bundled_schema(schema_filename)
    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())
    errors: list[str] = []
    for err in sorted(validator.iter_errors(payload), key=lambda e: list(e.absolute_path)):
        path = ".".join(str(p) for p in err.absolute_path) or "<root>"
        errors.append(f"{label} [{path}]: {err.message}")
    return errors


def _validate_model_entry_contract(model_obj: object) -> list[str]:
    contract_schema = _load_bundled_schema("manifest.schema.json")
    Draft202012Validator.check_schema(contract_schema)
    model_entry_schema: dict[str, Any] = {
        "$schema": contract_schema.get("$schema", "https://json-schema.org/draft/2020-12/schema"),
        "$defs": contract_schema["$defs"],
        "$ref": "#/$defs/modelEntry",
    }
    model_validator = Draft202012Validator(model_entry_schema, format_checker=FormatChecker())
    errors: list[str] = []
    for err in sorted(model_validator.iter_errors(model_obj), key=lambda e: list(e.absolute_path)):
        path = ".".join(str(p) for p in err.absolute_path) or "<model>"
        errors.append(f"contract 0.1.0 modelEntry [{path}]: {err.message}")
    return errors


def _validate_fragment_artifacts(
    model_obj: object,
    staging_dir: Path,
    *,
    forbidden_globs: tuple[str, ...],
) -> list[str]:
    errors: list[str] = []
    if isinstance(model_obj, Mapping):
        input_obj = model_obj.get("input")
        if isinstance(input_obj, Mapping):
            norm = input_obj.get("normalization")
            if (
                isinstance(norm, Mapping)
                and "mean" in norm
                and "std" in norm
                and isinstance(norm["mean"], list)
                and isinstance(norm["std"], list)
                and len(norm["mean"]) != len(norm["std"])
            ):
                errors.append("model.input.normalization: mean and std lengths must match")

        staging_resolved = staging_dir.resolve()
        model_file = model_obj.get("file")
        if isinstance(model_file, str):
            model_path = (staging_dir / model_file).resolve()
            if not model_path.is_relative_to(staging_resolved):
                errors.append(f"model.file escapes output directory: {model_file}")
            elif not model_path.is_file():
                errors.append(f"model.file not found: {model_path}")
            else:
                actual_hash = compute_sha256(model_path)
                expected_hash = model_obj.get("sha256")
                if actual_hash != expected_hash:
                    errors.append(
                        f"model.sha256 mismatch for {model_file}: "
                        f"expected {expected_hash}, got {actual_hash}"
                    )

        if model_obj.get("role") == "ocr":
            postprocess = model_obj.get("postprocess")
            if isinstance(postprocess, Mapping):
                charset_rel = postprocess.get("charset_file")
                blank_idx = postprocess.get("blank_token_index")
                if isinstance(charset_rel, str):
                    charset_path = (staging_dir / charset_rel).resolve()
                    if not charset_path.is_relative_to(staging_resolved):
                        errors.append("model.postprocess.charset_file escapes output directory")
                    elif not charset_path.is_file():
                        errors.append(f"model.postprocess.charset_file not found: {charset_path}")
                    else:
                        lines = charset_path.read_text(encoding="utf-8").splitlines()
                        if not lines:
                            errors.append("model.postprocess.charset_file must not be empty")
                        else:
                            if (
                                isinstance(blank_idx, int)
                                and not isinstance(blank_idx, bool)
                                and not (0 <= blank_idx < len(lines))
                            ):
                                errors.append(
                                    f"model.postprocess.blank_token_index ({blank_idx}) "
                                    f"out of range [0, {len(lines) - 1}]"
                                )
                            expected_classes = _extract_ocr_class_dim(model_obj)
                            if expected_classes is not None and len(lines) != expected_classes:
                                errors.append(
                                    f"model.postprocess.charset_file length ({len(lines)}) "
                                    f"does not match OCR output class dimension "
                                    f"({expected_classes})"
                                )

    for forbidden_ext in forbidden_globs:
        for forbidden_file in staging_dir.rglob(forbidden_ext):
            errors.append(
                f"Forbidden serialized engine/cache artifact in output directory: "
                f"{forbidden_file.relative_to(staging_dir)}"
            )

    return errors


def _validate_fragment_common(
    fragment_data: Mapping[str, Any],
    *,
    fragment_schema_name: str,
    staging_dir: Path,
    forbidden_globs: tuple[str, ...],
) -> None:
    errors: list[str] = []
    errors.extend(
        validate_schema_payload(
            fragment_data,
            fragment_schema_name,
            label="fragment schema",
        )
    )
    model_obj = fragment_data.get("model")
    errors.extend(_validate_model_entry_contract(model_obj))
    errors.extend(
        _validate_fragment_artifacts(
            model_obj,
            staging_dir,
            forbidden_globs=forbidden_globs,
        )
    )
    if errors:
        raise ManifestValidationError("; ".join(errors))


def validate_draft_manifest_fragment(
    fragment_data: Mapping[str, Any],
    staging_dir: Path,
) -> None:
    """Validate FP32 fragment against bundled schemas, Contract A 0.1.0, and staging files."""
    _validate_fragment_common(
        fragment_data,
        fragment_schema_name="draft-manifest-fragment.schema.json",
        staging_dir=staging_dir,
        forbidden_globs=("*.engine", "*.plan"),
    )


def validate_int8_manifest_fragment(
    fragment_data: Mapping[str, Any],
    staging_dir: Path,
) -> None:
    """Validate INT8 fragment against bundled schemas, Contract A 0.1.0, and staging files."""
    _validate_fragment_common(
        fragment_data,
        fragment_schema_name="int8-manifest-fragment.schema.json",
        staging_dir=staging_dir,
        forbidden_globs=("*.engine", "*.plan", "*.cache"),
    )


def validate_accuracy_report(report_data: Mapping[str, Any]) -> None:
    """Validate FP32-vs-INT8 accuracy report against accuracy-report.schema.json."""
    errors = validate_schema_payload(
        report_data,
        "accuracy-report.schema.json",
        label="accuracy report schema",
    )
    gate = report_data.get("gate")
    if isinstance(gate, Mapping):
        if report_data.get("releasable") != gate.get("passed"):
            errors.append("accuracy report: releasable must match gate.passed")
        if gate.get("role") != report_data.get("role"):
            errors.append("accuracy report: gate.role must match role")
    if errors:
        raise ManifestValidationError("; ".join(errors))

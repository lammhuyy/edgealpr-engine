#!/usr/bin/env python3
"""Standalone validator for EdgeALPR Contract A (model-package) manifests.

Depends only on the Python standard library and `jsonschema`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import jsonschema
from jsonschema import Draft202012Validator, FormatChecker

SUPPORTED_CONTRACT_MAJOR = 0
DEFAULT_SCHEMA_PATH = Path(__file__).resolve().parent / "manifest.schema.json"


def compute_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_semantics(manifest: dict[str, Any], package_dir: Path | None) -> list[str]:
    errors: list[str] = []

    major = int(manifest["contract_version"].split(".", 1)[0])
    if major != SUPPORTED_CONTRACT_MAJOR:
        errors.append(
            f"Unsupported contract_version major {major} (expected {SUPPORTED_CONTRACT_MAJOR})"
        )

    seen_pairs: set[tuple[str, str]] = set()
    roles_present: set[str] = set()
    int8_roles: set[str] = set()

    for idx, model in enumerate(manifest.get("models", [])):
        role = model["role"]
        precision = model["precision"]
        roles_present.add(role)
        if precision == "int8":
            int8_roles.add(role)

        pair = (role, precision)
        if pair in seen_pairs:
            errors.append(f"models[{idx}]: duplicate (role={role!r}, precision={precision!r})")
        seen_pairs.add(pair)

        norm = model["input"]["normalization"]
        if "mean" in norm and len(norm["mean"]) != len(norm["std"]):
            errors.append(
                f"models[{idx}].input.normalization: mean and std lengths must match"
            )

        if package_dir is not None:
            model_path = (package_dir / model["file"]).resolve()
            if not model_path.is_relative_to(package_dir.resolve()):
                errors.append(f"models[{idx}].file escapes package directory: {model['file']}")
            elif not model_path.is_file():
                errors.append(f"models[{idx}].file not found: {model_path}")
            else:
                actual_hash = compute_sha256(model_path)
                if actual_hash != model["sha256"]:
                    errors.append(
                        f"models[{idx}].sha256 mismatch for {model['file']}: "
                        f"expected {model['sha256']}, got {actual_hash}"
                    )

            if role == "ocr":
                charset_rel = model["postprocess"]["charset_file"]
                charset_path = (package_dir / charset_rel).resolve()
                if not charset_path.is_relative_to(package_dir.resolve()):
                    errors.append(
                        f"models[{idx}].postprocess.charset_file escapes package directory"
                    )
                elif not charset_path.is_file():
                    errors.append(f"models[{idx}].postprocess.charset_file not found: {charset_path}")

    for required_role in ("detector", "ocr"):
        if required_role not in roles_present:
            errors.append(f"models[]: missing required role {required_role!r}")

    metrics = manifest.get("metrics", {})
    for role in int8_roles:
        if "int8" not in metrics.get(role, {}):
            errors.append(f"metrics.{role}.int8 is required when an int8 {role} model is present")

    if package_dir is not None:
        for engine_file in package_dir.rglob("*.engine"):
            errors.append(
                f"Forbidden TensorRT engine file in package directory: {engine_file.relative_to(package_dir)}"
            )

    return errors


def validate_manifest(
    manifest_path: Path, schema_path: Path, verify_files: bool
) -> list[str]:
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))

    Draft202012Validator.check_schema(schema)
    validator = Draft202012Validator(schema, format_checker=FormatChecker())

    errors: list[str] = []
    for err in sorted(validator.iter_errors(manifest), key=lambda e: list(e.absolute_path)):
        path = ".".join(str(p) for p in err.absolute_path) or "<root>"
        errors.append(f"schema [{path}]: {err.message}")

    if errors:
        return errors

    package_dir = manifest_path.resolve().parent if verify_files else None
    return validate_semantics(manifest, package_dir)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate an EdgeALPR model-package manifest.json."
    )
    parser.add_argument("manifest", type=Path, help="Path to manifest.json")
    parser.add_argument(
        "--schema",
        type=Path,
        default=DEFAULT_SCHEMA_PATH,
        help="Path to manifest.schema.json (default: sibling schema)",
    )
    parser.add_argument(
        "--verify-files",
        action="store_true",
        help="Verify referenced ONNX/charset files exist, match sha256, and no .engine files exist",
    )
    args = parser.parse_args(argv)

    try:
        errors = validate_manifest(args.manifest, args.schema, args.verify_files)
    except (OSError, json.JSONDecodeError, jsonschema.SchemaError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 2

    if errors:
        for err in errors:
            print(f"INVALID: {err}", file=sys.stderr)
        return 1

    print(f"VALID: {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

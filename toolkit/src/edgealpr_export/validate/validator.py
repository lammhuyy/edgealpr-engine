"""Full Contract A 0.1.0 model package validator."""

from __future__ import annotations

import ast
import json
import os
import struct
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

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


def scan_forbidden_engine_files(package_dir: Path) -> list[ValidationIssue]:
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


def _shapes_compatible_concrete(
    manifest_shape: Sequence[int | None],
    actual_shape: tuple[int, ...],
) -> bool:
    if len(manifest_shape) != len(actual_shape):
        return False
    for expected_dim, actual_dim in zip(manifest_shape, actual_shape, strict=True):
        if expected_dim is None:
            if actual_dim < 1:
                return False
        elif actual_dim != expected_dim:
            return False
    return True


def _read_npy_header(npy_path: Path) -> tuple[tuple[int, int], bool, str]:
    """Read and validate the .npy format magic/version, fortran_order, and dtype descr."""
    with npy_path.open("rb") as fh:
        magic = fh.read(6)
        if magic != b"\x93NUMPY":
            raise ValueError("Missing \\x93NUMPY magic header")
        ver_bytes = fh.read(2)
        if len(ver_bytes) != 2:
            raise ValueError("Truncated .npy version header")
        major, minor = ver_bytes[0], ver_bytes[1]
        if major < 1 or major > 3:
            raise ValueError(f"Unsupported .npy format version {(major, minor)}")
        if major == 1:
            len_bytes = fh.read(2)
            if len(len_bytes) != 2:
                raise ValueError("Truncated .npy v1.0 header length")
            header_len = int(struct.unpack("<H", len_bytes)[0])
            encoding = "latin1"
        else:
            len_bytes = fh.read(4)
            if len(len_bytes) != 4:
                raise ValueError("Truncated .npy v2/v3 header length")
            header_len = int(struct.unpack("<I", len_bytes)[0])
            encoding = "latin1" if major == 2 else "utf-8"

        header_raw = fh.read(header_len)
        if len(header_raw) != header_len:
            raise ValueError("Truncated .npy header dictionary")

    parsed = ast.literal_eval(header_raw.decode(encoding).strip())
    if not isinstance(parsed, dict):
        raise ValueError("Invalid .npy header metadata")
    fortran_order = bool(parsed["fortran_order"])
    descr = str(parsed["descr"])
    return (major, minor), fortran_order, descr


def _load_and_validate_npy(
    *,
    npy_path: Path,
    expected_shape: Sequence[int | None],
    expected_dtype: str,
    issue_path: str,
) -> tuple[npt.NDArray[Any] | None, list[ValidationIssue]]:
    issues: list[ValidationIssue] = []
    if not npy_path.is_file():
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=f"Golden tensor file not found: {npy_path.name}",
            )
        )
        return None, issues

    try:
        _, fortran_order, descr = _read_npy_header(npy_path)
    except Exception as exc:
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=f"Invalid .npy header in {npy_path.name}: {exc}",
            )
        )
        return None, issues

    if fortran_order:
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=f"Golden tensor {npy_path.name} must be C-contiguous (fortran_order=False)",
            )
        )

    try:
        parsed_dtype = np.dtype(descr)
    except (TypeError, ValueError) as exc:
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=f"Invalid .npy dtype descriptor {descr!r} in {npy_path.name}: {exc}",
            )
        )
        return None, issues
    if parsed_dtype.hasobject:
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=f"Golden tensor {npy_path.name} must not use object dtype",
            )
        )
        return None, issues
    if not descr.startswith(("<", "|")):
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=(
                    f"Golden tensor {npy_path.name} must be little-endian, got descr {descr!r}"
                ),
            )
        )

    try:
        arr = np.load(npy_path, allow_pickle=False)
    except Exception as exc:
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=f"Unable to load .npy tensor {npy_path.name}: {exc}",
            )
        )
        return None, issues

    if arr.dtype.name != expected_dtype:
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=(
                    f"Golden tensor {npy_path.name} dtype mismatch: "
                    f"expected {expected_dtype!r}, got {arr.dtype.name!r}"
                ),
            )
        )
    if not _shapes_compatible_concrete(expected_shape, arr.shape):
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=(
                    f"Golden tensor {npy_path.name} shape mismatch: "
                    f"expected compatible with {list(expected_shape)}, got {list(arr.shape)}"
                ),
            )
        )
    if np.issubdtype(arr.dtype, np.floating) and not bool(np.isfinite(arr).all()):
        issues.append(
            ValidationIssue(
                category="golden",
                path=issue_path,
                message=f"Golden tensor {npy_path.name} contains non-finite (NaN or Inf) values",
            )
        )

    return arr, issues


def _run_golden_case_ort(
    *,
    onnx_path: Path,
    input_name: str,
    input_arr: npt.NDArray[Any],
    expected_outputs: Sequence[npt.NDArray[Any]],
    atol: float,
    rtol: float,
    case_id: str,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

    try:
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
        raw_outputs = cast(list[object], session.run(None, {input_name: input_arr}))
    except Exception as exc:
        issues.append(
            ValidationIssue(
                category="golden",
                path=f"golden/suite.json:{case_id}",
                message=f"ONNX Runtime inference failed for golden case {case_id!r}: {exc}",
            )
        )
        return issues

    if len(raw_outputs) != len(expected_outputs):
        issues.append(
            ValidationIssue(
                category="golden",
                path=f"golden/suite.json:{case_id}",
                message=(
                    f"Golden case {case_id!r} output count mismatch: "
                    f"expected {len(expected_outputs)}, got {len(raw_outputs)}"
                ),
            )
        )
        return issues

    for idx, (actual_raw, expected) in enumerate(zip(raw_outputs, expected_outputs, strict=True)):
        actual = np.asarray(actual_raw)
        if actual.shape != expected.shape:
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:{case_id}.outputs[{idx}]",
                    message=(
                        f"Golden case {case_id!r} output[{idx}] shape mismatch: "
                        f"expected {list(expected.shape)}, got {list(actual.shape)}"
                    ),
                )
            )
            continue
        if actual.dtype != expected.dtype:
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:{case_id}.outputs[{idx}]",
                    message=(
                        f"Golden case {case_id!r} output[{idx}] dtype mismatch: "
                        f"expected {expected.dtype.name!r}, got {actual.dtype.name!r}"
                    ),
                )
            )
            continue
        if np.issubdtype(actual.dtype, np.floating) and not bool(np.isfinite(actual).all()):
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:{case_id}.outputs[{idx}]",
                    message=f"Golden case {case_id!r} output[{idx}] contains NaN/Inf values",
                )
            )
            continue

        abs_diff = np.abs(actual.astype(np.float64) - expected.astype(np.float64))
        bound = float(atol) + float(rtol) * np.abs(expected.astype(np.float64))
        if not bool(np.all(abs_diff <= bound)):
            max_diff = float(np.max(abs_diff))
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:{case_id}.outputs[{idx}]",
                    message=(
                        f"Golden case {case_id!r} output[{idx}] exceeded tolerance "
                        f"(max_abs_diff={max_diff:.3e}, atol={atol}, rtol={rtol})"
                    ),
                )
            )

    return issues


def _validate_golden_suite(
    package_root: Path,
    models_by_pair: Mapping[tuple[str, str], Mapping[str, Any]],
) -> tuple[int, list[ValidationIssue]]:
    """Validate golden/suite.json, .npy reference tensors, and live ORT output tolerances."""
    issues: list[ValidationIssue] = []
    golden_root = _resolve_contained_path(package_root, "golden")
    if golden_root is None:
        issues.append(
            ValidationIssue(
                category="golden",
                path="golden",
                message="golden directory escapes package directory via symlink",
            )
        )
        return 0, issues

    suite_path = _resolve_contained_path(package_root, "golden/suite.json")
    if suite_path is None or not suite_path.is_relative_to(golden_root):
        issues.append(
            ValidationIssue(
                category="golden",
                path="golden/suite.json",
                message="golden/suite.json escapes package directory via symlink",
            )
        )
        return 0, issues

    if not suite_path.is_file():
        raw_suite = package_root / "golden" / "suite.json"
        if raw_suite.exists() or raw_suite.is_symlink():
            issues.append(
                ValidationIssue(
                    category="golden",
                    path="golden/suite.json",
                    message="golden/suite.json is not a readable regular file",
                )
            )
        return 0, issues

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
    tolerances = cast(Mapping[str, Mapping[str, float]], parsed["tolerances"])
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
            continue

        model_entry = models_by_pair.get((role, precision))
        if model_entry is None:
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
            continue

        input_rel = str(case["input"])
        input_path = _resolve_contained_path(golden_root, input_rel)
        if input_path is None:
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:cases[{idx}].input",
                    message=f"Golden input path escapes golden directory: {input_rel}",
                )
            )
            continue

        input_spec = cast(Mapping[str, Any], model_entry["input"])
        input_arr, in_issues = _load_and_validate_npy(
            npy_path=input_path,
            expected_shape=cast(Sequence[int | None], input_spec["shape"]),
            expected_dtype=str(input_spec["dtype"]),
            issue_path=f"golden/{input_rel}",
        )
        issues.extend(in_issues)

        expected_tensors_spec = cast(
            list[Mapping[str, Any]],
            cast(Mapping[str, Any], model_entry["output"])["tensors"],
        )
        output_rels = [str(o) for o in cast(list[object], case["outputs"])]
        if len(output_rels) != len(expected_tensors_spec):
            issues.append(
                ValidationIssue(
                    category="golden",
                    path=f"golden/suite.json:cases[{idx}].outputs",
                    message=(
                        f"Golden case {case_id!r} output file count ({len(output_rels)}) "
                        f"does not match manifest output count ({len(expected_tensors_spec)})"
                    ),
                )
            )
            continue

        expected_arrays: list[npt.NDArray[Any]] = []
        case_tensor_valid = input_arr is not None and not in_issues
        for out_idx, (out_rel, out_spec) in enumerate(
            zip(output_rels, expected_tensors_spec, strict=True)
        ):
            out_path = _resolve_contained_path(golden_root, out_rel)
            if out_path is None:
                issues.append(
                    ValidationIssue(
                        category="golden",
                        path=f"golden/suite.json:cases[{idx}].outputs[{out_idx}]",
                        message=f"Golden output path escapes golden directory: {out_rel}",
                    )
                )
                case_tensor_valid = False
                continue
            out_arr, out_issues = _load_and_validate_npy(
                npy_path=out_path,
                expected_shape=cast(Sequence[int | None], out_spec["shape"]),
                expected_dtype=str(out_spec["dtype"]),
                issue_path=f"golden/{out_rel}",
            )
            issues.extend(out_issues)
            if out_arr is None or out_issues:
                case_tensor_valid = False
            else:
                expected_arrays.append(out_arr)

        if not case_tensor_valid or input_arr is None:
            continue

        onnx_path = _resolve_contained_path(package_root, str(model_entry["file"]))
        if onnx_path is None or not onnx_path.is_file():
            continue

        tol = tolerances[precision]
        issues.extend(
            _run_golden_case_ort(
                onnx_path=onnx_path,
                input_name=str(input_spec["tensor_name"]),
                input_arr=input_arr,
                expected_outputs=expected_arrays,
                atol=float(tol["atol"]),
                rtol=float(tol["rtol"]),
                case_id=case_id,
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

    issues.extend(scan_forbidden_engine_files(pkg_root))

    manifest_path = _resolve_contained_path(pkg_root, "manifest.json")
    if manifest_path is None:
        issues.append(
            ValidationIssue(
                category="semantic",
                path="manifest.json",
                message="manifest.json escapes package directory via symlink",
            )
        )
        return ValidationReport(
            package_dir=package_dir,
            valid=False,
            issues=tuple(issues),
        )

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
    if check_golden:
        raw_golden_dir = pkg_root / "golden"
        raw_suite_path = raw_golden_dir / "suite.json"
        if raw_golden_dir.is_symlink() or raw_suite_path.is_symlink() or raw_suite_path.exists():
            golden_cases, golden_issues = _validate_golden_suite(pkg_root, seen_pairs)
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

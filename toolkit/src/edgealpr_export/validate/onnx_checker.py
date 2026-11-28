"""ONNX structural check and graph I/O tensor conformance against manifest.json."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, cast

import onnx

from edgealpr_export.types import TensorDim, TensorDType, ValidationIssue

_ONNX_DTYPE_MAP: dict[int, TensorDType] = {
    int(onnx.TensorProto.FLOAT): "float32",
    int(onnx.TensorProto.FLOAT16): "float16",
    int(onnx.TensorProto.UINT8): "uint8",
    int(onnx.TensorProto.INT8): "int8",
    int(onnx.TensorProto.INT32): "int32",
    int(onnx.TensorProto.INT64): "int64",
}


def _extract_onnx_shape(value_info: onnx.ValueInfoProto) -> tuple[TensorDim, ...]:
    dims: list[TensorDim] = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value") and int(dim.dim_value) >= 1:
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    return tuple(dims)


def _extract_onnx_dtype(value_info: onnx.ValueInfoProto) -> TensorDType | None:
    elem_type = int(value_info.type.tensor_type.elem_type)
    return _ONNX_DTYPE_MAP.get(elem_type)


def _shapes_compatible(
    manifest_shape: Sequence[int | None],
    onnx_shape: tuple[TensorDim, ...],
) -> bool:
    if len(manifest_shape) != len(onnx_shape):
        return False
    for expected_dim, actual_dim in zip(manifest_shape, onnx_shape, strict=True):
        if expected_dim is None:
            continue
        if actual_dim != expected_dim:
            return False
    return True


def _check_tensor_signature(
    *,
    value_info: onnx.ValueInfoProto,
    expected_name: str,
    expected_shape: Sequence[int | None],
    expected_dtype: str,
    issue_path: str,
    tensor_label: str,
) -> list[ValidationIssue]:
    issues: list[ValidationIssue] = []
    actual_name = str(value_info.name)
    actual_shape = _extract_onnx_shape(value_info)
    actual_dtype = _extract_onnx_dtype(value_info)

    if actual_name != expected_name:
        issues.append(
            ValidationIssue(
                category="onnx",
                path=f"{issue_path}.tensor_name",
                message=(
                    f"{tensor_label} tensor name mismatch: "
                    f"manifest declares {expected_name!r}, ONNX graph has {actual_name!r}"
                ),
            )
        )
    if actual_dtype != expected_dtype:
        issues.append(
            ValidationIssue(
                category="onnx",
                path=f"{issue_path}.dtype",
                message=(
                    f"{tensor_label} dtype mismatch for {actual_name!r}: "
                    f"manifest declares {expected_dtype!r}, ONNX graph has {actual_dtype!r}"
                ),
            )
        )
    if not _shapes_compatible(expected_shape, actual_shape):
        issues.append(
            ValidationIssue(
                category="onnx",
                path=f"{issue_path}.shape",
                message=(
                    f"{tensor_label} shape mismatch for {actual_name!r}: "
                    f"manifest declares {list(expected_shape)}, ONNX graph has {list(actual_shape)}"
                ),
            )
        )
    return issues


def check_onnx_model_contract(
    onnx_path: Path,
    model_entry: Mapping[str, Any],
    *,
    model_index: int,
) -> list[ValidationIssue]:
    """Validate ONNX structural integrity and graph I/O signatures against manifest modelEntry."""
    issues: list[ValidationIssue] = []
    model_path_label = f"models[{model_index}]"

    try:
        model_proto = onnx.load(str(onnx_path), load_external_data=False)
        onnx.checker.check_model(model_proto, full_check=True)
    except Exception as exc:
        issues.append(
            ValidationIssue(
                category="onnx",
                path=f"{model_path_label}.file",
                message=f"ONNX validation failed for {model_entry.get('file')}: {exc}",
            )
        )
        return issues

    initializer_names = {str(init.name) for init in model_proto.graph.initializer}
    graph_inputs = [vi for vi in model_proto.graph.input if str(vi.name) not in initializer_names]

    input_spec = cast(Mapping[str, Any], model_entry["input"])
    if len(graph_inputs) != 1:
        issues.append(
            ValidationIssue(
                category="onnx",
                path=f"{model_path_label}.input",
                message=f"Expected 1 ONNX graph input, found {len(graph_inputs)}",
            )
        )
    else:
        issues.extend(
            _check_tensor_signature(
                value_info=graph_inputs[0],
                expected_name=str(input_spec["tensor_name"]),
                expected_shape=cast(Sequence[int | None], input_spec["shape"]),
                expected_dtype=str(input_spec["dtype"]),
                issue_path=f"{model_path_label}.input",
                tensor_label="input",
            )
        )

    output_spec = cast(Mapping[str, Any], model_entry["output"])
    expected_outputs = cast(list[Mapping[str, Any]], output_spec["tensors"])
    graph_outputs = list(model_proto.graph.output)
    if len(graph_outputs) != len(expected_outputs):
        issues.append(
            ValidationIssue(
                category="onnx",
                path=f"{model_path_label}.output.tensors",
                message=(
                    f"Output tensor count mismatch: manifest declares {len(expected_outputs)}, "
                    f"ONNX graph has {len(graph_outputs)}"
                ),
            )
        )
        return issues

    for out_idx, (graph_out, expected_out) in enumerate(
        zip(graph_outputs, expected_outputs, strict=True)
    ):
        issues.extend(
            _check_tensor_signature(
                value_info=graph_out,
                expected_name=str(expected_out["tensor_name"]),
                expected_shape=cast(Sequence[int | None], expected_out["shape"]),
                expected_dtype=str(expected_out["dtype"]),
                issue_path=f"{model_path_label}.output.tensors[{out_idx}]",
                tensor_label=f"output[{out_idx}]",
            )
        )

    return issues

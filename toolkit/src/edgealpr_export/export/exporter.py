"""Deterministic FP32 ONNX export and graph verification."""

from __future__ import annotations

import random
from dataclasses import dataclass
from pathlib import Path
from typing import cast

import numpy as np
import onnx
import torch

from edgealpr_export import __version__ as _PACKAGE_VERSION
from edgealpr_export.errors import OnnxExportError
from edgealpr_export.export.checkpoints import LoadedCheckpoint
from edgealpr_export.types import OutputTensorDescriptor, TensorDim, TensorDType

_ONNX_DTYPE_MAP: dict[int, TensorDType] = {
    int(onnx.TensorProto.FLOAT): "float32",
    int(onnx.TensorProto.FLOAT16): "float16",
    int(onnx.TensorProto.UINT8): "uint8",
    int(onnx.TensorProto.INT8): "int8",
    int(onnx.TensorProto.INT32): "int32",
    int(onnx.TensorProto.INT64): "int64",
}


@dataclass(frozen=True, slots=True)
class ExportedOnnxArtifact:
    """Validated FP32 ONNX artifact and extracted graph I/O descriptors."""

    onnx_path: Path
    input_name: str
    input_shape: tuple[TensorDim, ...]
    input_dtype: TensorDType
    output_tensors: tuple[OutputTensorDescriptor, ...]


def _extract_tensor_shape(value_info: object) -> tuple[TensorDim, ...]:
    tensor_type = cast(onnx.ValueInfoProto, value_info).type.tensor_type
    dims: list[TensorDim] = []
    for dim in tensor_type.shape.dim:
        if dim.HasField("dim_value") and int(dim.dim_value) >= 1:
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    return tuple(dims)


def _extract_tensor_dtype(value_info: object) -> TensorDType:
    elem_type = int(cast(onnx.ValueInfoProto, value_info).type.tensor_type.elem_type)
    dtype = _ONNX_DTYPE_MAP.get(elem_type)
    if dtype is None:
        raise OnnxExportError(f"Unsupported ONNX tensor element type code: {elem_type}")
    return dtype


def _enforce_determinism() -> None:
    """Fix RNG seeds, enable deterministic ops, and force single-threaded CPU execution."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)


def _canonicalize_onnx_proto(model_proto: onnx.ModelProto) -> None:
    """Normalize producer and metadata fields for byte-identical ONNX serialization."""
    model_proto.producer_name = "edgealpr-export"
    model_proto.producer_version = _PACKAGE_VERSION
    model_proto.doc_string = ""
    del model_proto.metadata_props[:]


def export_fp32_onnx(loaded: LoadedCheckpoint, output_onnx_path: Path) -> ExportedOnnxArtifact:
    """Export loaded PyTorch model to a deterministic, checked FP32 ONNX file."""
    _enforce_determinism()
    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    concrete_shape = tuple(dim if dim is not None else 1 for dim in loaded.input_spec.shape)
    dummy_input = torch.zeros(concrete_shape, dtype=torch.float32)

    input_name = loaded.input_spec.tensor_name
    output_names = ["output0"] if loaded.role == "detector" else ["logits"]

    dynamic_axes: dict[str, dict[int, str]] = {}
    for axis, dim in enumerate(loaded.input_spec.shape):
        if dim is None:
            axis_name = "batch" if axis == 0 else f"dim_{axis}"
            dynamic_axes.setdefault(input_name, {})[axis] = axis_name
            if axis == 0:
                for out_name in output_names:
                    dynamic_axes.setdefault(out_name, {})[0] = "batch"

    try:
        with torch.no_grad():
            torch.onnx.export(
                loaded.model,
                (dummy_input,),
                str(output_onnx_path),
                export_params=True,
                opset_version=17,
                do_constant_folding=True,
                input_names=[input_name],
                output_names=output_names,
                dynamic_axes=dynamic_axes or None,
                dynamo=False,
            )
    except Exception as exc:
        raise OnnxExportError(f"torch.onnx.export failed: {exc}") from exc

    try:
        model_proto = onnx.load(str(output_onnx_path))
        _canonicalize_onnx_proto(model_proto)
        onnx.checker.check_model(model_proto, full_check=True)
        onnx.save_model(model_proto, str(output_onnx_path))
    except Exception as exc:
        raise OnnxExportError(f"ONNX model validation failed: {exc}") from exc

    if len(model_proto.graph.input) != 1:
        raise OnnxExportError(
            f"Expected exactly 1 ONNX graph input, found {len(model_proto.graph.input)}."
        )
    graph_input = model_proto.graph.input[0]
    extracted_in_name = str(graph_input.name)
    extracted_in_shape = _extract_tensor_shape(graph_input)
    extracted_in_dtype = _extract_tensor_dtype(graph_input)

    if extracted_in_name != loaded.input_spec.tensor_name:
        raise OnnxExportError(
            f"ONNX input name {extracted_in_name!r} does not match "
            f"spec.input.tensor_name {loaded.input_spec.tensor_name!r}."
        )
    if extracted_in_shape != loaded.input_spec.shape:
        raise OnnxExportError(
            f"ONNX input shape {list(extracted_in_shape)} does not match "
            f"spec.input.shape {list(loaded.input_spec.shape)}."
        )
    if extracted_in_dtype != loaded.input_spec.dtype:
        raise OnnxExportError(
            f"ONNX input dtype {extracted_in_dtype!r} does not match "
            f"spec.input.dtype {loaded.input_spec.dtype!r}."
        )

    output_descriptors: list[OutputTensorDescriptor] = []
    for graph_output in model_proto.graph.output:
        out_name = str(graph_output.name)
        out_shape = _extract_tensor_shape(graph_output)
        out_dtype = _extract_tensor_dtype(graph_output)
        if out_dtype != "float32":
            raise OnnxExportError(
                f"Expected FP32 ONNX output {out_name!r}, found dtype {out_dtype!r}."
            )
        output_descriptors.append(
            OutputTensorDescriptor(
                tensor_name=out_name,
                shape=out_shape,
                dtype=out_dtype,
            )
        )

    if not output_descriptors:
        raise OnnxExportError("Exported ONNX graph has zero output tensors.")

    return ExportedOnnxArtifact(
        onnx_path=output_onnx_path,
        input_name=extracted_in_name,
        input_shape=extracted_in_shape,
        input_dtype=extracted_in_dtype,
        output_tensors=tuple(output_descriptors),
    )

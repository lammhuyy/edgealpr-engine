"""Deterministic static QDQ INT8 quantization targeting ARM64 CPU ONNX Runtime."""

from __future__ import annotations

import heapq
import random
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import onnx
import onnxruntime as ort
from onnxruntime.quantization import (
    CalibrationMethod,
    QuantFormat,
    QuantType,
    quantize_static,
)
from onnxruntime.quantization.registry import QDQRegistry
from onnxruntime.quantization.shape_inference import quant_pre_process

from edgealpr_export import __version__ as _PACKAGE_VERSION
from edgealpr_export.errors import QuantizationError
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.quantize.calibration import ImageCalibrationDataReader
from edgealpr_export.types import (
    ImageFileRecord,
    InputTensorSpec,
    OutputTensorDescriptor,
    QuantizationConfig,
    QuantizedOnnxArtifact,
    TensorDim,
    TensorDType,
)

_ONNX_DTYPE_MAP: dict[int, TensorDType] = {
    int(onnx.TensorProto.FLOAT): "float32",
    int(onnx.TensorProto.FLOAT16): "float16",
    int(onnx.TensorProto.UINT8): "uint8",
    int(onnx.TensorProto.INT8): "int8",
    int(onnx.TensorProto.INT32): "int32",
    int(onnx.TensorProto.INT64): "int64",
}

_STANDARD_ONNX_DOMAINS: frozenset[str] = frozenset({"", "ai.onnx"})


def default_arm_qdq_config() -> QuantizationConfig:
    """Return the research-justified ARMv8.2-A QDQ S8S8 per-channel quantization config."""
    op_types = tuple(sorted(str(op) for op in QDQRegistry))
    return QuantizationConfig(
        format="QDQ",
        per_channel=True,
        activation_type="QInt8",
        weight_type="QInt8",
        activation_symmetric=False,
        weight_symmetric=True,
        reduce_range=False,
        calibrate_method="MinMax",
        op_types_to_quantize=op_types,
    )


def _extract_tensor_shape(value_info: onnx.ValueInfoProto) -> tuple[TensorDim, ...]:
    dims: list[TensorDim] = []
    for dim in value_info.type.tensor_type.shape.dim:
        if dim.HasField("dim_value") and int(dim.dim_value) >= 1:
            dims.append(int(dim.dim_value))
        else:
            dims.append(None)
    return tuple(dims)


def _extract_tensor_dtype(value_info: onnx.ValueInfoProto) -> TensorDType:
    elem_type = int(value_info.type.tensor_type.elem_type)
    dtype = _ONNX_DTYPE_MAP.get(elem_type)
    if dtype is None:
        raise QuantizationError(f"Unsupported ONNX tensor element type code: {elem_type}")
    return dtype


def _toposort_nodes_deterministically(nodes: Sequence[onnx.NodeProto]) -> list[onnx.NodeProto]:
    """Topologically sort ONNX nodes using a canonical tie-breaker key."""
    if len(nodes) <= 1:
        return list(nodes)

    output_producer: dict[str, int] = {}
    for idx, node in enumerate(nodes):
        for out_name in node.output:
            if out_name:
                output_producer[str(out_name)] = idx

    dependents: list[list[int]] = [[] for _ in nodes]
    in_degree = [0] * len(nodes)
    for idx, node in enumerate(nodes):
        seen_parents: set[int] = set()
        for in_name in node.input:
            if not in_name:
                continue
            parent = output_producer.get(str(in_name))
            if parent is not None and parent != idx and parent not in seen_parents:
                seen_parents.add(parent)
                dependents[parent].append(idx)
                in_degree[idx] += 1

    heap: list[tuple[str, str, tuple[str, ...], tuple[str, ...], int]] = []
    for idx, node in enumerate(nodes):
        if in_degree[idx] == 0:
            key = (
                str(node.name),
                str(node.op_type),
                tuple(str(o) for o in node.output),
                tuple(str(i) for i in node.input),
                idx,
            )
            heapq.heappush(heap, key)

    sorted_nodes: list[onnx.NodeProto] = []
    while heap:
        _, _, _, _, idx = heapq.heappop(heap)
        sorted_nodes.append(nodes[idx])
        for dep_idx in dependents[idx]:
            in_degree[dep_idx] -= 1
            if in_degree[dep_idx] == 0:
                dep = nodes[dep_idx]
                key = (
                    str(dep.name),
                    str(dep.op_type),
                    tuple(str(o) for o in dep.output),
                    tuple(str(i) for i in dep.input),
                    dep_idx,
                )
                heapq.heappush(heap, key)

    if len(sorted_nodes) != len(nodes):
        raise QuantizationError("Quantized ONNX graph contains a cycle during canonicalization.")
    return sorted_nodes


def _canonicalize_quantized_onnx(model_proto: onnx.ModelProto) -> None:
    """Canonicalize ONNX metadata and container ordering for cross-process determinism."""
    model_proto.producer_name = "edgealpr-export"
    model_proto.producer_version = _PACKAGE_VERSION
    model_proto.doc_string = ""
    del model_proto.metadata_props[:]

    sorted_inits = sorted(list(model_proto.graph.initializer), key=lambda init: str(init.name))
    del model_proto.graph.initializer[:]
    model_proto.graph.initializer.extend(sorted_inits)

    sorted_vis = sorted(list(model_proto.graph.value_info), key=lambda vi: str(vi.name))
    del model_proto.graph.value_info[:]
    model_proto.graph.value_info.extend(sorted_vis)

    sorted_qanns = sorted(
        list(model_proto.graph.quantization_annotation),
        key=lambda qa: str(qa.tensor_name),
    )
    del model_proto.graph.quantization_annotation[:]
    model_proto.graph.quantization_annotation.extend(sorted_qanns)

    sorted_nodes = _toposort_nodes_deterministically(list(model_proto.graph.node))
    del model_proto.graph.node[:]
    model_proto.graph.node.extend(sorted_nodes)


def _validate_standard_qdq_graph(model_proto: onnx.ModelProto) -> None:
    """Verify quantized graph uses standard ONNX ops and contains Q/DQ nodes."""
    op_types: set[str] = set()
    for node in model_proto.graph.node:
        domain = str(node.domain)
        if domain not in _STANDARD_ONNX_DOMAINS:
            raise QuantizationError(
                f"Quantized ONNX graph uses non-standard operator domain {domain!r} "
                f"on node {node.name!r} ({node.op_type}); ARM CPU requires standard ONNX ops."
            )
        op_types.add(str(node.op_type))

    if "QuantizeLinear" not in op_types or "DequantizeLinear" not in op_types:
        raise QuantizationError(
            "Quantized ONNX graph is missing standard QDQ QuantizeLinear/DequantizeLinear nodes."
        )


def _create_cpu_session(onnx_path: Path, *, error_context: str) -> ort.InferenceSession:
    """Create a deterministic single-threaded CPUExecutionProvider ONNX Runtime session."""
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    try:
        return ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise QuantizationError(f"{error_context}: {exc}") from exc


def _validate_fp32_calibration_outputs(
    fp32_model_path: Path,
    reader: ImageCalibrationDataReader,
    sorted_calib: Sequence[ImageFileRecord],
    input_name: str,
) -> npt.NDArray[np.float32]:
    """Run FP32 inference across calibration images and reject any NaN/Inf outputs."""
    session = _create_cpu_session(
        fp32_model_path,
        error_context=f"FP32 ONNX model {fp32_model_path} failed to load on CPU ONNX Runtime",
    )
    reader.rewind()
    first_calib_tensor: npt.NDArray[np.float32] | None = None

    try:
        for rec in sorted_calib:
            batch = reader.get_next()
            if batch is None:
                raise QuantizationError(
                    f"Calibration reader exhausted early before {rec.rel_path!r}."
                )
            if first_calib_tensor is None:
                first_calib_tensor = batch[input_name]
            try:
                outputs = cast(list[object], session.run(None, batch))
            except Exception as exc:
                raise QuantizationError(
                    f"FP32 ONNX model failed CPU inference during calibration on "
                    f"{rec.rel_path!r}: {exc}"
                ) from exc
            if not outputs:
                raise QuantizationError(
                    f"FP32 ONNX model returned zero outputs during calibration on {rec.rel_path!r}."
                )
            for out_idx, out in enumerate(outputs):
                arr = np.asarray(out)
                if not bool(np.isfinite(arr).all()):
                    raise QuantizationError(
                        f"FP32 ONNX model produced non-finite (NaN or Inf) values in "
                        f"output[{out_idx}] during calibration on {rec.rel_path!r}."
                    )
    finally:
        reader.rewind()

    if first_calib_tensor is None:
        raise QuantizationError("Calibration image list must not be empty.")
    return first_calib_tensor


def _validate_finite_initializers(model_proto: onnx.ModelProto) -> None:
    """Verify all floating-point initializers in the quantized ONNX model are finite."""
    for init in model_proto.graph.initializer:
        arr = onnx.numpy_helper.to_array(init)
        if np.issubdtype(arr.dtype, np.floating) and not bool(np.isfinite(arr).all()):
            raise QuantizationError(
                f"Quantized ONNX model contains non-finite (NaN or Inf) initializer {init.name!r}."
            )


def _smoke_test_cpu_inference(
    onnx_path: Path,
    input_spec: InputTensorSpec,
    sample_tensor: npt.NDArray[np.float32] | None = None,
) -> None:
    """Load the quantized model in CPU ONNX Runtime and verify finite inference output."""
    session = _create_cpu_session(
        onnx_path,
        error_context="Quantized ONNX model failed to load on CPU ONNX Runtime",
    )

    if sample_tensor is not None:
        smoke_input = sample_tensor
    else:
        concrete_shape = tuple(dim if dim is not None else 1 for dim in input_spec.shape)
        smoke_input = np.zeros(concrete_shape, dtype=np.float32)

    try:
        outputs = cast(list[object], session.run(None, {input_spec.tensor_name: smoke_input}))
    except Exception as exc:
        raise QuantizationError(
            f"Quantized ONNX model failed CPU ONNX Runtime smoke inference: {exc}"
        ) from exc

    if not outputs:
        raise QuantizationError("Quantized ONNX model returned zero outputs on CPU inference.")
    for idx, out in enumerate(outputs):
        arr = np.asarray(out)
        if not bool(np.isfinite(arr).all()):
            raise QuantizationError(
                f"Quantized ONNX model produced non-finite (NaN/Inf) values in output[{idx}]."
            )


def quantize_fp32_to_int8(
    *,
    fp32_model_path: Path,
    input_spec: InputTensorSpec,
    calib_images: Sequence[ImageFileRecord],
    output_onnx_path: Path,
    config: QuantizationConfig | None = None,
) -> tuple[QuantizedOnnxArtifact, QuantizationConfig]:
    """Quantize an FP32 ONNX model to an ARM-suitable static QDQ INT8 ONNX model."""
    cfg = config if config is not None else default_arm_qdq_config()
    random.seed(0)
    np.random.seed(0)

    try:
        fp32_proto = onnx.load(str(fp32_model_path))
        onnx.checker.check_model(fp32_proto, full_check=True)
    except Exception as exc:
        raise QuantizationError(f"Invalid FP32 ONNX model {fp32_model_path}: {exc}") from exc

    output_onnx_path.parent.mkdir(parents=True, exist_ok=True)
    sorted_calib = tuple(sorted(calib_images, key=lambda rec: (rec.sha256, rec.rel_path)))
    reader = ImageCalibrationDataReader(sorted_calib, input_spec)
    first_calib_tensor = _validate_fp32_calibration_outputs(
        fp32_model_path,
        reader,
        sorted_calib,
        input_spec.tensor_name,
    )

    act_type = QuantType.QInt8 if cfg.activation_type == "QInt8" else QuantType.QUInt8
    wt_type = QuantType.QInt8 if cfg.weight_type == "QInt8" else QuantType.QUInt8
    calib_method = CalibrationMethod[cfg.calibrate_method]

    with tempfile.TemporaryDirectory(prefix="edgealpr-ort-qdq-") as work_dir_str:
        preproc_path = Path(work_dir_str) / "preprocessed.onnx"
        try:
            quant_pre_process(
                input_model=str(fp32_model_path),
                output_model_path=str(preproc_path),
                skip_optimization=False,
                skip_onnx_shape=False,
                skip_symbolic_shape=False,
            )
            quantize_static(
                model_input=str(preproc_path),
                model_output=str(output_onnx_path),
                calibration_data_reader=reader,
                quant_format=QuantFormat.QDQ,
                op_types_to_quantize=sorted(cfg.op_types_to_quantize),
                per_channel=cfg.per_channel,
                reduce_range=cfg.reduce_range,
                activation_type=act_type,
                weight_type=wt_type,
                calibrate_method=calib_method,
                calibration_providers=["CPUExecutionProvider"],
                extra_options={
                    "ActivationSymmetric": cfg.activation_symmetric,
                    "WeightSymmetric": cfg.weight_symmetric,
                    "UseQDQContribOps": False,
                    "QuantizeBias": True,
                },
            )
        except QuantizationError:
            raise
        except Exception as exc:
            raise QuantizationError(f"Static QDQ INT8 quantization failed: {exc}") from exc

    try:
        int8_proto = onnx.load(str(output_onnx_path))
        _canonicalize_quantized_onnx(int8_proto)
        _validate_finite_initializers(int8_proto)
        _validate_standard_qdq_graph(int8_proto)
        onnx.checker.check_model(int8_proto, full_check=True)
        onnx.save_model(int8_proto, str(output_onnx_path))
    except QuantizationError:
        raise
    except Exception as exc:
        raise QuantizationError(f"Quantized ONNX validation failed: {exc}") from exc

    _smoke_test_cpu_inference(output_onnx_path, input_spec, sample_tensor=first_calib_tensor)

    if len(int8_proto.graph.input) != 1:
        raise QuantizationError(
            f"Expected 1 ONNX input in quantized model, found {len(int8_proto.graph.input)}."
        )
    graph_in = int8_proto.graph.input[0]
    in_name = str(graph_in.name)
    in_shape = _extract_tensor_shape(graph_in)
    in_dtype = _extract_tensor_dtype(graph_in)

    out_descriptors = tuple(
        OutputTensorDescriptor(
            tensor_name=str(graph_out.name),
            shape=_extract_tensor_shape(graph_out),
            dtype=_extract_tensor_dtype(graph_out),
        )
        for graph_out in int8_proto.graph.output
    )
    if not out_descriptors:
        raise QuantizationError("Quantized ONNX model has zero output tensors.")

    artifact = QuantizedOnnxArtifact(
        onnx_path=output_onnx_path,
        sha256=compute_sha256(output_onnx_path),
        size_bytes=output_onnx_path.stat().st_size,
        input_name=in_name,
        input_shape=in_shape,
        input_dtype=in_dtype,
        output_tensors=out_descriptors,
    )
    return artifact, cfg

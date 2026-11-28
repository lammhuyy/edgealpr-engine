"""Programmatic tiny FP32 and QDQ INT8 ONNX toy models for golden conformance testing."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from edgealpr_export import __version__ as _PACKAGE_VERSION
from edgealpr_export.types import (
    DetectorOutputSemantics,
    DetectorOutputSpec,
    DetectorPostprocessSpec,
    InputTensorSpec,
    LetterboxResizePolicy,
    MeanStdNormalization,
    OcrOutputSemantics,
    OcrOutputSpec,
    OcrPostprocessSpec,
    OutputTensorDescriptor,
    ScaleNormalization,
    StretchResizePolicy,
)

GOLDEN_OCR_CHARSET: tuple[str, ...] = (
    "<blank>",
    "0",
    "1",
    "2",
    "3",
    "4",
    "5",
    "6",
    "7",
    "8",
    "9",
    "A",
)


def toy_detector_specs() -> tuple[InputTensorSpec, DetectorOutputSpec, DetectorPostprocessSpec]:
    """Return Contract A 0.1.0 input/output/postprocess specs for the toy detector."""
    input_spec = InputTensorSpec(
        tensor_name="images",
        shape=(1, 3, 16, 16),
        dtype="float32",
        layout="NCHW",
        color_order="RGB",
        normalization=ScaleNormalization(scale=1.0 / 255.0),
        resize_policy=LetterboxResizePolicy(pad_value=114),
    )
    output_spec = DetectorOutputSpec(
        tensors=(
            OutputTensorDescriptor(
                tensor_name="output0",
                shape=(1, 5, 16),
                dtype="float32",
            ),
        ),
        semantics=DetectorOutputSemantics(
            box_format="xywh",
            coords_normalized=True,
            nms_applied=False,
            score_semantics="class_prob",
        ),
    )
    postprocess_spec = DetectorPostprocessSpec(conf_threshold=0.35, nms_iou_threshold=0.45)
    return input_spec, output_spec, postprocess_spec


def toy_ocr_specs() -> tuple[InputTensorSpec, OcrOutputSpec, OcrPostprocessSpec]:
    """Return Contract A 0.1.0 input/output/postprocess specs for the toy OCR model."""
    input_spec = InputTensorSpec(
        tensor_name="plate_crop",
        shape=(None, 3, 8, 16),
        dtype="float32",
        layout="NCHW",
        color_order="RGB",
        normalization=MeanStdNormalization(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        resize_policy=StretchResizePolicy(),
    )
    output_spec = OcrOutputSpec(
        tensors=(
            OutputTensorDescriptor(
                tensor_name="logits",
                shape=(None, 4, len(GOLDEN_OCR_CHARSET)),
                dtype="float32",
            ),
        ),
        semantics=OcrOutputSemantics(score_semantics="logit"),
    )
    postprocess_spec = OcrPostprocessSpec(
        charset_file="charset.txt",
        blank_token_index=0,
        decoding="ctc_greedy",
    )
    return input_spec, output_spec, postprocess_spec


def _canonicalize_and_save(proto: onnx.ModelProto, output_path: Path) -> Path:
    proto.ir_version = 9
    proto.producer_name = "edgealpr-export"
    proto.producer_version = _PACKAGE_VERSION
    proto.doc_string = ""
    del proto.metadata_props[:]

    sorted_inits = sorted(list(proto.graph.initializer), key=lambda init: str(init.name))
    del proto.graph.initializer[:]
    proto.graph.initializer.extend(sorted_inits)

    inferred = onnx.shape_inference.infer_shapes(proto)
    sorted_vis = sorted(list(inferred.graph.value_info), key=lambda vi: str(vi.name))
    del inferred.graph.value_info[:]
    inferred.graph.value_info.extend(sorted_vis)
    onnx.checker.check_model(inferred, full_check=True)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    onnx.save_model(inferred, str(output_path))
    return output_path


def _add_qdq_pair(
    *,
    prefix: str,
    float_input_name: str,
    scale_val: float,
) -> tuple[list[onnx.NodeProto], list[onnx.TensorProto], str]:
    scale_name = f"{prefix}_scale"
    zp_name = f"{prefix}_zp"
    q_out = f"{prefix}_q"
    dq_out = f"{prefix}_dq"

    scale_init = numpy_helper.from_array(np.array(scale_val, dtype=np.float32), name=scale_name)
    zp_init = numpy_helper.from_array(np.array(0, dtype=np.int8), name=zp_name)

    q_node = helper.make_node(
        "QuantizeLinear",
        inputs=[float_input_name, scale_name, zp_name],
        outputs=[q_out],
        name=f"{prefix}_quant",
    )
    dq_node = helper.make_node(
        "DequantizeLinear",
        inputs=[q_out, scale_name, zp_name],
        outputs=[dq_out],
        name=f"{prefix}_dequant",
    )
    return [q_node, dq_node], [scale_init, zp_init], dq_out


def _add_weight_dq(
    *,
    prefix: str,
    weights_fp32: np.ndarray,  # type: ignore[type-arg]
) -> tuple[onnx.NodeProto, list[onnx.TensorProto], str]:
    max_abs = float(np.max(np.abs(weights_fp32)))
    scale_val = max(max_abs / 127.0, 1e-6)
    q_weights = np.clip(np.round(weights_fp32 / scale_val), -127, 127).astype(np.int8)

    w_q_name = f"{prefix}_w_int8"
    w_scale_name = f"{prefix}_w_scale"
    w_zp_name = f"{prefix}_w_zp"
    w_dq_name = f"{prefix}_w_dq"

    inits = [
        numpy_helper.from_array(q_weights, name=w_q_name),
        numpy_helper.from_array(np.array(scale_val, dtype=np.float32), name=w_scale_name),
        numpy_helper.from_array(np.array(0, dtype=np.int8), name=w_zp_name),
    ]
    dq_node = helper.make_node(
        "DequantizeLinear",
        inputs=[w_q_name, w_scale_name, w_zp_name],
        outputs=[w_dq_name],
        name=f"{prefix}_w_dequant",
    )
    return dq_node, inits, w_dq_name


def build_toy_detector(output_path: Path, *, int8_qdq: bool = False) -> Path:
    """Build a minimal deterministic FP32 or QDQ INT8 toy detector ONNX model."""
    rng = np.random.default_rng(101)
    conv_w = rng.normal(0.0, 0.2, size=(5, 3, 3, 3)).astype(np.float32)
    conv_b = rng.normal(0.0, 0.05, size=(5,)).astype(np.float32)
    reshape_shape = np.array([1, 5, 16], dtype=np.int64)

    graph_input = helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])
    graph_output = helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 5, 16])

    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = [
        numpy_helper.from_array(conv_b, name="det_conv_b"),
        numpy_helper.from_array(reshape_shape, name="det_reshape_shape"),
    ]

    if int8_qdq:
        qdq_nodes, act_inits, conv_in = _add_qdq_pair(
            prefix="det_in",
            float_input_name="images",
            scale_val=1.0 / 127.0,
        )
        w_dq_node, w_inits, conv_w_name = _add_weight_dq(prefix="det_conv", weights_fp32=conv_w)
        nodes.extend(qdq_nodes)
        nodes.append(w_dq_node)
        initializers.extend(act_inits)
        initializers.extend(w_inits)
    else:
        conv_in = "images"
        conv_w_name = "det_conv_w"
        initializers.append(numpy_helper.from_array(conv_w, name=conv_w_name))

    nodes.extend(
        [
            helper.make_node(
                "Conv",
                inputs=[conv_in, conv_w_name, "det_conv_b"],
                outputs=["det_conv_out"],
                kernel_shape=[3, 3],
                strides=[4, 4],
                pads=[1, 1, 1, 1],
                name="det_conv",
            ),
            helper.make_node(
                "Reshape",
                inputs=["det_conv_out", "det_reshape_shape"],
                outputs=["det_reshaped"],
                name="det_reshape",
            ),
            helper.make_node(
                "Sigmoid",
                inputs=["det_reshaped"],
                outputs=["output0"],
                name="det_sigmoid",
            ),
        ]
    )

    graph = helper.make_graph(
        nodes,
        name="toy_detector_int8" if int8_qdq else "toy_detector_fp32",
        inputs=[graph_input],
        outputs=[graph_output],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return _canonicalize_and_save(model, output_path)


def build_toy_ocr(output_path: Path, *, int8_qdq: bool = False) -> Path:
    """Build a minimal deterministic FP32 or QDQ INT8 toy OCR ONNX model."""
    num_classes = len(GOLDEN_OCR_CHARSET)
    rng = np.random.default_rng(202)
    conv_w = rng.normal(0.0, 0.2, size=(num_classes, 3, 8, 4)).astype(np.float32)
    conv_b = rng.normal(0.0, 0.05, size=(num_classes,)).astype(np.float32)
    squeeze_axes = np.array([2], dtype=np.int64)

    graph_input = helper.make_tensor_value_info(
        "plate_crop", TensorProto.FLOAT, ["batch", 3, 8, 16]
    )
    graph_output = helper.make_tensor_value_info(
        "logits", TensorProto.FLOAT, ["batch", 4, num_classes]
    )

    nodes: list[onnx.NodeProto] = []
    initializers: list[onnx.TensorProto] = [
        numpy_helper.from_array(conv_b, name="ocr_conv_b"),
        numpy_helper.from_array(squeeze_axes, name="ocr_squeeze_axes"),
    ]

    if int8_qdq:
        qdq_nodes, act_inits, conv_in = _add_qdq_pair(
            prefix="ocr_in",
            float_input_name="plate_crop",
            scale_val=1.0 / 63.0,
        )
        w_dq_node, w_inits, conv_w_name = _add_weight_dq(prefix="ocr_conv", weights_fp32=conv_w)
        nodes.extend(qdq_nodes)
        nodes.append(w_dq_node)
        initializers.extend(act_inits)
        initializers.extend(w_inits)
    else:
        conv_in = "plate_crop"
        conv_w_name = "ocr_conv_w"
        initializers.append(numpy_helper.from_array(conv_w, name=conv_w_name))

    nodes.extend(
        [
            helper.make_node(
                "Conv",
                inputs=[conv_in, conv_w_name, "ocr_conv_b"],
                outputs=["ocr_conv_out"],
                kernel_shape=[8, 4],
                strides=[1, 4],
                pads=[0, 0, 0, 0],
                name="ocr_conv",
            ),
            helper.make_node(
                "Squeeze",
                inputs=["ocr_conv_out", "ocr_squeeze_axes"],
                outputs=["ocr_squeezed"],
                name="ocr_squeeze",
            ),
            helper.make_node(
                "Transpose",
                inputs=["ocr_squeezed"],
                outputs=["logits"],
                perm=[0, 2, 1],
                name="ocr_transpose",
            ),
        ]
    )

    graph = helper.make_graph(
        nodes,
        name="toy_ocr_int8" if int8_qdq else "toy_ocr_fp32",
        inputs=[graph_input],
        outputs=[graph_output],
        initializer=initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    return _canonicalize_and_save(model, output_path)

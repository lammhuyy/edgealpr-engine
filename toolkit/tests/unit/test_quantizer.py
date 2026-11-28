"""Unit tests for ImageCalibrationDataReader and static QDQ INT8 quantization."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper
from PIL import Image

from edgealpr_export.errors import QuantizationError
from edgealpr_export.manifest_fragment.builder import load_fp32_fragment
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.quantize.calibration import ImageCalibrationDataReader
from edgealpr_export.quantize.quantizer import (
    _validate_finite_initializers,
    default_arm_qdq_config,
    quantize_fp32_to_int8,
)
from edgealpr_export.types import (
    ImageFileRecord,
    InputTensorSpec,
    LetterboxResizePolicy,
    ScaleNormalization,
)


def _to_records(directory: Path) -> list[ImageFileRecord]:
    records: list[ImageFileRecord] = []
    for path in sorted(directory.glob("*.png")):
        records.append(
            ImageFileRecord(
                rel_path=path.name,
                abs_path=path,
                sha256=compute_sha256(path),
                size_bytes=path.stat().st_size,
            )
        )
    return records


def test_calibration_reader_canonical_order_and_rewind(
    exported_detector_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """ImageCalibrationDataReader iterates canonically by (sha256, rel_path) and rewinds."""
    fp32_frag = load_fp32_fragment(
        exported_detector_dir / "detector.onnx",
        exported_detector_dir / "manifest.fragment.json",
    )
    calib_dir, _ = detector_calib_and_eval_dirs
    records = _to_records(calib_dir)
    reversed_records = list(reversed(records))

    reader_a = ImageCalibrationDataReader(records, fp32_frag.model.input)
    reader_b = ImageCalibrationDataReader(reversed_records, fp32_frag.model.input)

    assert len(reader_a) == 4
    batches_a = list(reader_a)
    batches_b = list(reader_b)
    assert len(batches_a) == 4
    for batch_a, batch_b in zip(batches_a, batches_b, strict=True):
        arr_a = batch_a[fp32_frag.model.input.tensor_name]
        arr_b = batch_b[fp32_frag.model.input.tensor_name]
        assert arr_a.shape == (1, 3, 128, 128)
        assert arr_a.dtype == np.float32
        assert np.array_equal(arr_a, arr_b)

    reader_a.rewind()
    first = reader_a.get_next()
    assert first is not None
    assert np.array_equal(first[fp32_frag.model.input.tensor_name], batches_a[0]["images"])


def test_calibration_reader_rejects_corrupt_image(
    tmp_path: Path,
    exported_detector_dir: Path,
) -> None:
    """Corrupt calibration images raise QuantizationError with diagnostic message."""
    fp32_frag = load_fp32_fragment(
        exported_detector_dir / "detector.onnx",
        exported_detector_dir / "manifest.fragment.json",
    )
    bad_img = tmp_path / "broken.png"
    bad_img.write_bytes(b"corrupt-png-bytes")
    rec = ImageFileRecord(
        rel_path="broken.png",
        abs_path=bad_img,
        sha256=compute_sha256(bad_img),
        size_bytes=bad_img.stat().st_size,
    )
    reader = ImageCalibrationDataReader([rec], fp32_frag.model.input)
    with pytest.raises(QuantizationError, match="broken.png"):
        reader.get_next()


@pytest.mark.parametrize(
    ("role", "model_name"),
    [("detector", "detector.onnx"), ("ocr", "ocr.onnx")],
)
def test_quantize_fp32_to_int8_arm_qdq_per_channel(
    role: str,
    model_name: str,
    tmp_path: Path,
    exported_detector_dir: Path,
    exported_ocr_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Quantizes detector and OCR models to standard QDQ S8S8 per-channel INT8 ONNX."""
    src_dir = exported_detector_dir if role == "detector" else exported_ocr_dir
    calib_dir = (
        detector_calib_and_eval_dirs[0] if role == "detector" else ocr_calib_and_eval_dirs[0]
    )
    fp32_frag = load_fp32_fragment(src_dir / model_name, src_dir / "manifest.fragment.json")
    calib_records = _to_records(calib_dir)

    out_onnx = tmp_path / f"{role}.int8.onnx"
    cfg = default_arm_qdq_config()
    artifact, used_cfg = quantize_fp32_to_int8(
        fp32_model_path=fp32_frag.model_path,
        input_spec=fp32_frag.model.input,
        calib_images=calib_records,
        output_onnx_path=out_onnx,
        config=cfg,
    )

    assert used_cfg == cfg
    assert used_cfg.format == "QDQ"
    assert used_cfg.per_channel is True
    assert used_cfg.activation_type == "QInt8"
    assert used_cfg.weight_type == "QInt8"
    assert artifact.onnx_path == out_onnx
    assert artifact.size_bytes == out_onnx.stat().st_size

    proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(proto, full_check=True)
    op_types = {node.op_type for node in proto.graph.node}
    domains = {node.domain for node in proto.graph.node}
    assert "QuantizeLinear" in op_types
    assert "DequantizeLinear" in op_types
    assert domains <= {"", "ai.onnx"}

    # Confirm per-channel quantization created multi-element 1D scale initializers for Conv weights.
    per_channel_scales = [
        init
        for init in proto.graph.initializer
        if (
            len(init.dims) == 1
            and int(init.dims[0]) > 1
            and init.data_type == onnx.TensorProto.FLOAT
        )
    ]
    assert len(per_channel_scales) > 0


def test_quantize_fp32_to_int8_is_deterministic_across_calibration_order(
    tmp_path: Path,
    exported_detector_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """Shuffling calibration input order yields identical quantized .int8.onnx SHA-256."""
    fp32_frag = load_fp32_fragment(
        exported_detector_dir / "detector.onnx",
        exported_detector_dir / "manifest.fragment.json",
    )
    records = _to_records(detector_calib_and_eval_dirs[0])
    art_a, _ = quantize_fp32_to_int8(
        fp32_model_path=fp32_frag.model_path,
        input_spec=fp32_frag.model.input,
        calib_images=records,
        output_onnx_path=tmp_path / "run_a.int8.onnx",
    )
    art_b, _ = quantize_fp32_to_int8(
        fp32_model_path=fp32_frag.model_path,
        input_spec=fp32_frag.model.input,
        calib_images=list(reversed(records)),
        output_onnx_path=tmp_path / "run_b.int8.onnx",
    )
    assert art_a.sha256 == art_b.sha256


def test_quantize_rejects_fp32_non_finite_during_calibration(tmp_path: Path) -> None:
    """Models producing Inf or NaN on calibration inputs fail immediately with QuantizationError."""
    img_path = tmp_path / "calib_nonzero.png"
    Image.fromarray(np.full((16, 16, 3), 200, dtype=np.uint8), mode="RGB").save(img_path)
    rec = ImageFileRecord(
        rel_path="calib_nonzero.png",
        abs_path=img_path,
        sha256=compute_sha256(img_path),
        size_bytes=img_path.stat().st_size,
    )
    spec = InputTensorSpec(
        tensor_name="images",
        shape=(1, 3, 16, 16),
        dtype="float32",
        layout="NCHW",
        color_order="RGB",
        normalization=ScaleNormalization(1.0 / 255.0),
        resize_policy=LetterboxResizePolicy(114),
    )

    # Case 1: Overflows to Inf on non-zero calibration image (while 0 on all-zero dummy input).
    w_inf = helper.make_tensor("w", TensorProto.FLOAT, [1, 3, 1, 1], [1.0, 1.0, 1.0])
    big = helper.make_tensor("big", TensorProto.FLOAT, [1], [1e30])
    g_inf = helper.make_graph(
        [
            helper.make_node("Conv", ["images", "w"], ["c1"]),
            helper.make_node("Mul", ["c1", "big"], ["m1"]),
            helper.make_node("Mul", ["m1", "big"], ["out"]),
        ],
        "inf_on_nonzero",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 16, 16])],
        initializer=[w_inf, big],
    )
    inf_onnx = tmp_path / "inf.onnx"
    onnx.save(
        helper.make_model(g_inf, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
        str(inf_onnx),
    )
    with pytest.raises(QuantizationError, match="non-finite"):
        quantize_fp32_to_int8(
            fp32_model_path=inf_onnx,
            input_spec=spec,
            calib_images=[rec],
            output_onnx_path=tmp_path / "inf.int8.onnx",
        )

    # Case 2: Emits NaN during calibration.
    w_nan = helper.make_tensor("w", TensorProto.FLOAT, [1, 3, 1, 1], [1.0, 1.0, 1.0])
    nan_bias = helper.make_tensor("nan_bias", TensorProto.FLOAT, [1], [float("nan")])
    g_nan = helper.make_graph(
        [
            helper.make_node("Conv", ["images", "w"], ["c1"]),
            helper.make_node("Add", ["c1", "nan_bias"], ["out"]),
        ],
        "nan_graph",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 16, 16])],
        [helper.make_tensor_value_info("out", TensorProto.FLOAT, [1, 1, 16, 16])],
        initializer=[w_nan, nan_bias],
    )
    nan_onnx = tmp_path / "nan.onnx"
    onnx.save(
        helper.make_model(g_nan, opset_imports=[helper.make_opsetid("", 17)], ir_version=9),
        str(nan_onnx),
    )
    with pytest.raises(QuantizationError, match="non-finite"):
        quantize_fp32_to_int8(
            fp32_model_path=nan_onnx,
            input_spec=spec,
            calib_images=[rec],
            output_onnx_path=tmp_path / "nan.int8.onnx",
        )


def test_validate_finite_initializers_rejects_nan_and_inf() -> None:
    """_validate_finite_initializers rejects float initializers containing NaN or Inf."""
    for bad_name, bad_val in (("nan_scale", float("nan")), ("inf_scale", float("inf"))):
        bad_init = helper.make_tensor(bad_name, TensorProto.FLOAT, [1], [bad_val])
        graph = helper.make_graph(
            [helper.make_node("Identity", ["x"], ["y"])],
            "bad_init_graph",
            [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1])],
            [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1])],
            initializer=[bad_init],
        )
        proto = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=9)
        with pytest.raises(QuantizationError, match="non-finite"):
            _validate_finite_initializers(proto)

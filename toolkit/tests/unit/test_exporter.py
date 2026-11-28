"""Unit tests for pure-PyTorch models, checkpoint loading, and FP32 ONNX export."""

from __future__ import annotations

from pathlib import Path

import onnx
import torch

from edgealpr_export.export.checkpoints import load_checkpoint
from edgealpr_export.export.exporter import export_fp32_onnx
from edgealpr_export.export.models import LprNet, YoloxTiny


def test_yolox_tiny_forward_shapes_and_finite() -> None:
    """YOLOX-Tiny produces dense decoded predictions at 128x128 and 416x416."""
    torch.manual_seed(42)
    model = YoloxTiny(num_classes=1, act="relu")
    model.eval()

    with torch.no_grad():
        out_128 = model(torch.zeros((1, 3, 128, 128), dtype=torch.float32))
        out_416 = model(torch.zeros((1, 3, 416, 416), dtype=torch.float32))

    assert out_128.shape == (1, 336, 6)
    assert out_416.shape == (1, 3549, 6)
    assert torch.isfinite(out_128).all()
    assert torch.isfinite(out_416).all()


def test_lprnet_forward_shapes_and_dynamic_batch() -> None:
    """LPRNet produces [N, 18, num_classes] finite logits across batch sizes."""
    torch.manual_seed(42)
    model = LprNet(num_classes=37, dropout_rate=0.0)
    model.eval()

    with torch.no_grad():
        out_b1 = model(torch.zeros((1, 3, 24, 94), dtype=torch.float32))
        out_b2 = model(torch.zeros((2, 3, 24, 94), dtype=torch.float32))

    assert out_b1.shape == (1, 18, 37)
    assert out_b2.shape == (2, 18, 37)
    assert torch.isfinite(out_b1).all()
    assert torch.isfinite(out_b2).all()


def test_export_detector_onnx_nms_outside_graph(
    tmp_path: Path,
    detector_checkpoint_path: Path,
) -> None:
    """Detector export produces a valid FP32 ONNX graph with NMS kept outside."""
    loaded = load_checkpoint(detector_checkpoint_path, expected_role="detector")
    out_onnx = tmp_path / "detector.onnx"
    artifact = export_fp32_onnx(loaded, out_onnx)

    assert out_onnx.is_file()
    assert artifact.input_name == "images"
    assert artifact.input_shape == (1, 3, 128, 128)
    assert artifact.input_dtype == "float32"
    assert len(artifact.output_tensors) == 1
    assert artifact.output_tensors[0].tensor_name == "output0"
    assert artifact.output_tensors[0].shape == (1, 336, 6)
    assert artifact.output_tensors[0].dtype == "float32"

    proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(proto, full_check=True)
    op_types = {node.op_type for node in proto.graph.node}
    assert "NonMaxSuppression" not in op_types


def test_export_ocr_onnx_dynamic_batch_and_no_rnn_or_stn(
    tmp_path: Path,
    ocr_checkpoint_path: Path,
) -> None:
    """OCR export produces a valid FP32 ONNX graph with dynamic batch as None."""
    loaded = load_checkpoint(ocr_checkpoint_path, expected_role="ocr")
    out_onnx = tmp_path / "ocr.onnx"
    artifact = export_fp32_onnx(loaded, out_onnx)

    assert out_onnx.is_file()
    assert artifact.input_name == "plate_crop"
    assert artifact.input_shape == (None, 3, 24, 94)
    assert artifact.input_dtype == "float32"
    assert len(artifact.output_tensors) == 1
    assert artifact.output_tensors[0].tensor_name == "logits"
    assert artifact.output_tensors[0].shape == (None, 18, 37)
    assert artifact.output_tensors[0].dtype == "float32"

    proto = onnx.load(str(out_onnx))
    onnx.checker.check_model(proto, full_check=True)
    op_types = {node.op_type for node in proto.graph.node}
    assert {"LSTM", "GRU", "GridSample"}.isdisjoint(op_types)


def test_export_raw_state_dict_with_sidecar_config(
    tmp_path: Path,
    detector_raw_state_dict_and_config: tuple[Path, Path],
    ocr_raw_state_dict_and_config: tuple[Path, Path],
) -> None:
    """Both detector and OCR raw state_dict files export cleanly when paired with --config."""
    det_weights, det_cfg = detector_raw_state_dict_and_config
    det_loaded = load_checkpoint(det_weights, expected_role="detector", config_path=det_cfg)
    det_artifact = export_fp32_onnx(det_loaded, tmp_path / "det_raw.onnx")
    assert det_artifact.output_tensors[0].shape == (1, 336, 6)

    ocr_weights, ocr_cfg = ocr_raw_state_dict_and_config
    ocr_loaded = load_checkpoint(ocr_weights, expected_role="ocr", config_path=ocr_cfg)
    ocr_artifact = export_fp32_onnx(ocr_loaded, tmp_path / "ocr_raw.onnx")
    assert ocr_artifact.output_tensors[0].shape == (None, 18, 37)

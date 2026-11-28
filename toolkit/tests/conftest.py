"""Shared test fixtures for edgealpr_export."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
import torch
from PIL import Image

from edgealpr_export.export.models import LprNet, YoloxTiny

DEFAULT_OCR_CHARSET: list[str] = [
    "-",
    *[str(d) for d in range(10)],
    *[chr(code) for code in range(ord("A"), ord("Z") + 1)],
]


@pytest.fixture
def empty_weights_file(tmp_path: Path) -> Path:
    """Create a zero-byte weights file for negative validation tests."""
    path = tmp_path / "empty.pt"
    path.write_bytes(b"")
    return path


@pytest.fixture
def corrupt_weights_file(tmp_path: Path) -> Path:
    """Create a non-PyTorch corrupted file for negative validation tests."""
    path = tmp_path / "corrupt.pt"
    path.write_bytes(b"not-a-valid-pytorch-checkpoint")
    return path


@pytest.fixture
def truncated_weights_file(tmp_path: Path) -> Path:
    """Create a truncated zip-header weights file for negative validation tests."""
    path = tmp_path / "truncated.pt"
    path.write_bytes(b"PK\x03\x04\x00")
    return path


@pytest.fixture
def invalid_json_config_file(tmp_path: Path) -> Path:
    """Create a malformed JSON sidecar config file."""
    path = tmp_path / "bad_config.json"
    path.write_text("{invalid json", encoding="utf-8")
    return path


@pytest.fixture
def sample_images_dir(tmp_path: Path) -> Path:
    """Create a directory containing three deterministic synthetic RGB PNG images."""
    samples_dir = tmp_path / "samples"
    samples_dir.mkdir(parents=True, exist_ok=True)

    # 1. High-contrast plate-like rectangle on dark background
    rect = np.full((64, 128, 3), 24, dtype=np.uint8)
    rect[18:46, 20:108, :] = 235
    rect[26:38, 32:96, :] = 40
    Image.fromarray(rect, mode="RGB").save(samples_dir / "sample_0_rect.png")

    # 2. Deterministic vertical/horizontal striped pattern
    stripes = np.zeros((64, 128, 3), dtype=np.uint8)
    stripes[:, ::8, 0] = 220
    stripes[::6, :, 1] = 180
    stripes[:, 4::8, 2] = 200
    Image.fromarray(stripes, mode="RGB").save(samples_dir / "sample_1_stripes.png")

    # 3. Uniform gray scene (zero-detection / neutral scene)
    uniform = np.full((64, 128, 3), 114, dtype=np.uint8)
    Image.fromarray(uniform, mode="RGB").save(samples_dir / "sample_2_uniform.png")

    return samples_dir


@pytest.fixture
def invalid_sample_images_dir(tmp_path: Path) -> Path:
    """Create a directory containing an unreadable/corrupted PNG file."""
    bad_dir = tmp_path / "bad_samples"
    bad_dir.mkdir(parents=True, exist_ok=True)
    (bad_dir / "broken.png").write_bytes(b"not-a-valid-png")
    return bad_dir


@pytest.fixture
def existing_regular_file(tmp_path: Path) -> Path:
    """Create an existing regular file for testing invalid --out targets."""
    path = tmp_path / "not_a_directory"
    path.write_text("existing-file", encoding="utf-8")
    return path


def detector_metadata_dict(
    *,
    input_hw: tuple[int, int] = (128, 128),
    num_classes: int = 1,
    act: Literal["relu", "silu"] = "relu",
) -> dict[str, object]:
    """Build deterministic metadata for a YOLOX-Tiny detector checkpoint."""
    return {
        "format_version": "1",
        "role": "detector",
        "arch": "yolox_tiny",
        "arch_config": {"num_classes": num_classes, "act": act},
        "spec": {
            "input": {
                "tensor_name": "images",
                "shape": [1, 3, input_hw[0], input_hw[1]],
                "dtype": "float32",
                "layout": "NCHW",
                "color_order": "RGB",
                "normalization": {"scale": 1.0 / 255.0},
                "resize_policy": {"mode": "letterbox", "pad_value": 114},
            },
            "output_semantics": {
                "box_format": "xywh",
                "coords_normalized": False,
                "nms_applied": False,
                "score_semantics": "objectness_times_class",
            },
            "postprocess": {
                "conf_threshold": 0.35,
                "nms_iou_threshold": 0.45,
            },
        },
    }


def ocr_metadata_dict(
    *,
    charset: list[str] | None = None,
    blank_token_index: int = 0,
) -> dict[str, object]:
    """Build deterministic metadata for an LPRNet OCR checkpoint."""
    effective_charset = list(charset) if charset is not None else list(DEFAULT_OCR_CHARSET)
    return {
        "format_version": "1",
        "role": "ocr",
        "arch": "lprnet",
        "arch_config": {"num_classes": len(effective_charset), "dropout_rate": 0.0},
        "spec": {
            "input": {
                "tensor_name": "plate_crop",
                "shape": [None, 3, 24, 94],
                "dtype": "float32",
                "layout": "NCHW",
                "color_order": "RGB",
                "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
                "resize_policy": {"mode": "stretch"},
            },
            "output_semantics": {
                "score_semantics": "logit",
            },
            "postprocess": {
                "charset": effective_charset,
                "charset_file": "charset.txt",
                "blank_token_index": blank_token_index,
                "decoding": "ctc_greedy",
            },
        },
    }


def make_detector_checkpoint(
    path: Path,
    *,
    input_hw: tuple[int, int] = (128, 128),
    num_classes: int = 1,
    act: Literal["relu", "silu"] = "relu",
) -> Path:
    """Create a deterministic synthetic YOLOX-Tiny detector checkpoint."""
    torch.manual_seed(42)
    model = YoloxTiny(num_classes=num_classes, act=act)
    model.eval()
    payload = detector_metadata_dict(input_hw=input_hw, num_classes=num_classes, act=act)
    payload["state_dict"] = model.state_dict()
    torch.save(payload, path)
    return path


def make_ocr_checkpoint(
    path: Path,
    *,
    charset: list[str] | None = None,
    blank_token_index: int = 0,
) -> Path:
    """Create a deterministic synthetic LPRNet OCR checkpoint."""
    effective_charset = list(charset) if charset is not None else list(DEFAULT_OCR_CHARSET)
    torch.manual_seed(42)
    model = LprNet(num_classes=len(effective_charset), dropout_rate=0.0)
    model.eval()
    payload = ocr_metadata_dict(charset=effective_charset, blank_token_index=blank_token_index)
    payload["state_dict"] = model.state_dict()
    torch.save(payload, path)
    return path


@pytest.fixture
def detector_checkpoint_path(tmp_path: Path) -> Path:
    """Return path to a deterministic synthetic YOLOX-Tiny checkpoint."""
    return make_detector_checkpoint(tmp_path / "yolox_tiny_detector.pt")


@pytest.fixture
def ocr_checkpoint_path(tmp_path: Path) -> Path:
    """Return path to a deterministic synthetic LPRNet checkpoint."""
    return make_ocr_checkpoint(tmp_path / "lprnet_ocr.pt")


@pytest.fixture
def detector_raw_state_dict_and_config(tmp_path: Path) -> tuple[Path, Path]:
    """Return (weights_path, config_path) for a raw detector state_dict + sidecar JSON."""
    torch.manual_seed(42)
    model = YoloxTiny(num_classes=1, act="relu")
    model.eval()
    weights_path = tmp_path / "detector_raw.pt"
    torch.save(model.state_dict(), weights_path)

    config_path = tmp_path / "detector_config.json"
    meta = detector_metadata_dict(input_hw=(128, 128), num_classes=1, act="relu")
    meta.pop("format_version", None)
    config_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return weights_path, config_path


@pytest.fixture
def ocr_raw_state_dict_and_config(tmp_path: Path) -> tuple[Path, Path]:
    """Return (weights_path, config_path) for a raw OCR state_dict + sidecar JSON."""
    torch.manual_seed(42)
    model = LprNet(num_classes=len(DEFAULT_OCR_CHARSET), dropout_rate=0.0)
    model.eval()
    weights_path = tmp_path / "ocr_raw.pt"
    torch.save(model.state_dict(), weights_path)

    config_path = tmp_path / "ocr_config.json"
    meta = ocr_metadata_dict(charset=DEFAULT_OCR_CHARSET, blank_token_index=0)
    meta.pop("format_version", None)
    config_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return weights_path, config_path


def _save_synthetic_rgb_png(path: Path, seed: int, hw: tuple[int, int]) -> None:
    """Write a deterministic synthetic RGB PNG image without external assets."""
    rng = np.random.default_rng(seed)
    height, width = hw
    arr = rng.integers(0, 256, size=(height, width, 3), dtype=np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(arr, mode="RGB").save(path)


@pytest.fixture
def exported_detector_dir(tmp_path: Path, detector_checkpoint_path: Path) -> Path:
    """Export a deterministic FP32 detector ONNX model + manifest.fragment.json."""
    from typer.testing import CliRunner

    from edgealpr_export.cli import app

    out_dir = tmp_path / "exported_detector"
    res = CliRunner().invoke(
        app,
        [
            "export",
            "--role",
            "detector",
            "--weights",
            str(detector_checkpoint_path),
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    return out_dir


@pytest.fixture
def exported_ocr_dir(tmp_path: Path, ocr_checkpoint_path: Path) -> Path:
    """Export a deterministic FP32 OCR ONNX model + charset.txt + manifest.fragment.json."""
    from typer.testing import CliRunner

    from edgealpr_export.cli import app

    out_dir = tmp_path / "exported_ocr"
    res = CliRunner().invoke(
        app,
        [
            "export",
            "--role",
            "ocr",
            "--weights",
            str(ocr_checkpoint_path),
            "--out",
            str(out_dir),
        ],
    )
    assert res.exit_code == 0, res.output
    return out_dir


@pytest.fixture
def detector_calib_and_eval_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create disjoint calibration and labeled detector evaluation directories."""
    calib_dir = tmp_path / "det_calib"
    eval_dir = tmp_path / "det_eval"

    for idx in range(4):
        _save_synthetic_rgb_png(calib_dir / f"calib_{idx:02d}.png", seed=100 + idx, hw=(128, 128))

    eval_samples: dict[str, object] = {}
    for idx in range(3):
        rel_name = f"eval_{idx:02d}.png"
        _save_synthetic_rgb_png(eval_dir / rel_name, seed=200 + idx, hw=(128, 128))
        boxes = [{"x1": 16.0, "y1": 24.0, "x2": 96.0, "y2": 64.0, "class_id": 0}] if idx < 2 else []
        eval_samples[rel_name] = {"boxes": boxes}

    (eval_dir / "labels.json").write_text(
        json.dumps({"version": "1.0", "role": "detector", "samples": eval_samples}, indent=2),
        encoding="utf-8",
    )
    return calib_dir, eval_dir


@pytest.fixture
def ocr_calib_and_eval_dirs(tmp_path: Path) -> tuple[Path, Path]:
    """Create disjoint calibration and labeled OCR evaluation directories."""
    calib_dir = tmp_path / "ocr_calib"
    eval_dir = tmp_path / "ocr_eval"

    for idx in range(4):
        _save_synthetic_rgb_png(calib_dir / f"calib_{idx:02d}.png", seed=300 + idx, hw=(24, 94))

    plate_texts = ("29A12345", "30F99999", "51G00123")
    eval_samples: dict[str, object] = {}
    for idx, text in enumerate(plate_texts):
        rel_name = f"eval_{idx:02d}.png"
        _save_synthetic_rgb_png(eval_dir / rel_name, seed=400 + idx, hw=(24, 94))
        eval_samples[rel_name] = {"text": text}

    (eval_dir / "labels.json").write_text(
        json.dumps({"version": "1.0", "role": "ocr", "samples": eval_samples}, indent=2),
        encoding="utf-8",
    )
    return calib_dir, eval_dir


@pytest.fixture
def quantized_detector_dir(
    tmp_path: Path,
    exported_detector_dir: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
) -> Path:
    """Quantize the exported detector ONNX model and emit a passing accuracy report."""
    from typer.testing import CliRunner

    from edgealpr_export.cli import app

    calib_dir, eval_dir = detector_calib_and_eval_dirs
    out_dir = tmp_path / "quantized_detector"
    res = CliRunner().invoke(
        app,
        [
            "quantize",
            "--model",
            str(exported_detector_dir / "detector.onnx"),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(out_dir),
            "--max-map-drop",
            "1.0",
            "--latency-warmup",
            "1",
            "--latency-runs",
            "2",
        ],
    )
    assert res.exit_code == 0, res.output
    return out_dir


@pytest.fixture
def quantized_ocr_dir(
    tmp_path: Path,
    exported_ocr_dir: Path,
    ocr_calib_and_eval_dirs: tuple[Path, Path],
) -> Path:
    """Quantize the exported OCR ONNX model and emit a passing accuracy report."""
    from typer.testing import CliRunner

    from edgealpr_export.cli import app

    calib_dir, eval_dir = ocr_calib_and_eval_dirs
    out_dir = tmp_path / "quantized_ocr"
    res = CliRunner().invoke(
        app,
        [
            "quantize",
            "--model",
            str(exported_ocr_dir / "ocr.onnx"),
            "--calib-dir",
            str(calib_dir),
            "--eval-dir",
            str(eval_dir),
            "--out",
            str(out_dir),
            "--max-exact-match-drop",
            "1.0",
            "--latency-warmup",
            "1",
            "--latency-runs",
            "2",
        ],
    )
    assert res.exit_code == 0, res.output
    return out_dir

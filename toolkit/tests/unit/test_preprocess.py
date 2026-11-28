"""Unit tests for Contract A 0.1.0 image preprocessing."""

from __future__ import annotations

import numpy as np
from PIL import Image

from edgealpr_export.parity.preprocess import preprocess_image
from edgealpr_export.types import (
    InputTensorSpec,
    LetterboxResizePolicy,
    MeanStdNormalization,
    ScaleNormalization,
    StretchResizePolicy,
)


def test_preprocess_letterbox_bgr_scale_nchw() -> None:
    """Letterbox pads symmetrically with pad_value, swaps RGB->BGR, and scales."""
    # Source image 40x20 (WxH) pure red (R=200, G=50, B=10)
    raw = np.zeros((20, 40, 3), dtype=np.uint8)
    raw[:, :, 0] = 200
    raw[:, :, 1] = 50
    raw[:, :, 2] = 10
    img = Image.fromarray(raw, mode="RGB")

    spec = InputTensorSpec(
        tensor_name="images",
        shape=(1, 3, 40, 40),
        dtype="float32",
        layout="NCHW",
        color_order="BGR",
        normalization=ScaleNormalization(scale=0.5),
        resize_policy=LetterboxResizePolicy(pad_value=114),
    )
    out = preprocess_image(img, spec)
    assert out.shape == (1, 3, 40, 40)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]

    # Top row is pure letterbox pad (114 * 0.5 = 57.0 across all 3 channels)
    np.testing.assert_allclose(out[0, :, 0, 0], [57.0, 57.0, 57.0], atol=1e-5)
    # Center pixel has BGR order: B=10*0.5=5, G=50*0.5=25, R=200*0.5=100
    np.testing.assert_allclose(out[0, :, 20, 20], [5.0, 25.0, 100.0], atol=1e-5)


def test_preprocess_stretch_rgb_mean_std_nhwc() -> None:
    """Stretch resizes directly and applies Contract A (x / 255 - mean) / std in NHWC."""
    raw = np.full((12, 16, 3), 255, dtype=np.uint8)
    raw[:, :, 0] = 255
    raw[:, :, 1] = 127
    raw[:, :, 2] = 0
    img = Image.fromarray(raw, mode="RGB")

    spec = InputTensorSpec(
        tensor_name="plate_crop",
        shape=(None, 24, 94, 3),
        dtype="float32",
        layout="NHWC",
        color_order="RGB",
        normalization=MeanStdNormalization(mean=(0.5, 0.5, 0.5), std=(0.5, 0.5, 0.5)),
        resize_policy=StretchResizePolicy(),
    )
    out = preprocess_image(img, spec)
    assert out.shape == (1, 24, 94, 3)
    assert out.dtype == np.float32
    assert out.flags["C_CONTIGUOUS"]

    expected = np.array(
        [
            (1.0 - 0.5) / 0.5,
            (127.0 / 255.0 - 0.5) / 0.5,
            (0.0 - 0.5) / 0.5,
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(out[0, 12, 47, :], expected, atol=1e-5)

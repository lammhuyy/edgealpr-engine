"""Contract A 0.1.0 image preprocessing for parity verification."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
from PIL import Image

from edgealpr_export.errors import MetadataError
from edgealpr_export.types import (
    InputTensorSpec,
    LetterboxResizePolicy,
    MeanStdNormalization,
    ScaleNormalization,
)


def _extract_target_hw(input_spec: InputTensorSpec) -> tuple[int, int]:
    if len(input_spec.shape) != 4:
        raise MetadataError(f"Preprocessing requires 4D input shape, got {list(input_spec.shape)}.")
    if input_spec.layout == "NCHW":
        channels, height, width = input_spec.shape[1], input_spec.shape[2], input_spec.shape[3]
    else:
        height, width, channels = input_spec.shape[1], input_spec.shape[2], input_spec.shape[3]

    if channels != 3:
        raise MetadataError(f"Preprocessing requires 3 channels, got {channels!r}.")
    if height is None or width is None:
        raise MetadataError(
            f"Preprocessing requires static height and width, got H={height!r}, W={width!r}."
        )
    return height, width


def _resize_image(
    rgb_img: Image.Image,
    target_h: int,
    target_w: int,
    input_spec: InputTensorSpec,
) -> Image.Image:
    policy = input_spec.resize_policy
    if isinstance(policy, LetterboxResizePolicy):
        src_w, src_h = rgb_img.size
        scale = min(target_w / src_w, target_h / src_h)
        new_w = max(1, round(src_w * scale))
        new_h = max(1, round(src_h * scale))
        resized = rgb_img.resize((new_w, new_h), resample=Image.Resampling.BILINEAR)
        pad = policy.pad_value
        canvas = Image.new("RGB", (target_w, target_h), color=(pad, pad, pad))
        paste_x = (target_w - new_w) // 2
        paste_y = (target_h - new_h) // 2
        canvas.paste(resized, (paste_x, paste_y))
        return canvas

    return rgb_img.resize((target_w, target_h), resample=Image.Resampling.BILINEAR)


def _expand_channel_stats(values: tuple[float, ...], name: str) -> npt.NDArray[np.float32]:
    if len(values) == 1:
        expanded = [values[0], values[0], values[0]]
    elif len(values) == 3:
        expanded = list(values)
    else:
        raise MetadataError(
            f"Normalization {name} length must be 1 or 3 for 3-channel images, got {len(values)}."
        )
    return np.asarray(expanded, dtype=np.float32).reshape(1, 1, 3)


def preprocess_image(image: Image.Image, input_spec: InputTensorSpec) -> npt.NDArray[np.float32]:
    """Preprocess an image according to Contract A 0.1.0 InputTensorSpec."""
    target_h, target_w = _extract_target_hw(input_spec)
    rgb_img = image.convert("RGB")
    resized_img = _resize_image(rgb_img, target_h, target_w, input_spec)

    arr = np.asarray(resized_img, dtype=np.float32)
    if input_spec.color_order == "BGR":
        arr = arr[:, :, ::-1]

    norm = input_spec.normalization
    if isinstance(norm, ScaleNormalization):
        arr = arr * np.float32(norm.scale)
    elif isinstance(norm, MeanStdNormalization):
        mean_arr = _expand_channel_stats(norm.mean, "mean")
        std_arr = _expand_channel_stats(norm.std, "std")
        arr = (arr / np.float32(255.0) - mean_arr) / std_arr

    if input_spec.layout == "NCHW":
        arr = np.transpose(arr, (2, 0, 1))

    return np.ascontiguousarray(arr[np.newaxis, ...], dtype=np.float32)

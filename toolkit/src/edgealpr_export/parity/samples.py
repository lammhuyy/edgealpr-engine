"""Sample image generation and loading for post-export parity verification."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from edgealpr_export.errors import ParityError
from edgealpr_export.types import ModelRole, SampleSource

_IMAGE_SUFFIXES: frozenset[str] = frozenset({".png", ".jpg", ".jpeg", ".bmp"})


@dataclass(frozen=True, slots=True)
class SampleImage:
    """In-memory RGB image paired with a deterministic sample identifier."""

    sample_id: str
    image: Image.Image


def generate_builtin_samples(role: ModelRole) -> tuple[SampleImage, ...]:
    """Generate three deterministic synthetic RGB sample images for the given role."""
    if role == "detector":
        # 1. High-contrast synthetic license-plate rectangle on dark background
        plate = np.full((120, 160, 3), 24, dtype=np.uint8)
        plate[42:78, 30:130, :] = 235
        plate[52:68, 46:114, :] = 40

        # 2. Deterministic multi-color grid pattern
        grid = np.zeros((120, 160, 3), dtype=np.uint8)
        grid[:, ::10, 0] = 220
        grid[::8, :, 1] = 180
        grid[:, 5::10, 2] = 200

        # 3. Uniform neutral gray scene (covers zero-detection scenario cleanly)
        uniform = np.full((120, 160, 3), 114, dtype=np.uint8)

        return (
            SampleImage("builtin_detector_0_plate", Image.fromarray(plate, mode="RGB")),
            SampleImage("builtin_detector_1_grid", Image.fromarray(grid, mode="RGB")),
            SampleImage("builtin_detector_2_uniform", Image.fromarray(uniform, mode="RGB")),
        )

    # role == "ocr"
    # 1. Dark stroke patterns on bright plate crop strip
    chars = np.full((32, 120, 3), 232, dtype=np.uint8)
    for x_start in (12, 28, 44, 64, 80, 96):
        chars[6:26, x_start : x_start + 8, :] = 28

    # 2. Horizontal gradient + vertical stripes
    grad_x = np.linspace(20, 230, num=120, dtype=np.uint8)
    gradient = np.broadcast_to(grad_x[np.newaxis, :, np.newaxis], (32, 120, 3)).copy()
    gradient[:, ::12, 1] = 60

    # 3. Uniform gray strip
    uniform_ocr = np.full((32, 120, 3), 128, dtype=np.uint8)

    return (
        SampleImage("builtin_ocr_0_chars", Image.fromarray(chars, mode="RGB")),
        SampleImage("builtin_ocr_1_gradient", Image.fromarray(gradient, mode="RGB")),
        SampleImage("builtin_ocr_2_uniform", Image.fromarray(uniform_ocr, mode="RGB")),
    )


def load_user_samples(samples_dir: Path) -> tuple[SampleImage, ...]:
    """Load sorted RGB images from a user-provided directory."""
    try:
        candidates = sorted(
            path
            for path in samples_dir.iterdir()
            if path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES
        )
    except OSError as exc:
        raise ParityError(f"Unable to read samples directory {samples_dir}: {exc}") from exc

    if not candidates:
        raise ParityError(
            f"No supported sample images ({', '.join(sorted(_IMAGE_SUFFIXES))}) "
            f"found in {samples_dir}."
        )

    loaded: list[SampleImage] = []
    for path in candidates:
        try:
            with Image.open(path) as raw_img:
                raw_img.load()
                rgb_img = raw_img.convert("RGB")
        except (OSError, ValueError, UnidentifiedImageError) as exc:
            raise ParityError(f"Invalid or unreadable sample image {path}: {exc}") from exc
        loaded.append(SampleImage(sample_id=path.name, image=rgb_img))

    return tuple(loaded)


def load_samples(
    role: ModelRole,
    samples_dir: Path | None,
) -> tuple[SampleSource, tuple[SampleImage, ...]]:
    """Return ('user'|'builtin', sample images) for parity verification."""
    if samples_dir is not None:
        return "user", load_user_samples(samples_dir)
    return "builtin", generate_builtin_samples(role)

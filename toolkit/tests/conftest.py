"""Shared non-model test fixtures for edgealpr_export."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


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

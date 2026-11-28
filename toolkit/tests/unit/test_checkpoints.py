"""Unit tests for checkpoint loading, role matching, and metadata validation errors."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from edgealpr_export.errors import CheckpointError, MetadataError
from edgealpr_export.export.checkpoints import load_checkpoint
from tests.conftest import detector_metadata_dict, ocr_metadata_dict


def test_load_checkpoint_rejects_empty_corrupt_truncated_files(
    empty_weights_file: Path,
    corrupt_weights_file: Path,
    truncated_weights_file: Path,
) -> None:
    """Empty, corrupted, and truncated weights raise CheckpointError."""
    with pytest.raises(CheckpointError, match="empty"):
        load_checkpoint(empty_weights_file, expected_role="detector")

    with pytest.raises(CheckpointError, match="invalid or corrupted"):
        load_checkpoint(corrupt_weights_file, expected_role="ocr")

    with pytest.raises(CheckpointError, match="invalid or corrupted"):
        load_checkpoint(truncated_weights_file, expected_role="detector")


def test_load_checkpoint_rejects_non_dict_bad_version_and_raw_without_config(
    tmp_path: Path,
    detector_raw_state_dict_and_config: tuple[Path, Path],
    invalid_json_config_file: Path,
) -> None:
    """Non-dict payloads, bad format_version, raw weights without --config, and bad JSON fail."""
    non_dict = tmp_path / "list.pt"
    torch.save([1, 2, 3], non_dict)
    with pytest.raises(CheckpointError, match="expected a checkpoint dictionary"):
        load_checkpoint(non_dict, expected_role="detector")

    bad_ver = tmp_path / "bad_ver.pt"
    torch.save({"format_version": "99", "state_dict": {"w": torch.zeros(1)}}, bad_ver)
    with pytest.raises(CheckpointError, match="format_version"):
        load_checkpoint(bad_ver, expected_role="detector")

    raw_weights, _ = detector_raw_state_dict_and_config
    with pytest.raises(CheckpointError, match="--config"):
        load_checkpoint(raw_weights, expected_role="detector")

    with pytest.raises(MetadataError, match="Failed to read JSON config"):
        load_checkpoint(raw_weights, expected_role="detector", config_path=invalid_json_config_file)


def test_load_checkpoint_rejects_role_mismatch_and_unsupported_arch(
    tmp_path: Path,
    detector_checkpoint_path: Path,
    ocr_checkpoint_path: Path,
) -> None:
    """Role mismatches and unknown or cross-role architectures raise CheckpointError."""
    with pytest.raises(CheckpointError, match="Role mismatch"):
        load_checkpoint(detector_checkpoint_path, expected_role="ocr")

    with pytest.raises(CheckpointError, match="Role mismatch"):
        load_checkpoint(ocr_checkpoint_path, expected_role="detector")

    payload = torch.load(detector_checkpoint_path, map_location="cpu", weights_only=True)
    payload["arch"] = "yolov99"
    bad_arch = tmp_path / "bad_arch.pt"
    torch.save(payload, bad_arch)
    with pytest.raises(CheckpointError, match="Unsupported architecture"):
        load_checkpoint(bad_arch, expected_role="detector")


def test_load_checkpoint_rejects_state_dict_mismatch(
    tmp_path: Path,
    detector_checkpoint_path: Path,
) -> None:
    """Strict state_dict loading rejects missing or incompatible parameters."""
    payload = torch.load(detector_checkpoint_path, map_location="cpu", weights_only=True)
    del payload["state_dict"]["backbone.backbone.stem.conv.conv.weight"]
    bad_sd = tmp_path / "bad_state_dict.pt"
    torch.save(payload, bad_sd)
    with pytest.raises(CheckpointError, match="state_dict does not match"):
        load_checkpoint(bad_sd, expected_role="detector")


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("input", "tensor_name"),
        ("input", "shape"),
        ("input", "layout"),
        ("input", "color_order"),
        ("input", "normalization"),
        ("input", "resize_policy"),
        ("output_semantics", "box_format"),
        ("output_semantics", "nms_applied"),
        ("postprocess", "conf_threshold"),
    ],
)
def test_load_checkpoint_rejects_missing_detector_spec_fields(
    tmp_path: Path,
    detector_raw_state_dict_and_config: tuple[Path, Path],
    section: str,
    field: str,
) -> None:
    """Every mandatory detector spec field must be present rather than guessed."""
    weights_path, _ = detector_raw_state_dict_and_config
    meta = detector_metadata_dict()
    spec = meta["spec"]
    assert isinstance(spec, dict)
    target_section = spec[section]
    assert isinstance(target_section, dict)
    del target_section[field]

    cfg_path = tmp_path / f"missing_{section}_{field}.json"
    cfg_path.write_text(json.dumps(meta), encoding="utf-8")
    with pytest.raises(MetadataError, match=field):
        load_checkpoint(weights_path, expected_role="detector", config_path=cfg_path)


def test_load_checkpoint_rejects_invalid_ocr_charset_blank_and_extra_keys(
    tmp_path: Path,
    ocr_raw_state_dict_and_config: tuple[Path, Path],
    detector_raw_state_dict_and_config: tuple[Path, Path],
) -> None:
    """Invalid OCR charset/blank index, spatial dims, and extra normalization/resize keys fail."""
    ocr_weights, _ = ocr_raw_state_dict_and_config

    short_charset_meta = ocr_metadata_dict(charset=["-"], blank_token_index=0)
    short_cfg = tmp_path / "short_charset.json"
    short_cfg.write_text(json.dumps(short_charset_meta), encoding="utf-8")
    with pytest.raises(MetadataError, match="at least 2"):
        load_checkpoint(ocr_weights, expected_role="ocr", config_path=short_cfg)

    bad_blank_meta = ocr_metadata_dict(blank_token_index=99)
    bad_blank_cfg = tmp_path / "bad_blank.json"
    bad_blank_cfg.write_text(json.dumps(bad_blank_meta), encoding="utf-8")
    with pytest.raises(MetadataError, match="blank_token_index"):
        load_checkpoint(ocr_weights, expected_role="ocr", config_path=bad_blank_cfg)

    bad_hw_meta = ocr_metadata_dict()
    assert isinstance(bad_hw_meta["spec"], dict)
    assert isinstance(bad_hw_meta["spec"]["input"], dict)
    bad_hw_meta["spec"]["input"]["shape"] = [None, 3, 32, 94]
    bad_hw_cfg = tmp_path / "bad_hw.json"
    bad_hw_cfg.write_text(json.dumps(bad_hw_meta), encoding="utf-8")
    with pytest.raises(MetadataError, match="24x94"):
        load_checkpoint(ocr_weights, expected_role="ocr", config_path=bad_hw_cfg)

    det_weights, _ = detector_raw_state_dict_and_config
    extra_key_meta = detector_metadata_dict()
    assert isinstance(extra_key_meta["spec"], dict)
    assert isinstance(extra_key_meta["spec"]["input"], dict)
    assert isinstance(extra_key_meta["spec"]["input"]["normalization"], dict)
    extra_key_meta["spec"]["input"]["normalization"]["unexpected"] = 1
    extra_cfg = tmp_path / "extra_key.json"
    extra_cfg.write_text(json.dumps(extra_key_meta), encoding="utf-8")
    with pytest.raises(MetadataError, match="unsupported keys"):
        load_checkpoint(det_weights, expected_role="detector", config_path=extra_cfg)


def test_load_checkpoint_rejects_nms_applied_true_for_yolox_tiny(
    tmp_path: Path,
    detector_raw_state_dict_and_config: tuple[Path, Path],
) -> None:
    """NMS-free yolox_tiny checkpoints must reject spec.output_semantics.nms_applied=True."""
    det_weights, _ = detector_raw_state_dict_and_config
    meta = detector_metadata_dict()
    assert isinstance(meta["spec"], dict)
    assert isinstance(meta["spec"]["output_semantics"], dict)
    meta["spec"]["output_semantics"]["nms_applied"] = True
    cfg_path = tmp_path / "nms_applied_true.json"
    cfg_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(MetadataError, match="nms_applied"):
        load_checkpoint(det_weights, expected_role="detector", config_path=cfg_path)


def test_load_checkpoint_rejects_ocr_charset_mismatch_when_num_classes_omitted(
    tmp_path: Path,
    ocr_raw_state_dict_and_config: tuple[Path, Path],
) -> None:
    """OCR charset length is validated against resolved LPRNet num_classes even when omitted."""
    ocr_weights, _ = ocr_raw_state_dict_and_config
    meta = ocr_metadata_dict(charset=["-", "A", "B"], blank_token_index=0)
    assert isinstance(meta["arch_config"], dict)
    del meta["arch_config"]["num_classes"]
    cfg_path = tmp_path / "omitted_num_classes.json"
    cfg_path.write_text(json.dumps(meta), encoding="utf-8")

    with pytest.raises(MetadataError, match="num_classes"):
        load_checkpoint(ocr_weights, expected_role="ocr", config_path=cfg_path)

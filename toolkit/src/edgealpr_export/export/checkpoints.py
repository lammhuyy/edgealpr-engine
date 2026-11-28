"""Safe PyTorch checkpoint loading and strict tensor metadata validation."""

from __future__ import annotations

import json
import pickle
import zipfile
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from edgealpr_export.errors import CheckpointError, MetadataError
from edgealpr_export.export.models import DEFAULT_LPRNET_NUM_CLASSES, build_model
from edgealpr_export.types import (
    BoxFormat,
    ColorOrder,
    DetectorOutputSemantics,
    DetectorPostprocessSpec,
    DetectorScoreSemantics,
    InputTensorSpec,
    LetterboxResizePolicy,
    MeanStdNormalization,
    ModelRole,
    NormalizationSpec,
    OcrOutputSemantics,
    OcrPostprocessSpec,
    OcrScoreSemantics,
    ResizePolicy,
    ScaleNormalization,
    StretchResizePolicy,
    TensorDim,
    TensorDType,
    TensorLayout,
)


@dataclass(frozen=True, slots=True)
class LoadedCheckpoint:
    """Validated model instance paired with its explicit tensor and postprocess specs."""

    role: ModelRole
    arch: str
    model: nn.Module
    input_spec: InputTensorSpec
    output_semantics: DetectorOutputSemantics | OcrOutputSemantics
    postprocess_spec: DetectorPostprocessSpec | OcrPostprocessSpec
    charset: tuple[str, ...] | None


def _as_mapping(value: object, context: str) -> Mapping[str, object]:
    if not isinstance(value, Mapping):
        raise MetadataError(f"{context} must be an object/mapping.")
    result: dict[str, object] = {}
    for k, v in value.items():
        if not isinstance(k, str):
            raise MetadataError(f"{context} keys must be strings.")
        result[k] = v
    return result


def _require_key(mapping: Mapping[str, object], key: str, context: str) -> object:
    if key not in mapping:
        raise MetadataError(f"Missing required metadata field: {context}.{key}")
    return mapping[key]


def _require_str(mapping: Mapping[str, object], key: str, context: str) -> str:
    value = _require_key(mapping, key, context)
    if not isinstance(value, str) or not value:
        raise MetadataError(f"{context}.{key} must be a non-empty string.")
    return value


def _require_bool(mapping: Mapping[str, object], key: str, context: str) -> bool:
    value = _require_key(mapping, key, context)
    if not isinstance(value, bool):
        raise MetadataError(f"{context}.{key} must be a boolean.")
    return value


def _require_float(mapping: Mapping[str, object], key: str, context: str) -> float:
    value = _require_key(mapping, key, context)
    if not isinstance(value, int | float) or isinstance(value, bool):
        raise MetadataError(f"{context}.{key} must be a number.")
    return float(value)


def _require_int(mapping: Mapping[str, object], key: str, context: str) -> int:
    value = _require_key(mapping, key, context)
    if not isinstance(value, int) or isinstance(value, bool):
        raise MetadataError(f"{context}.{key} must be an integer.")
    return value


def _parse_shape(raw: object, context: str) -> tuple[TensorDim, ...]:
    if not isinstance(raw, list | tuple):
        raise MetadataError(f"{context} must be a list of dimension integers or null.")
    dims: list[TensorDim] = []
    for idx, item in enumerate(raw):
        if item is None:
            dims.append(None)
        elif isinstance(item, int) and not isinstance(item, bool) and item >= 1:
            dims.append(item)
        else:
            raise MetadataError(f"{context}[{idx}] must be null or integer >= 1, got {item!r}")
    return tuple(dims)


def _parse_normalization(raw: object, context: str) -> NormalizationSpec:
    norm = _as_mapping(raw, context)
    has_mean = "mean" in norm or "std" in norm
    has_scale = "scale" in norm
    if has_mean and has_scale:
        raise MetadataError(f"{context} cannot specify both mean/std and scale.")
    if has_scale:
        extra = set(norm.keys()) - {"scale"}
        if extra:
            raise MetadataError(f"{context} contains unsupported keys: {sorted(extra)}")
        scale_val = _require_float(norm, "scale", context)
        try:
            return ScaleNormalization(scale=scale_val)
        except ValueError as exc:
            raise MetadataError(str(exc)) from exc
    if has_mean:
        extra = set(norm.keys()) - {"mean", "std"}
        if extra:
            raise MetadataError(f"{context} contains unsupported keys: {sorted(extra)}")
        mean_raw = _require_key(norm, "mean", context)
        std_raw = _require_key(norm, "std", context)
        if not isinstance(mean_raw, list | tuple) or not isinstance(std_raw, list | tuple):
            raise MetadataError(f"{context}.mean and {context}.std must be numeric arrays.")
        mean_vals: list[float] = []
        std_vals: list[float] = []
        for idx, val in enumerate(mean_raw):
            if not isinstance(val, int | float) or isinstance(val, bool):
                raise MetadataError(f"{context}.mean[{idx}] must be numeric.")
            mean_vals.append(float(val))
        for idx, val in enumerate(std_raw):
            if not isinstance(val, int | float) or isinstance(val, bool):
                raise MetadataError(f"{context}.std[{idx}] must be numeric.")
            std_vals.append(float(val))
        try:
            return MeanStdNormalization(mean=tuple(mean_vals), std=tuple(std_vals))
        except ValueError as exc:
            raise MetadataError(str(exc)) from exc
    raise MetadataError(f"{context} must define either {{mean, std}} or {{scale}}.")


def _parse_resize_policy(raw: object, context: str) -> ResizePolicy:
    policy = _as_mapping(raw, context)
    mode = _require_str(policy, "mode", context)
    if mode == "letterbox":
        extra = set(policy.keys()) - {"mode", "pad_value"}
        if extra:
            raise MetadataError(f"{context} contains unsupported keys: {sorted(extra)}")
        pad_value = _require_int(policy, "pad_value", context)
        try:
            return LetterboxResizePolicy(pad_value=pad_value)
        except ValueError as exc:
            raise MetadataError(str(exc)) from exc
    if mode == "stretch":
        extra = set(policy.keys()) - {"mode"}
        if extra:
            raise MetadataError(f"{context} contains unsupported keys: {sorted(extra)}")
        return StretchResizePolicy()
    raise MetadataError(f"{context}.mode must be 'letterbox' or 'stretch', got {mode!r}")


def _parse_input_spec(raw: object) -> InputTensorSpec:
    mapping = _as_mapping(raw, "spec.input")
    tensor_name = _require_str(mapping, "tensor_name", "spec.input")
    shape = _parse_shape(_require_key(mapping, "shape", "spec.input"), "spec.input.shape")
    dtype_raw = _require_str(mapping, "dtype", "spec.input")
    if dtype_raw != "float32":
        raise MetadataError(
            f"spec.input.dtype must be 'float32' for FP32 export, got {dtype_raw!r}"
        )
    dtype: TensorDType = "float32"

    layout_raw = _require_str(mapping, "layout", "spec.input")
    if layout_raw not in ("NCHW", "NHWC"):
        raise MetadataError(f"spec.input.layout must be 'NCHW' or 'NHWC', got {layout_raw!r}")
    layout: TensorLayout = "NCHW" if layout_raw == "NCHW" else "NHWC"

    color_raw = _require_str(mapping, "color_order", "spec.input")
    if color_raw not in ("RGB", "BGR"):
        raise MetadataError(f"spec.input.color_order must be 'RGB' or 'BGR', got {color_raw!r}")
    color_order: ColorOrder = "RGB" if color_raw == "RGB" else "BGR"

    normalization = _parse_normalization(
        _require_key(mapping, "normalization", "spec.input"),
        "spec.input.normalization",
    )
    resize_policy = _parse_resize_policy(
        _require_key(mapping, "resize_policy", "spec.input"),
        "spec.input.resize_policy",
    )

    try:
        return InputTensorSpec(
            tensor_name=tensor_name,
            shape=shape,
            dtype=dtype,
            layout=layout,
            color_order=color_order,
            normalization=normalization,
            resize_policy=resize_policy,
        )
    except ValueError as exc:
        raise MetadataError(str(exc)) from exc


def _parse_detector_specs(
    spec: Mapping[str, object],
    arch: str,
) -> tuple[DetectorOutputSemantics, DetectorPostprocessSpec]:
    sem_map = _as_mapping(_require_key(spec, "output_semantics", "spec"), "spec.output_semantics")
    box_raw = _require_str(sem_map, "box_format", "spec.output_semantics")
    if box_raw not in ("xyxy", "xywh"):
        raise MetadataError(f"spec.output_semantics.box_format invalid: {box_raw!r}")
    box_format: BoxFormat = "xyxy" if box_raw == "xyxy" else "xywh"

    coords_normalized = _require_bool(sem_map, "coords_normalized", "spec.output_semantics")
    nms_applied = _require_bool(sem_map, "nms_applied", "spec.output_semantics")
    if arch == "yolox_tiny" and nms_applied:
        raise MetadataError(
            "spec.output_semantics.nms_applied must be false for 'yolox_tiny' "
            "(NMS is strictly outside the ONNX graph)."
        )
    score_raw = _require_str(sem_map, "score_semantics", "spec.output_semantics")
    if score_raw == "class_prob":
        det_score: DetectorScoreSemantics = "class_prob"
    elif score_raw == "objectness_times_class":
        det_score = "objectness_times_class"
    elif score_raw == "logit":
        det_score = "logit"
    else:
        raise MetadataError(f"spec.output_semantics.score_semantics invalid: {score_raw!r}")

    post_map = _as_mapping(_require_key(spec, "postprocess", "spec"), "spec.postprocess")
    conf_threshold = _require_float(post_map, "conf_threshold", "spec.postprocess")
    nms_iou_threshold = _require_float(post_map, "nms_iou_threshold", "spec.postprocess")

    try:
        output_sem = DetectorOutputSemantics(
            box_format=box_format,
            coords_normalized=coords_normalized,
            nms_applied=nms_applied,
            score_semantics=det_score,
        )
        postprocess = DetectorPostprocessSpec(
            conf_threshold=conf_threshold,
            nms_iou_threshold=nms_iou_threshold,
        )
    except ValueError as exc:
        raise MetadataError(str(exc)) from exc
    return output_sem, postprocess


def _parse_ocr_specs(
    spec: Mapping[str, object],
    arch: str,
    arch_config: Mapping[str, object],
) -> tuple[OcrOutputSemantics, OcrPostprocessSpec, tuple[str, ...]]:
    sem_map = _as_mapping(_require_key(spec, "output_semantics", "spec"), "spec.output_semantics")
    score_raw = _require_str(sem_map, "score_semantics", "spec.output_semantics")
    if score_raw == "softmax_prob":
        ocr_score: OcrScoreSemantics = "softmax_prob"
    elif score_raw == "log_softmax":
        ocr_score = "log_softmax"
    elif score_raw == "logit":
        ocr_score = "logit"
    else:
        raise MetadataError(f"spec.output_semantics.score_semantics invalid: {score_raw!r}")

    post_map = _as_mapping(_require_key(spec, "postprocess", "spec"), "spec.postprocess")
    charset_raw = _require_key(post_map, "charset", "spec.postprocess")
    if not isinstance(charset_raw, list | tuple) or len(charset_raw) < 2:
        raise MetadataError(
            "spec.postprocess.charset must be a list of at least 2 token strings "
            "(character tokens plus CTC blank)."
        )
    charset_list: list[str] = []
    for idx, token in enumerate(charset_raw):
        if not isinstance(token, str) or len(token) == 0 or "\n" in token or "\r" in token:
            raise MetadataError(
                f"spec.postprocess.charset[{idx}] must be a non-empty single-line string."
            )
        charset_list.append(token)
    charset = tuple(charset_list)

    blank_index = _require_int(post_map, "blank_token_index", "spec.postprocess")
    if not (0 <= blank_index < len(charset)):
        raise MetadataError(
            f"spec.postprocess.blank_token_index ({blank_index}) "
            f"must be in [0, {len(charset) - 1}]."
        )

    decoding = post_map.get("decoding", "ctc_greedy")
    if decoding != "ctc_greedy":
        raise MetadataError(f"spec.postprocess.decoding must be 'ctc_greedy', got {decoding!r}")

    charset_file_raw = post_map.get("charset_file", "charset.txt")
    if not isinstance(charset_file_raw, str) or not charset_file_raw:
        raise MetadataError("spec.postprocess.charset_file must be a non-empty relative filename.")

    num_classes_cfg = arch_config.get("num_classes")
    resolved_num_classes: int | None
    if num_classes_cfg is not None:
        if not isinstance(num_classes_cfg, int) or isinstance(num_classes_cfg, bool):
            raise MetadataError(
                f"arch_config.num_classes must be an integer, got {num_classes_cfg!r}."
            )
        resolved_num_classes = num_classes_cfg
    elif arch == "lprnet":
        resolved_num_classes = DEFAULT_LPRNET_NUM_CLASSES
    else:
        resolved_num_classes = None

    if resolved_num_classes is not None and resolved_num_classes != len(charset):
        raise MetadataError(
            f"OCR charset length ({len(charset)}) does not match "
            f"resolved model num_classes ({resolved_num_classes})."
        )

    try:
        output_sem = OcrOutputSemantics(score_semantics=ocr_score)
        postprocess = OcrPostprocessSpec(
            charset_file=charset_file_raw,
            blank_token_index=blank_index,
            decoding="ctc_greedy",
        )
    except ValueError as exc:
        raise MetadataError(str(exc)) from exc
    return output_sem, postprocess, charset


def _validate_arch_input_constraints(
    arch: str,
    input_spec: InputTensorSpec,
) -> None:
    if len(input_spec.shape) != 4:
        raise MetadataError(
            f"Architecture {arch!r} requires a 4D input shape, got {list(input_spec.shape)}."
        )
    if input_spec.layout == "NCHW":
        channels, height, width = input_spec.shape[1], input_spec.shape[2], input_spec.shape[3]
    else:
        height, width, channels = input_spec.shape[1], input_spec.shape[2], input_spec.shape[3]

    if channels != 3:
        raise MetadataError(f"Architecture {arch!r} requires 3 input channels, got {channels!r}.")

    if arch == "yolox_tiny":
        if (
            height is None
            or width is None
            or height % 32 != 0
            or width % 32 != 0
            or height < 32
            or width < 32
        ):
            raise MetadataError(
                f"yolox_tiny requires static height and width divisible by 32, "
                f"got H={height!r}, W={width!r}."
            )
    elif arch == "lprnet" and (height != 24 or width != 94):
        raise MetadataError(
            f"lprnet requires static spatial input 24x94 (HxW), got H={height!r}, W={width!r}."
        )


def _read_sidecar_config(config_path: Path) -> Mapping[str, object]:
    try:
        raw_text = config_path.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise MetadataError(f"Failed to read JSON config {config_path}: {exc}") from exc
    return _as_mapping(parsed, "config")


def _extract_state_dict(raw: object, context: str) -> dict[str, torch.Tensor]:
    if not isinstance(raw, Mapping) or len(raw) == 0:
        raise CheckpointError(f"{context} must be a non-empty parameter state_dict.")
    state_dict: dict[str, torch.Tensor] = {}
    for key, value in raw.items():
        if not isinstance(key, str) or not isinstance(value, torch.Tensor):
            raise CheckpointError(
                f"{context} contains invalid parameter entry for key {key!r}; "
                "expected string keys mapped to torch.Tensor values."
            )
        state_dict[key] = value
    return state_dict


def load_checkpoint(
    weights_path: Path,
    expected_role: ModelRole,
    config_path: Path | None = None,
) -> LoadedCheckpoint:
    """Safely load a PyTorch checkpoint and validate role, architecture, and tensor specs."""
    try:
        file_size = weights_path.stat().st_size
    except OSError as exc:
        raise CheckpointError(f"Unable to inspect weights file {weights_path}: {exc}") from exc
    if file_size == 0:
        raise CheckpointError(f"Weights file is empty (0 bytes): {weights_path}")

    try:
        payload: object = torch.load(weights_path, map_location="cpu", weights_only=True)
    except (
        OSError,
        RuntimeError,
        EOFError,
        ValueError,
        TypeError,
        KeyError,
        pickle.UnpicklingError,
        zipfile.BadZipFile,
    ) as exc:
        raise CheckpointError(
            f"Failed to load PyTorch weights from {weights_path}: invalid or corrupted file ({exc})"
        ) from exc

    if not isinstance(payload, Mapping) or len(payload) == 0:
        raise CheckpointError(
            f"Unsupported weights payload in {weights_path}: expected a checkpoint dictionary."
        )

    is_envelope = "state_dict" in payload
    if is_envelope:
        fmt = payload.get("format_version")
        if fmt != "1":
            raise CheckpointError(
                f"Unsupported checkpoint format_version {fmt!r} in {weights_path}; expected '1'."
            )
        state_dict = _extract_state_dict(payload["state_dict"], "checkpoint.state_dict")
        metadata_source: Mapping[str, object] = (
            _read_sidecar_config(config_path)
            if config_path is not None
            else _as_mapping(payload, "checkpoint")
        )
    else:
        if config_path is None:
            raise CheckpointError(
                f"Weights file {weights_path} appears to be a raw state_dict without envelope "
                "metadata; supply --config <path> with role, arch, arch_config, and spec."
            )
        state_dict = _extract_state_dict(payload, "weights")
        metadata_source = _read_sidecar_config(config_path)

    role_raw = metadata_source.get("role")
    if role_raw not in ("detector", "ocr"):
        raise CheckpointError(
            f"Checkpoint metadata missing or invalid 'role': {role_raw!r} "
            "(expected 'detector' or 'ocr')."
        )
    if role_raw != expected_role:
        raise CheckpointError(
            f"Role mismatch: CLI requested --role {expected_role!r}, "
            f"but weights specify role {role_raw!r}."
        )

    arch_raw = metadata_source.get("arch")
    if not isinstance(arch_raw, str) or not arch_raw:
        raise CheckpointError("Checkpoint metadata missing required 'arch' identifier.")

    arch_config_raw = metadata_source.get("arch_config", {})
    arch_config = _as_mapping(arch_config_raw, "arch_config")
    spec = _as_mapping(_require_key(metadata_source, "spec", "checkpoint"), "spec")

    input_spec = _parse_input_spec(_require_key(spec, "input", "spec"))
    _validate_arch_input_constraints(arch_raw, input_spec)

    output_semantics: DetectorOutputSemantics | OcrOutputSemantics
    postprocess_spec: DetectorPostprocessSpec | OcrPostprocessSpec
    charset: tuple[str, ...] | None
    if expected_role == "detector":
        output_semantics, postprocess_spec = _parse_detector_specs(spec, arch_raw)
        charset = None
    else:
        output_semantics, postprocess_spec, charset = _parse_ocr_specs(spec, arch_raw, arch_config)

    model = build_model(expected_role, arch_raw, arch_config)
    try:
        model.load_state_dict(state_dict, strict=True)
    except (RuntimeError, TypeError, ValueError) as exc:
        raise CheckpointError(
            f"Weights state_dict does not match {arch_raw!r} architecture: {exc}"
        ) from exc
    model.eval()

    return LoadedCheckpoint(
        role=expected_role,
        arch=arch_raw,
        model=model,
        input_spec=input_spec,
        output_semantics=output_semantics,
        postprocess_spec=postprocess_spec,
        charset=charset,
    )

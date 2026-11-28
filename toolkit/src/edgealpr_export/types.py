"""Frozen domain dataclasses and constraint validators aligned with Contract A 0.1.0."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeGuard

ModelRole = Literal["detector", "ocr"]
Precision = Literal["fp32"]
TensorDType = Literal["float32", "float16", "uint8", "int8", "int32", "int64"]
TensorLayout = Literal["NCHW", "NHWC"]
ColorOrder = Literal["RGB", "BGR"]
BoxFormat = Literal["xyxy", "xywh"]
DetectorScoreSemantics = Literal["class_prob", "objectness_times_class", "logit"]
OcrScoreSemantics = Literal["softmax_prob", "log_softmax", "logit"]
OcrDecoding = Literal["ctc_greedy"]
SampleSource = Literal["builtin", "user"]
TensorDim = int | None

_VALID_ROLES: frozenset[str] = frozenset({"detector", "ocr"})
_VALID_DTYPES: frozenset[str] = frozenset({"float32", "float16", "uint8", "int8", "int32", "int64"})
_VALID_LAYOUTS: frozenset[str] = frozenset({"NCHW", "NHWC"})
_VALID_COLOR_ORDERS: frozenset[str] = frozenset({"RGB", "BGR"})
_VALID_BOX_FORMATS: frozenset[str] = frozenset({"xyxy", "xywh"})
_VALID_DETECTOR_SCORES: frozenset[str] = frozenset(
    {"class_prob", "objectness_times_class", "logit"}
)
_VALID_OCR_SCORES: frozenset[str] = frozenset({"softmax_prob", "log_softmax", "logit"})

_SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
_GIT_HASH_RE = re.compile(r"^[0-9a-f]{7,40}$")
_RELATIVE_ONNX_FILE_RE = re.compile(r"^(?!.*\.\.)[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*\.onnx$")
_RELATIVE_FILE_RE = re.compile(r"^(?!.*\.\.)[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*$")


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, int | float) and not isinstance(value, bool) and math.isfinite(value)


def _validate_shape(shape: tuple[TensorDim, ...], field_name: str) -> None:
    if not (1 <= len(shape) <= 8):
        raise ValueError(f"{field_name} must have 1..8 dimensions, got {len(shape)}")
    for idx, dim in enumerate(shape):
        if dim is None:
            continue
        if not _is_strict_int(dim) or dim < 1:
            raise ValueError(f"{field_name}[{idx}] must be None or an integer >= 1, got {dim!r}")


def _validate_non_empty_str(value: str, field_name: str) -> None:
    if not isinstance(value, str) or len(value) == 0:
        raise ValueError(f"{field_name} must be a non-empty string")


def _validate_sha256(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _SHA256_RE.match(value) is None:
        raise ValueError(f"{field_name} must be a 64-character lowercase hex SHA-256")


@dataclass(frozen=True, slots=True)
class ExportRequest:
    """Validated export CLI request parameters."""

    role: ModelRole
    weights_path: Path
    out_dir: Path
    config_path: Path | None = None
    samples_dir: Path | None = None
    atol: float = 1e-4
    rtol: float = 1e-3

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"ExportRequest.role must be 'detector' or 'ocr', got {self.role!r}")
        if not _is_finite_number(self.atol) or self.atol < 0.0:
            raise ValueError(f"ExportRequest.atol must be finite and >= 0.0, got {self.atol!r}")
        if not _is_finite_number(self.rtol) or self.rtol < 0.0:
            raise ValueError(f"ExportRequest.rtol must be finite and >= 0.0, got {self.rtol!r}")


@dataclass(frozen=True, slots=True)
class MeanStdNormalization:
    """Per-channel normalization: (x / 255.0 - mean[c]) / std[c]."""

    mean: tuple[float, ...]
    std: tuple[float, ...]

    def __post_init__(self) -> None:
        if not (1 <= len(self.mean) <= 4):
            raise ValueError(
                f"MeanStdNormalization.mean must have 1..4 elements, got {len(self.mean)}"
            )
        if len(self.std) != len(self.mean):
            raise ValueError(
                f"MeanStdNormalization.std length ({len(self.std)}) "
                f"must match mean length ({len(self.mean)})"
            )
        for idx, value in enumerate(self.mean):
            if not _is_finite_number(value):
                raise ValueError(f"MeanStdNormalization.mean[{idx}] must be finite, got {value!r}")
        for idx, value in enumerate(self.std):
            if not _is_finite_number(value) or value <= 0.0:
                raise ValueError(
                    f"MeanStdNormalization.std[{idx}] must be finite and > 0.0, got {value!r}"
                )

    def to_dict(self) -> dict[str, list[float]]:
        """Serialize to Contract A 0.1.0 normalization mapping."""
        return {
            "mean": [float(v) for v in self.mean],
            "std": [float(v) for v in self.std],
        }


@dataclass(frozen=True, slots=True)
class ScaleNormalization:
    """Linear scale normalization: x * scale."""

    scale: float

    def __post_init__(self) -> None:
        if not _is_finite_number(self.scale) or self.scale <= 0.0:
            raise ValueError(
                f"ScaleNormalization.scale must be finite and > 0.0, got {self.scale!r}"
            )

    def to_dict(self) -> dict[str, float]:
        """Serialize to Contract A 0.1.0 normalization mapping."""
        return {"scale": float(self.scale)}


NormalizationSpec = MeanStdNormalization | ScaleNormalization


@dataclass(frozen=True, slots=True)
class LetterboxResizePolicy:
    """Aspect-ratio-preserving resize with centered padding."""

    pad_value: int
    mode: Literal["letterbox"] = "letterbox"

    def __post_init__(self) -> None:
        if self.mode != "letterbox":
            raise ValueError(f"LetterboxResizePolicy.mode must be 'letterbox', got {self.mode!r}")
        if not _is_strict_int(self.pad_value) or not (0 <= self.pad_value <= 255):
            raise ValueError(
                f"LetterboxResizePolicy.pad_value must be an integer in [0, 255], "
                f"got {self.pad_value!r}"
            )

    def to_dict(self) -> dict[str, str | int]:
        """Serialize to Contract A 0.1.0 resize_policy mapping."""
        return {"mode": self.mode, "pad_value": self.pad_value}


@dataclass(frozen=True, slots=True)
class StretchResizePolicy:
    """Direct resize without aspect-ratio padding."""

    mode: Literal["stretch"] = "stretch"

    def __post_init__(self) -> None:
        if self.mode != "stretch":
            raise ValueError(f"StretchResizePolicy.mode must be 'stretch', got {self.mode!r}")

    def to_dict(self) -> dict[str, str]:
        """Serialize to Contract A 0.1.0 resize_policy mapping."""
        return {"mode": self.mode}


ResizePolicy = LetterboxResizePolicy | StretchResizePolicy


@dataclass(frozen=True, slots=True)
class InputTensorSpec:
    """Complete model input tensor and preprocessing specification."""

    tensor_name: str
    shape: tuple[TensorDim, ...]
    dtype: TensorDType
    layout: TensorLayout
    color_order: ColorOrder
    normalization: NormalizationSpec
    resize_policy: ResizePolicy

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.tensor_name, "InputTensorSpec.tensor_name")
        _validate_shape(self.shape, "InputTensorSpec.shape")
        if self.dtype not in _VALID_DTYPES:
            raise ValueError(f"InputTensorSpec.dtype invalid: {self.dtype!r}")
        if self.layout not in _VALID_LAYOUTS:
            raise ValueError(
                f"InputTensorSpec.layout must be 'NCHW' or 'NHWC', got {self.layout!r}"
            )
        if self.color_order not in _VALID_COLOR_ORDERS:
            raise ValueError(
                f"InputTensorSpec.color_order must be 'RGB' or 'BGR', got {self.color_order!r}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 inputSpec mapping."""
        return {
            "tensor_name": self.tensor_name,
            "shape": list(self.shape),
            "dtype": self.dtype,
            "layout": self.layout,
            "color_order": self.color_order,
            "normalization": self.normalization.to_dict(),
            "resize_policy": self.resize_policy.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class OutputTensorDescriptor:
    """Single output tensor descriptor (name, shape with None for dynamic dims, dtype)."""

    tensor_name: str
    shape: tuple[TensorDim, ...]
    dtype: TensorDType

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.tensor_name, "OutputTensorDescriptor.tensor_name")
        _validate_shape(self.shape, "OutputTensorDescriptor.shape")
        if self.dtype not in _VALID_DTYPES:
            raise ValueError(f"OutputTensorDescriptor.dtype invalid: {self.dtype!r}")

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 outputTensor mapping."""
        return {
            "tensor_name": self.tensor_name,
            "shape": list(self.shape),
            "dtype": self.dtype,
        }


@dataclass(frozen=True, slots=True)
class DetectorOutputSemantics:
    """Detector output tensor semantic interpretation."""

    box_format: BoxFormat
    coords_normalized: bool
    nms_applied: bool
    score_semantics: DetectorScoreSemantics

    def __post_init__(self) -> None:
        if self.box_format not in _VALID_BOX_FORMATS:
            raise ValueError(f"DetectorOutputSemantics.box_format invalid: {self.box_format!r}")
        if not isinstance(self.coords_normalized, bool):
            raise ValueError("DetectorOutputSemantics.coords_normalized must be a bool")
        if not isinstance(self.nms_applied, bool):
            raise ValueError("DetectorOutputSemantics.nms_applied must be a bool")
        if self.score_semantics not in _VALID_DETECTOR_SCORES:
            raise ValueError(
                f"DetectorOutputSemantics.score_semantics invalid: {self.score_semantics!r}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 detectorOutput.semantics mapping."""
        return {
            "box_format": self.box_format,
            "coords_normalized": self.coords_normalized,
            "nms_applied": self.nms_applied,
            "score_semantics": self.score_semantics,
        }


@dataclass(frozen=True, slots=True)
class DetectorOutputSpec:
    """Detector output tensors paired with semantic metadata."""

    tensors: tuple[OutputTensorDescriptor, ...]
    semantics: DetectorOutputSemantics

    def __post_init__(self) -> None:
        if len(self.tensors) < 1:
            raise ValueError("DetectorOutputSpec.tensors must contain at least one tensor")

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 detectorOutput mapping."""
        return {
            "tensors": [tensor.to_dict() for tensor in self.tensors],
            "semantics": self.semantics.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class DetectorPostprocessSpec:
    """Detector postprocessing thresholds."""

    conf_threshold: float
    nms_iou_threshold: float

    def __post_init__(self) -> None:
        if not _is_finite_number(self.conf_threshold) or not (0.0 <= self.conf_threshold <= 1.0):
            raise ValueError(
                f"DetectorPostprocessSpec.conf_threshold must be in [0.0, 1.0], "
                f"got {self.conf_threshold!r}"
            )
        if not _is_finite_number(self.nms_iou_threshold) or not (
            0.0 <= self.nms_iou_threshold <= 1.0
        ):
            raise ValueError(
                f"DetectorPostprocessSpec.nms_iou_threshold must be in [0.0, 1.0], "
                f"got {self.nms_iou_threshold!r}"
            )

    def to_dict(self) -> dict[str, float]:
        """Serialize to Contract A 0.1.0 detectorPostprocess mapping."""
        return {
            "conf_threshold": float(self.conf_threshold),
            "nms_iou_threshold": float(self.nms_iou_threshold),
        }


@dataclass(frozen=True, slots=True)
class OcrOutputSemantics:
    """OCR output tensor score semantics."""

    score_semantics: OcrScoreSemantics

    def __post_init__(self) -> None:
        if self.score_semantics not in _VALID_OCR_SCORES:
            raise ValueError(
                f"OcrOutputSemantics.score_semantics invalid: {self.score_semantics!r}"
            )

    def to_dict(self) -> dict[str, str]:
        """Serialize to Contract A 0.1.0 ocrOutput.semantics mapping."""
        return {"score_semantics": self.score_semantics}


@dataclass(frozen=True, slots=True)
class OcrOutputSpec:
    """OCR output tensors paired with semantic metadata."""

    tensors: tuple[OutputTensorDescriptor, ...]
    semantics: OcrOutputSemantics

    def __post_init__(self) -> None:
        if len(self.tensors) < 1:
            raise ValueError("OcrOutputSpec.tensors must contain at least one tensor")

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 ocrOutput mapping."""
        return {
            "tensors": [tensor.to_dict() for tensor in self.tensors],
            "semantics": self.semantics.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class OcrPostprocessSpec:
    """OCR CTC decoding postprocess specification."""

    charset_file: str
    blank_token_index: int
    decoding: OcrDecoding = "ctc_greedy"

    def __post_init__(self) -> None:
        if (
            not isinstance(self.charset_file, str)
            or _RELATIVE_FILE_RE.match(self.charset_file) is None
        ):
            raise ValueError(
                f"OcrPostprocessSpec.charset_file must be a valid relative path, "
                f"got {self.charset_file!r}"
            )
        if not _is_strict_int(self.blank_token_index) or self.blank_token_index < 0:
            raise ValueError(
                f"OcrPostprocessSpec.blank_token_index must be an integer >= 0, "
                f"got {self.blank_token_index!r}"
            )
        if self.decoding != "ctc_greedy":
            raise ValueError(
                f"OcrPostprocessSpec.decoding must be 'ctc_greedy', got {self.decoding!r}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 ocrPostprocess mapping."""
        return {
            "charset_file": self.charset_file,
            "blank_token_index": self.blank_token_index,
            "decoding": self.decoding,
        }


@dataclass(frozen=True, slots=True)
class ModelEntry:
    """Contract A 0.1.0 model entry for an exported FP32 ONNX artifact."""

    role: ModelRole
    file: str
    sha256: str
    precision: Precision
    input: InputTensorSpec
    output: DetectorOutputSpec | OcrOutputSpec
    postprocess: DetectorPostprocessSpec | OcrPostprocessSpec

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"ModelEntry.role must be 'detector' or 'ocr', got {self.role!r}")
        if not isinstance(self.file, str) or _RELATIVE_ONNX_FILE_RE.match(self.file) is None:
            raise ValueError(
                f"ModelEntry.file must be a safe relative .onnx path, got {self.file!r}"
            )
        _validate_sha256(self.sha256, "ModelEntry.sha256")
        if self.precision != "fp32":
            raise ValueError(f"ModelEntry.precision must be 'fp32', got {self.precision!r}")
        if self.role == "detector" and (
            not isinstance(self.output, DetectorOutputSpec)
            or not isinstance(self.postprocess, DetectorPostprocessSpec)
        ):
            raise ValueError(
                "ModelEntry with role='detector' requires DetectorOutputSpec and "
                "DetectorPostprocessSpec"
            )
        if self.role == "ocr" and (
            not isinstance(self.output, OcrOutputSpec)
            or not isinstance(self.postprocess, OcrPostprocessSpec)
        ):
            raise ValueError(
                "ModelEntry with role='ocr' requires OcrOutputSpec and OcrPostprocessSpec"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 modelEntry mapping."""
        return {
            "role": self.role,
            "file": self.file,
            "sha256": self.sha256,
            "precision": self.precision,
            "input": self.input.to_dict(),
            "output": self.output.to_dict(),
            "postprocess": self.postprocess.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Deterministic export input provenance metadata."""

    weights_sha256: str
    source_git_hash: str | None
    git_dirty: bool | None
    library_versions: dict[str, str]

    def __post_init__(self) -> None:
        _validate_sha256(self.weights_sha256, "ProvenanceRecord.weights_sha256")
        if self.source_git_hash is None:
            if self.git_dirty is not None:
                raise ValueError(
                    "ProvenanceRecord.git_dirty must be None when source_git_hash is None"
                )
        else:
            if (
                not isinstance(self.source_git_hash, str)
                or _GIT_HASH_RE.match(self.source_git_hash) is None
            ):
                raise ValueError(
                    "ProvenanceRecord.source_git_hash must match ^[0-9a-f]{7,40}$, "
                    f"got {self.source_git_hash!r}"
                )
            if not isinstance(self.git_dirty, bool):
                raise ValueError(
                    "ProvenanceRecord.git_dirty must be a bool when source_git_hash is set"
                )
        if not self.library_versions:
            raise ValueError("ProvenanceRecord.library_versions must not be empty")
        for name, version in self.library_versions.items():
            _validate_non_empty_str(name, "ProvenanceRecord.library_versions key")
            _validate_non_empty_str(version, f"ProvenanceRecord.library_versions[{name!r}]")

    def to_dict(self) -> dict[str, object]:
        """Serialize provenance record with sorted library_versions keys."""
        return {
            "weights_sha256": self.weights_sha256,
            "source_git_hash": self.source_git_hash,
            "git_dirty": self.git_dirty,
            "library_versions": dict(sorted(self.library_versions.items())),
        }


@dataclass(frozen=True, slots=True)
class ParitySampleResult:
    """Per-sample PyTorch-vs-ONNX Runtime numerical comparison result."""

    sample_id: str
    passed: bool
    max_abs_diff: float
    max_rel_diff: float
    has_non_finite: bool
    failure_reason: str | None = None

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.sample_id, "ParitySampleResult.sample_id")
        if not isinstance(self.passed, bool):
            raise ValueError("ParitySampleResult.passed must be a bool")
        if not isinstance(self.has_non_finite, bool):
            raise ValueError("ParitySampleResult.has_non_finite must be a bool")
        if not self.has_non_finite:
            if not _is_finite_number(self.max_abs_diff) or self.max_abs_diff < 0.0:
                raise ValueError(
                    f"ParitySampleResult.max_abs_diff must be finite and >= 0.0, "
                    f"got {self.max_abs_diff!r}"
                )
            if not _is_finite_number(self.max_rel_diff) or self.max_rel_diff < 0.0:
                raise ValueError(
                    f"ParitySampleResult.max_rel_diff must be finite and >= 0.0, "
                    f"got {self.max_rel_diff!r}"
                )


@dataclass(frozen=True, slots=True)
class ParityReport:
    """Aggregate post-export numerical parity verification report."""

    passed: bool
    num_samples: int
    atol: float
    rtol: float
    max_abs_diff: float
    max_rel_diff: float
    sample_source: SampleSource
    samples: tuple[ParitySampleResult, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.passed, bool):
            raise ValueError("ParityReport.passed must be a bool")
        if not _is_strict_int(self.num_samples) or self.num_samples < 1:
            raise ValueError(f"ParityReport.num_samples must be >= 1, got {self.num_samples!r}")
        if len(self.samples) != self.num_samples:
            raise ValueError(
                f"ParityReport.samples length ({len(self.samples)}) "
                f"must equal num_samples ({self.num_samples})"
            )
        if not _is_finite_number(self.atol) or self.atol < 0.0:
            raise ValueError(f"ParityReport.atol must be finite and >= 0.0, got {self.atol!r}")
        if not _is_finite_number(self.rtol) or self.rtol < 0.0:
            raise ValueError(f"ParityReport.rtol must be finite and >= 0.0, got {self.rtol!r}")
        if self.sample_source not in ("builtin", "user"):
            raise ValueError(
                f"ParityReport.sample_source must be 'builtin' or 'user', "
                f"got {self.sample_source!r}"
            )
        expected_passed = all(sample.passed for sample in self.samples)
        if self.passed != expected_passed:
            raise ValueError("ParityReport.passed must match whether all samples passed")
        if self.passed:
            if not _is_finite_number(self.max_abs_diff) or self.max_abs_diff < 0.0:
                raise ValueError("ParityReport.max_abs_diff must be finite and >= 0.0 when passed")
            if not _is_finite_number(self.max_rel_diff) or self.max_rel_diff < 0.0:
                raise ValueError("ParityReport.max_rel_diff must be finite and >= 0.0 when passed")

    def to_summary_dict(self) -> dict[str, object]:
        """Serialize deterministic parity summary for manifest.fragment.json."""
        return {
            "passed": self.passed,
            "num_samples": self.num_samples,
            "sample_source": self.sample_source,
            "atol": float(self.atol),
            "rtol": float(self.rtol),
            "max_abs_diff": float(self.max_abs_diff),
            "max_rel_diff": float(self.max_rel_diff),
        }


@dataclass(frozen=True, slots=True)
class DraftManifestFragment:
    """Top-level manifest.fragment.json payload aligned with Contract A 0.1.0."""

    contract_version: str
    source_git_hash: str | None
    model: ModelEntry
    provenance: ProvenanceRecord
    parity: ParityReport

    def __post_init__(self) -> None:
        if self.contract_version != "0.1.0":
            raise ValueError(
                f"DraftManifestFragment.contract_version must be '0.1.0', "
                f"got {self.contract_version!r}"
            )
        if self.source_git_hash != self.provenance.source_git_hash:
            raise ValueError(
                "DraftManifestFragment.source_git_hash must match provenance.source_git_hash"
            )
        if not self.parity.passed:
            raise ValueError("DraftManifestFragment requires a passing ParityReport")

    def to_dict(self) -> dict[str, object]:
        """Serialize to schema-conformant draft manifest fragment mapping."""
        return {
            "contract_version": self.contract_version,
            "source_git_hash": self.source_git_hash,
            "model": self.model.to_dict(),
            "provenance": self.provenance.to_dict(),
            "parity": self.parity.to_summary_dict(),
        }

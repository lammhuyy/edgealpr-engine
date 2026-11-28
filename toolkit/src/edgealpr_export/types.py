"""Frozen domain dataclasses and constraint validators aligned with Contract A 0.1.0."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeGuard

ModelRole = Literal["detector", "ocr"]
Precision = Literal["fp32", "int8"]
TensorDType = Literal["float32", "float16", "uint8", "int8", "int32", "int64"]
TensorLayout = Literal["NCHW", "NHWC"]
ColorOrder = Literal["RGB", "BGR"]
BoxFormat = Literal["xyxy", "xywh"]
DetectorScoreSemantics = Literal["class_prob", "objectness_times_class", "logit"]
OcrScoreSemantics = Literal["softmax_prob", "log_softmax", "logit"]
OcrDecoding = Literal["ctc_greedy"]
SampleSource = Literal["builtin", "user"]
QuantizationDType = Literal["QInt8", "QUInt8"]
CalibrateMethodName = Literal["MinMax", "Entropy", "Percentile"]
GateMetricName = Literal["map_50", "plate_exact_match"]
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
_RELATIVE_NPY_FILE_RE = re.compile(r"^(?!.*\.\.)[A-Za-z0-9._-]+(/[A-Za-z0-9._-]+)*\.npy$")
_SEMVER_RE = re.compile(
    r"^(0|[1-9]\d*)\.(0|[1-9]\d*)\.(0|[1-9]\d*)"
    r"(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?$"
)
_PACKAGE_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9._-]{0,63}$")
_UTC_TIMESTAMP_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(?:\.\d+)?Z$")
_GOLDEN_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")

ValidationCategory = Literal[
    "json",
    "schema",
    "semantic",
    "checksum",
    "charset",
    "onnx",
    "forbidden_file",
    "golden",
]
_VALID_VALIDATION_CATEGORIES: frozenset[str] = frozenset(
    {"json", "schema", "semantic", "checksum", "charset", "onnx", "forbidden_file", "golden"}
)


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
    """Contract A 0.1.0 model entry for an exported FP32 or INT8 ONNX artifact."""

    role: ModelRole
    file: str
    sha256: str
    precision: Precision
    input: InputTensorSpec
    output: DetectorOutputSpec | OcrOutputSpec
    postprocess: DetectorPostprocessSpec | OcrPostprocessSpec
    calibration_dataset_hash: str | None = None

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"ModelEntry.role must be 'detector' or 'ocr', got {self.role!r}")
        if not isinstance(self.file, str) or _RELATIVE_ONNX_FILE_RE.match(self.file) is None:
            raise ValueError(
                f"ModelEntry.file must be a safe relative .onnx path, got {self.file!r}"
            )
        _validate_sha256(self.sha256, "ModelEntry.sha256")
        if self.precision not in ("fp32", "int8"):
            raise ValueError(
                f"ModelEntry.precision must be 'fp32' or 'int8', got {self.precision!r}"
            )
        if self.precision == "int8":
            if self.calibration_dataset_hash is None:
                raise ValueError(
                    "ModelEntry with precision='int8' requires calibration_dataset_hash"
                )
            _validate_sha256(
                self.calibration_dataset_hash,
                "ModelEntry.calibration_dataset_hash",
            )
        elif self.calibration_dataset_hash is not None:
            raise ValueError(
                "ModelEntry with precision='fp32' must not set calibration_dataset_hash"
            )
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
        payload: dict[str, object] = {
            "role": self.role,
            "file": self.file,
            "sha256": self.sha256,
            "precision": self.precision,
            "input": self.input.to_dict(),
            "output": self.output.to_dict(),
            "postprocess": self.postprocess.to_dict(),
        }
        if self.precision == "int8" and self.calibration_dataset_hash is not None:
            payload["calibration_dataset_hash"] = self.calibration_dataset_hash
        return payload


def _validate_provenance_fields(
    source_git_hash: str | None,
    git_dirty: bool | None,
    library_versions: dict[str, str],
    prefix: str,
) -> None:
    if source_git_hash is None:
        if git_dirty is not None:
            raise ValueError(f"{prefix}.git_dirty must be None when source_git_hash is None")
    else:
        if not isinstance(source_git_hash, str) or _GIT_HASH_RE.match(source_git_hash) is None:
            raise ValueError(
                f"{prefix}.source_git_hash must match ^[0-9a-f]{{7,40}}$, got {source_git_hash!r}"
            )
        if not isinstance(git_dirty, bool):
            raise ValueError(f"{prefix}.git_dirty must be a bool when source_git_hash is set")
    if not library_versions:
        raise ValueError(f"{prefix}.library_versions must not be empty")
    for name, version in library_versions.items():
        _validate_non_empty_str(name, f"{prefix}.library_versions key")
        _validate_non_empty_str(version, f"{prefix}.library_versions[{name!r}]")


@dataclass(frozen=True, slots=True)
class ProvenanceRecord:
    """Deterministic export input provenance metadata."""

    weights_sha256: str
    source_git_hash: str | None
    git_dirty: bool | None
    library_versions: dict[str, str]

    def __post_init__(self) -> None:
        _validate_sha256(self.weights_sha256, "ProvenanceRecord.weights_sha256")
        _validate_provenance_fields(
            self.source_git_hash,
            self.git_dirty,
            self.library_versions,
            "ProvenanceRecord",
        )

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


@dataclass(frozen=True, slots=True)
class QuantizeRequest:
    """Validated CLI request parameters for INT8 quantization."""

    model_path: Path
    fragment_path: Path
    calib_dir: Path
    eval_dir: Path
    out_dir: Path
    max_map_drop: float = 0.02
    max_exact_match_drop: float = 0.03
    latency_warmup: int = 5
    latency_runs: int = 30

    def __post_init__(self) -> None:
        if not _is_finite_number(self.max_map_drop) or not (0.0 <= self.max_map_drop <= 1.0):
            raise ValueError(
                f"QuantizeRequest.max_map_drop must be in [0.0, 1.0], got {self.max_map_drop!r}"
            )
        if not _is_finite_number(self.max_exact_match_drop) or not (
            0.0 <= self.max_exact_match_drop <= 1.0
        ):
            raise ValueError(
                "QuantizeRequest.max_exact_match_drop must be in [0.0, 1.0], "
                f"got {self.max_exact_match_drop!r}"
            )
        if not _is_strict_int(self.latency_warmup) or self.latency_warmup < 0:
            raise ValueError(
                f"QuantizeRequest.latency_warmup must be >= 0, got {self.latency_warmup!r}"
            )
        if not _is_strict_int(self.latency_runs) or self.latency_runs < 1:
            raise ValueError(
                f"QuantizeRequest.latency_runs must be >= 1, got {self.latency_runs!r}"
            )


@dataclass(frozen=True, slots=True)
class ImageFileRecord:
    """Canonical image file metadata with raw-byte SHA-256."""

    rel_path: str
    abs_path: Path
    sha256: str
    size_bytes: int

    def __post_init__(self) -> None:
        _validate_non_empty_str(self.rel_path, "ImageFileRecord.rel_path")
        _validate_sha256(self.sha256, "ImageFileRecord.sha256")
        if not _is_strict_int(self.size_bytes) or self.size_bytes < 1:
            raise ValueError(
                f"ImageFileRecord.size_bytes must be an integer >= 1, got {self.size_bytes!r}"
            )


@dataclass(frozen=True, slots=True)
class DetectorBox:
    """Bounding box in original image pixel coordinates (xyxy)."""

    x1: float
    y1: float
    x2: float
    y2: float
    class_id: int = 0
    score: float | None = None

    def __post_init__(self) -> None:
        for name, val in (("x1", self.x1), ("y1", self.y1), ("x2", self.x2), ("y2", self.y2)):
            if not _is_finite_number(val):
                raise ValueError(f"DetectorBox.{name} must be finite, got {val!r}")
        if float(self.x2) <= float(self.x1):
            raise ValueError(f"DetectorBox.x2 ({self.x2}) must be > x1 ({self.x1})")
        if float(self.y2) <= float(self.y1):
            raise ValueError(f"DetectorBox.y2 ({self.y2}) must be > y1 ({self.y1})")
        if not _is_strict_int(self.class_id) or self.class_id < 0:
            raise ValueError(f"DetectorBox.class_id must be >= 0, got {self.class_id!r}")
        if self.score is not None and (
            not _is_finite_number(self.score) or not (0.0 <= float(self.score) <= 1.0)
        ):
            raise ValueError(f"DetectorBox.score must be in [0.0, 1.0], got {self.score!r}")


@dataclass(frozen=True, slots=True)
class DetectorEvalSample:
    """Single labeled evaluation sample for detector mAP@0.5."""

    image: ImageFileRecord
    boxes: tuple[DetectorBox, ...]


@dataclass(frozen=True, slots=True)
class OcrEvalSample:
    """Single labeled evaluation sample for plate OCR."""

    image: ImageFileRecord
    text: str

    def __post_init__(self) -> None:
        if not isinstance(self.text, str):
            raise ValueError(f"OcrEvalSample.text must be a str, got {type(self.text).__name__}")


@dataclass(frozen=True, slots=True)
class DatasetProvenance:
    """Verified disjoint calibration and held-out evaluation dataset records."""

    calib_images: tuple[ImageFileRecord, ...]
    eval_images: tuple[ImageFileRecord, ...]
    calibration_dataset_hash: str
    eval_dataset_hash: str
    overlap_count: int = 0

    def __post_init__(self) -> None:
        if not self.calib_images:
            raise ValueError("DatasetProvenance.calib_images must not be empty")
        if not self.eval_images:
            raise ValueError("DatasetProvenance.eval_images must not be empty")
        _validate_sha256(
            self.calibration_dataset_hash,
            "DatasetProvenance.calibration_dataset_hash",
        )
        _validate_sha256(self.eval_dataset_hash, "DatasetProvenance.eval_dataset_hash")
        if not _is_strict_int(self.overlap_count) or self.overlap_count != 0:
            raise ValueError(
                f"DatasetProvenance.overlap_count must be 0, got {self.overlap_count!r}"
            )


@dataclass(frozen=True, slots=True)
class QuantizationConfig:
    """Static QDQ quantization settings targeting ARM64 CPU ONNX Runtime."""

    op_types_to_quantize: tuple[str, ...]
    format: Literal["QDQ"] = "QDQ"
    per_channel: bool = True
    activation_type: QuantizationDType = "QInt8"
    weight_type: QuantizationDType = "QInt8"
    activation_symmetric: bool = False
    weight_symmetric: bool = True
    reduce_range: bool = False
    calibrate_method: CalibrateMethodName = "MinMax"

    def __post_init__(self) -> None:
        if self.format != "QDQ":
            raise ValueError(f"QuantizationConfig.format must be 'QDQ', got {self.format!r}")
        if self.activation_type not in ("QInt8", "QUInt8"):
            raise ValueError(
                f"QuantizationConfig.activation_type invalid: {self.activation_type!r}"
            )
        if self.weight_type not in ("QInt8", "QUInt8"):
            raise ValueError(f"QuantizationConfig.weight_type invalid: {self.weight_type!r}")
        if self.calibrate_method not in ("MinMax", "Entropy", "Percentile"):
            raise ValueError(
                f"QuantizationConfig.calibrate_method invalid: {self.calibrate_method!r}"
            )
        for flag_name, flag_val in (
            ("per_channel", self.per_channel),
            ("activation_symmetric", self.activation_symmetric),
            ("weight_symmetric", self.weight_symmetric),
            ("reduce_range", self.reduce_range),
        ):
            if not isinstance(flag_val, bool):
                raise ValueError(f"QuantizationConfig.{flag_name} must be a bool")
        if not self.op_types_to_quantize:
            raise ValueError("QuantizationConfig.op_types_to_quantize must not be empty")
        for idx, op_type in enumerate(self.op_types_to_quantize):
            _validate_non_empty_str(op_type, f"QuantizationConfig.op_types_to_quantize[{idx}]")

    def to_dict(self) -> dict[str, object]:
        """Serialize quantization configuration for accuracy-report.json."""
        return {
            "format": self.format,
            "per_channel": self.per_channel,
            "activation_type": self.activation_type,
            "weight_type": self.weight_type,
            "activation_symmetric": self.activation_symmetric,
            "weight_symmetric": self.weight_symmetric,
            "reduce_range": self.reduce_range,
            "calibrate_method": self.calibrate_method,
            "op_types_to_quantize": list(self.op_types_to_quantize),
        }


@dataclass(frozen=True, slots=True)
class QuantizedOnnxArtifact:
    """Validated INT8 ONNX model artifact and extracted graph I/O descriptors."""

    onnx_path: Path
    sha256: str
    size_bytes: int
    input_name: str
    input_shape: tuple[TensorDim, ...]
    input_dtype: TensorDType
    output_tensors: tuple[OutputTensorDescriptor, ...]

    def __post_init__(self) -> None:
        _validate_sha256(self.sha256, "QuantizedOnnxArtifact.sha256")
        if not _is_strict_int(self.size_bytes) or self.size_bytes < 1:
            raise ValueError(
                f"QuantizedOnnxArtifact.size_bytes must be >= 1, got {self.size_bytes!r}"
            )
        _validate_non_empty_str(self.input_name, "QuantizedOnnxArtifact.input_name")
        _validate_shape(self.input_shape, "QuantizedOnnxArtifact.input_shape")
        if self.input_dtype not in _VALID_DTYPES:
            raise ValueError(f"QuantizedOnnxArtifact.input_dtype invalid: {self.input_dtype!r}")
        if not self.output_tensors:
            raise ValueError("QuantizedOnnxArtifact.output_tensors must not be empty")


@dataclass(frozen=True, slots=True)
class DetectorAccuracyMetrics:
    """Detector accuracy metrics aligned with Contract A 0.1.0 detectorMetrics."""

    map_50: float

    def __post_init__(self) -> None:
        if not _is_finite_number(self.map_50) or not (0.0 <= float(self.map_50) <= 1.0):
            raise ValueError(
                f"DetectorAccuracyMetrics.map_50 must be in [0.0, 1.0], got {self.map_50!r}"
            )

    def to_dict(self) -> dict[str, float]:
        """Serialize to Contract A 0.1.0 detectorMetrics mapping."""
        return {"map_50": float(self.map_50)}


@dataclass(frozen=True, slots=True)
class OcrAccuracyMetrics:
    """OCR accuracy metrics aligned with Contract A 0.1.0 ocrMetrics."""

    plate_exact_match: float
    char_accuracy: float

    def __post_init__(self) -> None:
        if not _is_finite_number(self.plate_exact_match) or not (
            0.0 <= float(self.plate_exact_match) <= 1.0
        ):
            raise ValueError(
                "OcrAccuracyMetrics.plate_exact_match must be in [0.0, 1.0], "
                f"got {self.plate_exact_match!r}"
            )
        if not _is_finite_number(self.char_accuracy) or not (
            0.0 <= float(self.char_accuracy) <= 1.0
        ):
            raise ValueError(
                "OcrAccuracyMetrics.char_accuracy must be in [0.0, 1.0], "
                f"got {self.char_accuracy!r}"
            )

    def to_dict(self) -> dict[str, float]:
        """Serialize to Contract A 0.1.0 ocrMetrics mapping."""
        return {
            "plate_exact_match": float(self.plate_exact_match),
            "char_accuracy": float(self.char_accuracy),
        }


@dataclass(frozen=True, slots=True)
class LatencyStats:
    """Single-model host CPU ONNX Runtime inference latency statistics."""

    mean_ms: float
    median_ms: float
    p95_ms: float
    min_ms: float
    warmup_runs: int
    timed_runs: int
    host_arch: str
    provider: Literal["CPUExecutionProvider"] = "CPUExecutionProvider"
    intra_op_num_threads: int = 1

    def __post_init__(self) -> None:
        for name, val in (
            ("mean_ms", self.mean_ms),
            ("median_ms", self.median_ms),
            ("p95_ms", self.p95_ms),
            ("min_ms", self.min_ms),
        ):
            if not _is_finite_number(val) or float(val) < 0.0:
                raise ValueError(f"LatencyStats.{name} must be finite and >= 0.0, got {val!r}")
        if not _is_strict_int(self.warmup_runs) or self.warmup_runs < 0:
            raise ValueError(f"LatencyStats.warmup_runs must be >= 0, got {self.warmup_runs!r}")
        if not _is_strict_int(self.timed_runs) or self.timed_runs < 1:
            raise ValueError(f"LatencyStats.timed_runs must be >= 1, got {self.timed_runs!r}")
        _validate_non_empty_str(self.host_arch, "LatencyStats.host_arch")
        if self.provider != "CPUExecutionProvider":
            raise ValueError(
                f"LatencyStats.provider must be 'CPUExecutionProvider', got {self.provider!r}"
            )
        if not _is_strict_int(self.intra_op_num_threads) or self.intra_op_num_threads < 1:
            raise ValueError(
                f"LatencyStats.intra_op_num_threads must be >= 1, got {self.intra_op_num_threads!r}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize latency statistics mapping."""
        return {
            "mean_ms": float(self.mean_ms),
            "median_ms": float(self.median_ms),
            "p95_ms": float(self.p95_ms),
            "min_ms": float(self.min_ms),
            "warmup_runs": self.warmup_runs,
            "timed_runs": self.timed_runs,
            "host_arch": self.host_arch,
            "provider": self.provider,
            "intra_op_num_threads": self.intra_op_num_threads,
        }


@dataclass(frozen=True, slots=True)
class HostCpuLatencyComparison:
    """FP32 vs INT8 host CPU latency comparison."""

    fp32: LatencyStats
    int8: LatencyStats
    speedup_ratio: float

    def __post_init__(self) -> None:
        if not _is_finite_number(self.speedup_ratio) or float(self.speedup_ratio) <= 0.0:
            raise ValueError(
                f"HostCpuLatencyComparison.speedup_ratio must be > 0.0, got {self.speedup_ratio!r}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize host CPU latency comparison."""
        return {
            "fp32": self.fp32.to_dict(),
            "int8": self.int8.to_dict(),
            "speedup_ratio": float(self.speedup_ratio),
        }


@dataclass(frozen=True, slots=True)
class ModelSizeComparison:
    """FP32 vs INT8 ONNX file size comparison."""

    fp32_bytes: int
    int8_bytes: int
    size_ratio: float
    reduction_percent: float

    def __post_init__(self) -> None:
        if not _is_strict_int(self.fp32_bytes) or self.fp32_bytes < 1:
            raise ValueError(
                f"ModelSizeComparison.fp32_bytes must be >= 1, got {self.fp32_bytes!r}"
            )
        if not _is_strict_int(self.int8_bytes) or self.int8_bytes < 1:
            raise ValueError(
                f"ModelSizeComparison.int8_bytes must be >= 1, got {self.int8_bytes!r}"
            )
        if not _is_finite_number(self.size_ratio) or float(self.size_ratio) <= 0.0:
            raise ValueError(
                f"ModelSizeComparison.size_ratio must be > 0.0, got {self.size_ratio!r}"
            )
        if not _is_finite_number(self.reduction_percent):
            raise ValueError(
                "ModelSizeComparison.reduction_percent must be finite, "
                f"got {self.reduction_percent!r}"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize model size comparison."""
        return {
            "fp32_bytes": self.fp32_bytes,
            "int8_bytes": self.int8_bytes,
            "size_ratio": float(self.size_ratio),
            "reduction_percent": float(self.reduction_percent),
        }


@dataclass(frozen=True, slots=True)
class AccuracyGateResult:
    """FP32-vs-INT8 accuracy-drop gate outcome."""

    role: ModelRole
    metric_name: GateMetricName
    fp32_value: float
    int8_value: float
    observed_drop: float
    max_allowed_drop: float
    passed: bool

    def __post_init__(self) -> None:
        if self.role not in _VALID_ROLES:
            raise ValueError(f"AccuracyGateResult.role invalid: {self.role!r}")
        if self.metric_name not in ("map_50", "plate_exact_match"):
            raise ValueError(f"AccuracyGateResult.metric_name invalid: {self.metric_name!r}")
        for name, val in (
            ("fp32_value", self.fp32_value),
            ("int8_value", self.int8_value),
            ("max_allowed_drop", self.max_allowed_drop),
        ):
            if not _is_finite_number(val) or not (0.0 <= float(val) <= 1.0):
                raise ValueError(f"AccuracyGateResult.{name} must be in [0.0, 1.0], got {val!r}")
        if not _is_finite_number(self.observed_drop) or not (
            -1.0 <= float(self.observed_drop) <= 1.0
        ):
            raise ValueError(
                "AccuracyGateResult.observed_drop must be in [-1.0, 1.0], "
                f"got {self.observed_drop!r}"
            )
        if not isinstance(self.passed, bool):
            raise ValueError("AccuracyGateResult.passed must be a bool")

    def to_dict(self) -> dict[str, object]:
        """Serialize gate outcome."""
        return {
            "role": self.role,
            "metric_name": self.metric_name,
            "fp32_value": float(self.fp32_value),
            "int8_value": float(self.int8_value),
            "observed_drop": float(self.observed_drop),
            "max_allowed_drop": float(self.max_allowed_drop),
            "passed": self.passed,
        }


@dataclass(frozen=True, slots=True)
class AccuracyReport:
    """Complete FP32 vs INT8 accuracy, size, and host CPU latency report."""

    contract_version: str
    role: ModelRole
    fp32_model_sha256: str
    int8_model_sha256: str
    calibration_dataset_hash: str
    eval_dataset_hash: str
    quantization_config: QuantizationConfig
    fp32_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics
    int8_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics
    metric_deltas: dict[str, float]
    gate: AccuracyGateResult
    releasable: bool
    model_size: ModelSizeComparison
    host_cpu_latency: HostCpuLatencyComparison

    def __post_init__(self) -> None:
        if self.contract_version != "0.1.0":
            raise ValueError(
                f"AccuracyReport.contract_version must be '0.1.0', got {self.contract_version!r}"
            )
        if self.role not in _VALID_ROLES:
            raise ValueError(f"AccuracyReport.role invalid: {self.role!r}")
        _validate_sha256(self.fp32_model_sha256, "AccuracyReport.fp32_model_sha256")
        _validate_sha256(self.int8_model_sha256, "AccuracyReport.int8_model_sha256")
        _validate_sha256(
            self.calibration_dataset_hash,
            "AccuracyReport.calibration_dataset_hash",
        )
        _validate_sha256(self.eval_dataset_hash, "AccuracyReport.eval_dataset_hash")
        if self.gate.role != self.role:
            raise ValueError("AccuracyReport.gate.role must match AccuracyReport.role")
        if not isinstance(self.releasable, bool) or self.releasable != self.gate.passed:
            raise ValueError("AccuracyReport.releasable must equal gate.passed")
        if self.role == "detector" and (
            not isinstance(self.fp32_metrics, DetectorAccuracyMetrics)
            or not isinstance(self.int8_metrics, DetectorAccuracyMetrics)
            or set(self.metric_deltas.keys()) != {"map_50_drop"}
        ):
            raise ValueError(
                "Detector AccuracyReport requires DetectorAccuracyMetrics and {'map_50_drop'}"
            )
        if self.role == "ocr" and (
            not isinstance(self.fp32_metrics, OcrAccuracyMetrics)
            or not isinstance(self.int8_metrics, OcrAccuracyMetrics)
            or set(self.metric_deltas.keys()) != {"plate_exact_match_drop", "char_accuracy_drop"}
        ):
            raise ValueError(
                "OCR AccuracyReport requires OcrAccuracyMetrics and "
                "{'plate_exact_match_drop', 'char_accuracy_drop'}"
            )
        for key, delta in self.metric_deltas.items():
            if not _is_finite_number(delta) or not (-1.0 <= float(delta) <= 1.0):
                raise ValueError(
                    f"AccuracyReport.metric_deltas[{key!r}] must be in [-1.0, 1.0], got {delta!r}"
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize to accuracy-report.schema.json payload."""
        return {
            "contract_version": self.contract_version,
            "role": self.role,
            "fp32_model_sha256": self.fp32_model_sha256,
            "int8_model_sha256": self.int8_model_sha256,
            "calibration_dataset_hash": self.calibration_dataset_hash,
            "eval_dataset_hash": self.eval_dataset_hash,
            "quantization_config": self.quantization_config.to_dict(),
            "fp32_metrics": self.fp32_metrics.to_dict(),
            "int8_metrics": self.int8_metrics.to_dict(),
            "metric_deltas": {k: float(v) for k, v in sorted(self.metric_deltas.items())},
            "gate": self.gate.to_dict(),
            "releasable": self.releasable,
            "model_size": self.model_size.to_dict(),
            "host_cpu_latency": self.host_cpu_latency.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class QuantizeProvenanceRecord:
    """Deterministic quantization input provenance metadata."""

    fp32_model_sha256: str
    source_git_hash: str | None
    git_dirty: bool | None
    library_versions: dict[str, str]

    def __post_init__(self) -> None:
        _validate_sha256(
            self.fp32_model_sha256,
            "QuantizeProvenanceRecord.fp32_model_sha256",
        )
        _validate_provenance_fields(
            self.source_git_hash,
            self.git_dirty,
            self.library_versions,
            "QuantizeProvenanceRecord",
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize quantization provenance record."""
        return {
            "fp32_model_sha256": self.fp32_model_sha256,
            "source_git_hash": self.source_git_hash,
            "git_dirty": self.git_dirty,
            "library_versions": dict(sorted(self.library_versions.items())),
        }


@dataclass(frozen=True, slots=True)
class Int8ManifestFragment:
    """Releasable manifest.int8.fragment.json payload aligned with Contract A 0.1.0."""

    contract_version: str
    source_git_hash: str | None
    model: ModelEntry
    eval_dataset_hash: str
    fp32_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics
    int8_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics
    gate: AccuracyGateResult
    releasable: bool
    provenance: QuantizeProvenanceRecord

    def __post_init__(self) -> None:
        if self.contract_version != "0.1.0":
            raise ValueError(
                f"Int8ManifestFragment.contract_version must be '0.1.0', "
                f"got {self.contract_version!r}"
            )
        if self.source_git_hash != self.provenance.source_git_hash:
            raise ValueError(
                "Int8ManifestFragment.source_git_hash must match provenance.source_git_hash"
            )
        if self.model.precision != "int8":
            raise ValueError("Int8ManifestFragment.model must have precision='int8'")
        _validate_sha256(self.eval_dataset_hash, "Int8ManifestFragment.eval_dataset_hash")
        if self.gate.role != self.model.role:
            raise ValueError("Int8ManifestFragment.gate.role must match model.role")
        if not self.gate.passed or self.releasable is not True:
            raise ValueError(
                "Int8ManifestFragment requires a passing AccuracyGateResult and releasable=True"
            )
        if self.model.role == "detector" and (
            not isinstance(self.fp32_metrics, DetectorAccuracyMetrics)
            or not isinstance(self.int8_metrics, DetectorAccuracyMetrics)
        ):
            raise ValueError("Detector Int8ManifestFragment requires DetectorAccuracyMetrics")
        if self.model.role == "ocr" and (
            not isinstance(self.fp32_metrics, OcrAccuracyMetrics)
            or not isinstance(self.int8_metrics, OcrAccuracyMetrics)
        ):
            raise ValueError("OCR Int8ManifestFragment requires OcrAccuracyMetrics")

    def to_dict(self) -> dict[str, object]:
        """Serialize to int8-manifest-fragment.schema.json payload."""
        return {
            "contract_version": self.contract_version,
            "source_git_hash": self.source_git_hash,
            "model": self.model.to_dict(),
            "eval_dataset_hash": self.eval_dataset_hash,
            "metrics": {
                "fp32": self.fp32_metrics.to_dict(),
                "int8": self.int8_metrics.to_dict(),
            },
            "gate": self.gate.to_dict(),
            "releasable": self.releasable,
            "provenance": self.provenance.to_dict(),
        }


def _validate_package_name(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _PACKAGE_NAME_RE.match(value) is None:
        raise ValueError(f"{field_name} must match ^[a-z0-9][a-z0-9._-]{{0,63}}$, got {value!r}")


def _validate_semver(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _SEMVER_RE.match(value) is None:
        raise ValueError(f"{field_name} must be valid semver, got {value!r}")


def _validate_utc_timestamp(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _UTC_TIMESTAMP_RE.match(value) is None:
        raise ValueError(f"{field_name} must be ISO-8601 UTC (...Z), got {value!r}")


def _validate_git_hash(value: str, field_name: str) -> None:
    if not isinstance(value, str) or _GIT_HASH_RE.match(value) is None:
        raise ValueError(f"{field_name} must match ^[0-9a-f]{{7,40}}$, got {value!r}")


@dataclass(frozen=True, slots=True)
class RoleMetricsBundle:
    """Validated FP32 (and optional INT8) metrics for a single model role."""

    fp32: DetectorAccuracyMetrics | OcrAccuracyMetrics
    int8: DetectorAccuracyMetrics | OcrAccuracyMetrics | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.fp32, DetectorAccuracyMetrics | OcrAccuracyMetrics):
            raise ValueError(
                "RoleMetricsBundle.fp32 must be DetectorAccuracyMetrics or OcrAccuracyMetrics"
            )
        if self.int8 is not None and type(self.int8) is not type(self.fp32):
            raise ValueError(
                f"RoleMetricsBundle.int8 ({type(self.int8).__name__}) "
                f"must match fp32 type ({type(self.fp32).__name__})"
            )

    def to_dict(self) -> dict[str, object]:
        """Serialize role metrics bundle to Contract A 0.1.0 mapping."""
        payload: dict[str, object] = {"fp32": self.fp32.to_dict()}
        if self.int8 is not None:
            payload["int8"] = self.int8.to_dict()
        return payload


@dataclass(frozen=True, slots=True)
class PackageMetrics:
    """Top-level Contract A 0.1.0 manifest.json metrics section."""

    eval_dataset_hash: str
    detector: RoleMetricsBundle
    ocr: RoleMetricsBundle

    def __post_init__(self) -> None:
        _validate_sha256(self.eval_dataset_hash, "PackageMetrics.eval_dataset_hash")
        if not isinstance(self.detector.fp32, DetectorAccuracyMetrics):
            raise ValueError("PackageMetrics.detector must hold DetectorAccuracyMetrics")
        if not isinstance(self.ocr.fp32, OcrAccuracyMetrics):
            raise ValueError("PackageMetrics.ocr must hold OcrAccuracyMetrics")

    def to_dict(self) -> dict[str, object]:
        """Serialize to Contract A 0.1.0 metrics mapping."""
        return {
            "eval_dataset_hash": self.eval_dataset_hash,
            "detector": self.detector.to_dict(),
            "ocr": self.ocr.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class PackageManifest:
    """Top-level Contract A 0.1.0 model package manifest."""

    contract_version: str
    package_name: str
    package_version: str
    created_utc: str
    source_git_hash: str
    models: tuple[ModelEntry, ...]
    metrics: PackageMetrics

    def __post_init__(self) -> None:
        if self.contract_version != "0.1.0":
            raise ValueError(
                f"PackageManifest.contract_version must be '0.1.0', got {self.contract_version!r}"
            )
        _validate_package_name(self.package_name, "PackageManifest.package_name")
        _validate_semver(self.package_version, "PackageManifest.package_version")
        _validate_utc_timestamp(self.created_utc, "PackageManifest.created_utc")
        _validate_git_hash(self.source_git_hash, "PackageManifest.source_git_hash")
        if not self.models:
            raise ValueError("PackageManifest.models must contain at least one model")

        seen_pairs: set[tuple[str, str]] = set()
        roles_present: set[str] = set()
        int8_roles: set[str] = set()
        for entry in self.models:
            pair = (entry.role, entry.precision)
            if pair in seen_pairs:
                raise ValueError(
                    f"PackageManifest.models contains duplicate (role={entry.role!r}, "
                    f"precision={entry.precision!r})"
                )
            seen_pairs.add(pair)
            roles_present.add(entry.role)
            if entry.precision == "int8":
                int8_roles.add(entry.role)

        for required_role in ("detector", "ocr"):
            if required_role not in roles_present:
                raise ValueError(
                    f"PackageManifest.models is missing required role {required_role!r}"
                )

        if ("detector" in int8_roles) != (self.metrics.detector.int8 is not None):
            raise ValueError(
                "PackageManifest.metrics.detector.int8 must be present "
                "iff an int8 detector is packaged"
            )
        if ("ocr" in int8_roles) != (self.metrics.ocr.int8 is not None):
            raise ValueError(
                "PackageManifest.metrics.ocr.int8 must be present iff an int8 ocr model is packaged"
            )

    def to_deterministic_dict(self) -> dict[str, object]:
        """Serialize Contract A 0.1.0 manifest excluding created_utc for determinism checks."""
        return {
            "contract_version": self.contract_version,
            "package_name": self.package_name,
            "package_version": self.package_version,
            "source_git_hash": self.source_git_hash,
            "models": [entry.to_dict() for entry in self.models],
            "metrics": self.metrics.to_dict(),
        }

    def to_dict(self) -> dict[str, object]:
        """Serialize complete Contract A 0.1.0 manifest.json payload."""
        payload = self.to_deterministic_dict()
        payload["created_utc"] = self.created_utc
        return payload


@dataclass(frozen=True, slots=True)
class PackageRequest:
    """Validated CLI request parameters for `edgealpr-export package`."""

    package_name: str
    package_version: str
    out_dir: Path
    detector_fp32: Path | None = None
    detector_fp32_fragment: Path | None = None
    detector_int8: Path | None = None
    detector_int8_fragment: Path | None = None
    detector_report: Path | None = None
    ocr_fp32: Path | None = None
    ocr_fp32_fragment: Path | None = None
    ocr_int8: Path | None = None
    ocr_int8_fragment: Path | None = None
    ocr_report: Path | None = None
    charset_path: Path | None = None
    source_git_hash: str | None = None
    schema_path: Path | None = None
    created_utc: str | None = None

    def __post_init__(self) -> None:
        _validate_package_name(self.package_name, "PackageRequest.package_name")
        _validate_semver(self.package_version, "PackageRequest.package_version")
        if self.detector_fp32 is None and self.detector_int8 is None:
            raise ValueError(
                "PackageRequest requires at least one detector model "
                "(--detector-fp32 or --detector-int8)"
            )
        if self.ocr_fp32 is None and self.ocr_int8 is None:
            raise ValueError(
                "PackageRequest requires at least one OCR model (--ocr-fp32 or --ocr-int8)"
            )
        if self.source_git_hash is not None:
            _validate_git_hash(self.source_git_hash, "PackageRequest.source_git_hash")
        if self.created_utc is not None:
            _validate_utc_timestamp(self.created_utc, "PackageRequest.created_utc")


@dataclass(frozen=True, slots=True)
class ValidationIssue:
    """Single actionable validation defect detected inside a model package."""

    category: ValidationCategory
    path: str
    message: str

    def __post_init__(self) -> None:
        if self.category not in _VALID_VALIDATION_CATEGORIES:
            raise ValueError(f"ValidationIssue.category invalid: {self.category!r}")
        _validate_non_empty_str(self.path, "ValidationIssue.path")
        _validate_non_empty_str(self.message, "ValidationIssue.message")

    def format_line(self) -> str:
        """Format issue as a concise, single-line diagnostic."""
        return f"INVALID [{self.category}] {self.path}: {self.message}"


@dataclass(frozen=True, slots=True)
class ValidationReport:
    """Structured outcome of validating a Contract A 0.1.0 model package."""

    package_dir: Path
    valid: bool
    package_name: str | None = None
    package_version: str | None = None
    model_count: int = 0
    golden_case_count: int = 0
    issues: tuple[ValidationIssue, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.valid, bool):
            raise ValueError("ValidationReport.valid must be a bool")
        if self.valid != (len(self.issues) == 0):
            raise ValueError("ValidationReport.valid must be True iff issues is empty")
        if not _is_strict_int(self.model_count) or self.model_count < 0:
            raise ValueError(f"ValidationReport.model_count must be >= 0, got {self.model_count!r}")
        if not _is_strict_int(self.golden_case_count) or self.golden_case_count < 0:
            raise ValueError(
                f"ValidationReport.golden_case_count must be >= 0, got {self.golden_case_count!r}"
            )


@dataclass(frozen=True, slots=True)
class PrecisionTolerance:
    """Numerical tolerance (atol, rtol) for a precision tier in golden/suite.json."""

    atol: float
    rtol: float

    def __post_init__(self) -> None:
        if not _is_finite_number(self.atol) or float(self.atol) < 0.0:
            raise ValueError(
                f"PrecisionTolerance.atol must be finite and >= 0.0, got {self.atol!r}"
            )
        if not _is_finite_number(self.rtol) or float(self.rtol) < 0.0:
            raise ValueError(
                f"PrecisionTolerance.rtol must be finite and >= 0.0, got {self.rtol!r}"
            )

    def to_dict(self) -> dict[str, float]:
        """Serialize tolerance mapping."""
        return {"atol": float(self.atol), "rtol": float(self.rtol)}


@dataclass(frozen=True, slots=True)
class GoldenCase:
    """Single golden test case pairing a role/precision with .npy tensor paths."""

    id: str
    role: ModelRole
    precision: Precision
    input: str
    outputs: tuple[str, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or _GOLDEN_ID_RE.match(self.id) is None:
            raise ValueError(f"GoldenCase.id must match ^[A-Za-z0-9._-]+$, got {self.id!r}")
        if self.role not in _VALID_ROLES:
            raise ValueError(f"GoldenCase.role invalid: {self.role!r}")
        if self.precision not in ("fp32", "int8"):
            raise ValueError(f"GoldenCase.precision invalid: {self.precision!r}")
        if not isinstance(self.input, str) or _RELATIVE_NPY_FILE_RE.match(self.input) is None:
            raise ValueError(
                f"GoldenCase.input must be a safe relative .npy path, got {self.input!r}"
            )
        if not self.outputs:
            raise ValueError("GoldenCase.outputs must contain at least one output path")
        for idx, out_rel in enumerate(self.outputs):
            if not isinstance(out_rel, str) or _RELATIVE_NPY_FILE_RE.match(out_rel) is None:
                raise ValueError(
                    f"GoldenCase.outputs[{idx}] must be a safe relative .npy path, got {out_rel!r}"
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize golden case mapping."""
        return {
            "id": self.id,
            "role": self.role,
            "precision": self.precision,
            "input": self.input,
            "outputs": list(self.outputs),
        }


@dataclass(frozen=True, slots=True)
class GoldenSuite:
    """Golden test suite descriptor matching golden/suite.json."""

    contract_version: str
    tolerances: dict[Precision, PrecisionTolerance]
    cases: tuple[GoldenCase, ...]

    def __post_init__(self) -> None:
        if self.contract_version != "0.1.0":
            raise ValueError(
                f"GoldenSuite.contract_version must be '0.1.0', got {self.contract_version!r}"
            )
        if "fp32" not in self.tolerances:
            raise ValueError("GoldenSuite.tolerances must include 'fp32'")
        for key in self.tolerances:
            if key not in ("fp32", "int8"):
                raise ValueError(f"GoldenSuite.tolerances has invalid key {key!r}")
        if not self.cases:
            raise ValueError("GoldenSuite.cases must contain at least one case")
        seen_ids: set[str] = set()
        for case in self.cases:
            if case.id in seen_ids:
                raise ValueError(f"GoldenSuite.cases contains duplicate id {case.id!r}")
            seen_ids.add(case.id)
            if case.precision not in self.tolerances:
                raise ValueError(
                    f"GoldenSuite.cases[{case.id!r}] uses precision {case.precision!r} "
                    "which is missing from tolerances"
                )

    def to_dict(self) -> dict[str, object]:
        """Serialize golden/suite.json payload."""
        ordered_tolerances: dict[str, dict[str, float]] = {}
        for prec in ("fp32", "int8"):
            if prec in self.tolerances:
                ordered_tolerances[prec] = self.tolerances[prec].to_dict()
        return {
            "contract_version": self.contract_version,
            "tolerances": ordered_tolerances,
            "cases": [case.to_dict() for case in self.cases],
        }


@dataclass(frozen=True, slots=True)
class GoldenRequest:
    """Validated CLI request parameters for `edgealpr-export golden`."""

    out_dir: Path
    package_name: str = "edgealpr-golden-fixture"
    package_version: str = "0.1.0"
    source_git_hash: str | None = None
    include_int8: bool = True
    schema_path: Path | None = None
    created_utc: str | None = None

    def __post_init__(self) -> None:
        _validate_package_name(self.package_name, "GoldenRequest.package_name")
        _validate_semver(self.package_version, "GoldenRequest.package_version")
        if not isinstance(self.include_int8, bool):
            raise ValueError("GoldenRequest.include_int8 must be a bool")
        if self.source_git_hash is not None:
            _validate_git_hash(self.source_git_hash, "GoldenRequest.source_git_hash")
        if self.created_utc is not None:
            _validate_utc_timestamp(self.created_utc, "GoldenRequest.created_utc")

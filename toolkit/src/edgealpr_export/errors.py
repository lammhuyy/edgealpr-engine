"""Typed exception hierarchy and CLI exit-code mapping for edgealpr_export."""

from __future__ import annotations

from typing import ClassVar


class ExportError(Exception):
    """Base domain error for all edgealpr-export failures."""

    exit_code: ClassVar[int] = 1


class InputValidationError(ExportError):
    """Raised when CLI arguments, paths, or tolerances fail pre-export validation."""

    exit_code: ClassVar[int] = 2


class CheckpointError(ExportError):
    """Raised when weights are empty, corrupted, unsupported, or role-mismatched."""

    exit_code: ClassVar[int] = 1


class MetadataError(ExportError):
    """Raised when required tensor spec or sidecar metadata is missing or invalid."""

    exit_code: ClassVar[int] = 1


class OnnxExportError(ExportError):
    """Raised when PyTorch-to-ONNX export or ONNX graph checking fails."""

    exit_code: ClassVar[int] = 1


class ParityError(ExportError):
    """Raised when PyTorch-vs-ONNX Runtime numerical parity verification fails."""

    exit_code: ClassVar[int] = 1


class ManifestValidationError(ExportError):
    """Raised when draft manifest fragment schema or semantic checks fail."""

    exit_code: ClassVar[int] = 1


class DatasetOverlapError(ExportError):
    """Raised when calibration and evaluation datasets share one or more file hashes."""

    exit_code: ClassVar[int] = 3


class AccuracyGateError(ExportError):
    """Raised when INT8 accuracy drop exceeds the configured maximum allowed drop."""

    exit_code: ClassVar[int] = 4


class QuantizationError(ExportError):
    """Raised when FP32-to-INT8 quantization or quantized ONNX validation fails."""

    exit_code: ClassVar[int] = 1


class EvaluationError(ExportError):
    """Raised when held-out evaluation or latency benchmarking fails."""

    exit_code: ClassVar[int] = 1


class PackageValidationError(ExportError):
    """Raised when model package schema, semantic, checksum, or ONNX checks fail."""

    exit_code: ClassVar[int] = 1


class GoldenGenerationError(ExportError):
    """Raised when golden test fixture generation fails."""

    exit_code: ClassVar[int] = 1

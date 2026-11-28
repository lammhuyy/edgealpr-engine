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

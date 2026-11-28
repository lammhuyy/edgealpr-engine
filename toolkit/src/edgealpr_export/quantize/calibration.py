"""Deterministic ONNX Runtime calibration data reader using Contract A preprocessing."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from onnxruntime.quantization import CalibrationDataReader
from PIL import Image, UnidentifiedImageError

from edgealpr_export.errors import QuantizationError
from edgealpr_export.parity.preprocess import preprocess_image
from edgealpr_export.types import ImageFileRecord, InputTensorSpec


class ImageCalibrationDataReader(CalibrationDataReader):  # type: ignore[misc]  # onnxruntime lacks type stubs
    """Deterministic CalibrationDataReader iterating canonicalized calibration images."""

    def __init__(
        self,
        images: Sequence[ImageFileRecord],
        input_spec: InputTensorSpec,
    ) -> None:
        super().__init__()
        if not images:
            raise QuantizationError("Calibration image list must not be empty.")
        self._images: tuple[ImageFileRecord, ...] = tuple(
            sorted(images, key=lambda rec: (rec.sha256, rec.rel_path))
        )
        self._input_spec = input_spec
        self._index = 0

    def __len__(self) -> int:
        return len(self._images)

    def rewind(self) -> None:
        """Reset iteration cursor back to the first canonical calibration image."""
        self._index = 0

    def get_next(self) -> dict[str, npt.NDArray[np.float32]] | None:
        """Return next preprocessed input tensor dictionary or None when exhausted."""
        if self._index >= len(self._images):
            return None

        record = self._images[self._index]
        self._index += 1

        try:
            with Image.open(record.abs_path) as img:
                img.load()
                tensor = preprocess_image(img, self._input_spec)
        except (OSError, UnidentifiedImageError, ValueError) as exc:
            raise QuantizationError(
                f"Failed to load calibration image {record.rel_path!r} ({record.abs_path}): {exc}"
            ) from exc

        if not bool(np.isfinite(tensor).all()):
            raise QuantizationError(
                f"Preprocessed calibration tensor contains non-finite values for "
                f"{record.rel_path!r}."
            )

        return {self._input_spec.tensor_name: tensor}

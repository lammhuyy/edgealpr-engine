"""Configurable FP32-vs-INT8 accuracy-drop gate evaluation."""

from __future__ import annotations

from decimal import Decimal

from edgealpr_export.errors import EvaluationError
from edgealpr_export.types import (
    AccuracyGateResult,
    DetectorAccuracyMetrics,
    ModelRole,
    OcrAccuracyMetrics,
)


def evaluate_accuracy_gate(
    *,
    role: ModelRole,
    fp32_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics,
    int8_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics,
    max_map_drop: float = 0.02,
    max_exact_match_drop: float = 0.03,
) -> AccuracyGateResult:
    """Evaluate accuracy drop against the configured role-specific gate threshold."""
    if role == "detector":
        if not isinstance(fp32_metrics, DetectorAccuracyMetrics) or not isinstance(
            int8_metrics, DetectorAccuracyMetrics
        ):
            raise EvaluationError("Detector accuracy gate requires DetectorAccuracyMetrics.")
        fp32_val = float(fp32_metrics.map_50)
        int8_val = float(int8_metrics.map_50)
        observed_drop = float(Decimal(str(fp32_val)) - Decimal(str(int8_val)))
        return AccuracyGateResult(
            role="detector",
            metric_name="map_50",
            fp32_value=fp32_val,
            int8_value=int8_val,
            observed_drop=observed_drop,
            max_allowed_drop=float(max_map_drop),
            passed=observed_drop <= float(max_map_drop),
        )

    if not isinstance(fp32_metrics, OcrAccuracyMetrics) or not isinstance(
        int8_metrics, OcrAccuracyMetrics
    ):
        raise EvaluationError("OCR accuracy gate requires OcrAccuracyMetrics.")
    fp32_val = float(fp32_metrics.plate_exact_match)
    int8_val = float(int8_metrics.plate_exact_match)
    observed_drop = float(Decimal(str(fp32_val)) - Decimal(str(int8_val)))
    return AccuracyGateResult(
        role="ocr",
        metric_name="plate_exact_match",
        fp32_value=fp32_val,
        int8_value=int8_val,
        observed_drop=observed_drop,
        max_allowed_drop=float(max_exact_match_drop),
        passed=observed_drop <= float(max_exact_match_drop),
    )

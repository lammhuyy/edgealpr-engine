"""Comparison report builder, size comparison, schema validation, and CLI summary."""

from __future__ import annotations

import json
from decimal import Decimal
from pathlib import Path

from edgealpr_export.manifest_fragment.validator import validate_accuracy_report
from edgealpr_export.types import (
    AccuracyGateResult,
    AccuracyReport,
    DetectorAccuracyMetrics,
    HostCpuLatencyComparison,
    ModelRole,
    ModelSizeComparison,
    OcrAccuracyMetrics,
    QuantizationConfig,
)


def compute_model_size_comparison(fp32_path: Path, int8_path: Path) -> ModelSizeComparison:
    """Compute byte-size ratio and relative reduction percent between FP32 and INT8 ONNX."""
    fp32_bytes = fp32_path.stat().st_size
    int8_bytes = int8_path.stat().st_size
    size_ratio = float(int8_bytes) / float(fp32_bytes)
    reduction_percent = ((float(fp32_bytes) - float(int8_bytes)) / float(fp32_bytes)) * 100.0
    return ModelSizeComparison(
        fp32_bytes=fp32_bytes,
        int8_bytes=int8_bytes,
        size_ratio=size_ratio,
        reduction_percent=reduction_percent,
    )


def build_accuracy_report(
    *,
    role: ModelRole,
    fp32_model_sha256: str,
    int8_model_sha256: str,
    calibration_dataset_hash: str,
    eval_dataset_hash: str,
    quantization_config: QuantizationConfig,
    fp32_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics,
    int8_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics,
    gate: AccuracyGateResult,
    model_size: ModelSizeComparison,
    host_cpu_latency: HostCpuLatencyComparison,
) -> AccuracyReport:
    """Assemble and schema-validate an FP32-vs-INT8 AccuracyReport."""
    if role == "detector":
        assert isinstance(fp32_metrics, DetectorAccuracyMetrics)
        assert isinstance(int8_metrics, DetectorAccuracyMetrics)
        deltas = {
            "map_50_drop": float(
                Decimal(str(fp32_metrics.map_50)) - Decimal(str(int8_metrics.map_50))
            )
        }
    else:
        assert isinstance(fp32_metrics, OcrAccuracyMetrics)
        assert isinstance(int8_metrics, OcrAccuracyMetrics)
        deltas = {
            "plate_exact_match_drop": float(
                Decimal(str(fp32_metrics.plate_exact_match))
                - Decimal(str(int8_metrics.plate_exact_match))
            ),
            "char_accuracy_drop": float(
                Decimal(str(fp32_metrics.char_accuracy)) - Decimal(str(int8_metrics.char_accuracy))
            ),
        }

    report = AccuracyReport(
        contract_version="0.1.0",
        role=role,
        fp32_model_sha256=fp32_model_sha256,
        int8_model_sha256=int8_model_sha256,
        calibration_dataset_hash=calibration_dataset_hash,
        eval_dataset_hash=eval_dataset_hash,
        quantization_config=quantization_config,
        fp32_metrics=fp32_metrics,
        int8_metrics=int8_metrics,
        metric_deltas=deltas,
        gate=gate,
        releasable=gate.passed,
        model_size=model_size,
        host_cpu_latency=host_cpu_latency,
    )
    validate_accuracy_report(report.to_dict())
    return report


def serialize_accuracy_report(report: AccuracyReport) -> str:
    """Serialize AccuracyReport deterministically with sorted keys and LF ending."""
    return json.dumps(report.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_accuracy_report(report: AccuracyReport, path: Path) -> None:
    """Write schema-validated UTF-8 accuracy-report.json."""
    payload = report.to_dict()
    validate_accuracy_report(payload)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(serialize_accuracy_report(report))


def format_report_summary(
    report: AccuracyReport,
    *,
    int8_model_path: Path | None = None,
) -> str:
    """Format a concise human-readable summary of accuracy, size, latency, and gate status."""
    gate = report.gate
    status = "PASS" if gate.passed else "FAIL"
    comparator = "<=" if gate.passed else ">"
    path_segment = f" to {int8_model_path}" if int8_model_path is not None else ""
    return (
        f"Quantized {report.role} INT8 ONNX{path_segment} "
        f"(sha256={report.int8_model_sha256[:12]}..., "
        f"calib_hash={report.calibration_dataset_hash[:12]}..., "
        f"eval_hash={report.eval_dataset_hash[:12]}..., "
        f"gate={status} {gate.metric_name}: "
        f"fp32={gate.fp32_value:.4f} int8={gate.int8_value:.4f} "
        f"drop={gate.observed_drop:.4f}{comparator}max={gate.max_allowed_drop:.4f}, "
        f"size={report.model_size.fp32_bytes}->{report.model_size.int8_bytes}B "
        f"({report.model_size.reduction_percent:.1f}%), "
        f"host_cpu_speedup={report.host_cpu_latency.speedup_ratio:.2f}x, "
        f"releasable={report.releasable})"
    )

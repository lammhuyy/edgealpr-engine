"""Unit tests for accuracy gate, comparison report, schema checks, and NaN/Inf rejection."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from edgealpr_export.errors import EvaluationError
from edgealpr_export.evaluate.runner import evaluate_model
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.quantize.datasets import load_and_validate_datasets
from edgealpr_export.report.gate import evaluate_accuracy_gate
from edgealpr_export.report.generator import (
    build_accuracy_report,
    compute_model_size_comparison,
    format_report_summary,
    write_accuracy_report,
)
from edgealpr_export.types import (
    DetectorAccuracyMetrics,
    DetectorOutputSemantics,
    DetectorOutputSpec,
    DetectorPostprocessSpec,
    HostCpuLatencyComparison,
    InputTensorSpec,
    LatencyStats,
    LetterboxResizePolicy,
    ModelEntry,
    OcrAccuracyMetrics,
    OutputTensorDescriptor,
    QuantizationConfig,
    ScaleNormalization,
)


def test_accuracy_gate_inclusive_boundary_improvement_and_fail() -> None:
    """Gate passes on exact boundary and INT8 improvement, fails when drop exceeds limit."""
    # Exact boundary: 0.90 -> 0.88 (drop == 0.02 <= 0.02) -> PASS
    exact = evaluate_accuracy_gate(
        role="detector",
        fp32_metrics=DetectorAccuracyMetrics(map_50=0.90),
        int8_metrics=DetectorAccuracyMetrics(map_50=0.88),
        max_map_drop=0.02,
    )
    assert exact.passed is True
    assert exact.observed_drop == pytest.approx(0.02)

    # INT8 improvement: 0.80 -> 0.83 (drop == -0.03 <= 0.03) -> PASS
    improved = evaluate_accuracy_gate(
        role="ocr",
        fp32_metrics=OcrAccuracyMetrics(plate_exact_match=0.80, char_accuracy=0.90),
        int8_metrics=OcrAccuracyMetrics(plate_exact_match=0.83, char_accuracy=0.92),
        max_exact_match_drop=0.03,
    )
    assert improved.passed is True
    assert improved.observed_drop < 0.0

    # Failure: 0.90 -> 0.86 (drop == 0.04 > 0.03) -> FAIL
    failed = evaluate_accuracy_gate(
        role="ocr",
        fp32_metrics=OcrAccuracyMetrics(plate_exact_match=0.90, char_accuracy=0.95),
        int8_metrics=OcrAccuracyMetrics(plate_exact_match=0.86, char_accuracy=0.91),
        max_exact_match_drop=0.03,
    )
    assert failed.passed is False
    assert failed.observed_drop == pytest.approx(0.04)


def test_build_and_write_accuracy_report_for_pass_and_fail(tmp_path: Path) -> None:
    """AccuracyReport serializes cleanly and validates for both releasable True and False."""
    fp32_path = tmp_path / "model.onnx"
    int8_path = tmp_path / "model.int8.onnx"
    fp32_path.write_bytes(b"0" * 1000)
    int8_path.write_bytes(b"1" * 400)

    size_cmp = compute_model_size_comparison(fp32_path, int8_path)
    assert size_cmp.fp32_bytes == 1000
    assert size_cmp.int8_bytes == 400
    assert size_cmp.size_ratio == pytest.approx(0.4)
    assert size_cmp.reduction_percent == pytest.approx(60.0)

    latency = HostCpuLatencyComparison(
        fp32=LatencyStats(
            mean_ms=10.0,
            median_ms=10.0,
            p95_ms=11.0,
            min_ms=9.5,
            warmup_runs=2,
            timed_runs=10,
            host_arch="x86_64",
        ),
        int8=LatencyStats(
            mean_ms=5.0,
            median_ms=5.0,
            p95_ms=5.5,
            min_ms=4.8,
            warmup_runs=2,
            timed_runs=10,
            host_arch="x86_64",
        ),
        speedup_ratio=2.0,
    )
    gate = evaluate_accuracy_gate(
        role="detector",
        fp32_metrics=DetectorAccuracyMetrics(map_50=0.92),
        int8_metrics=DetectorAccuracyMetrics(map_50=0.85),
        max_map_drop=0.02,
    )
    assert gate.passed is False

    report = build_accuracy_report(
        role="detector",
        fp32_model_sha256="a" * 64,
        int8_model_sha256="b" * 64,
        calibration_dataset_hash="c" * 64,
        eval_dataset_hash="d" * 64,
        quantization_config=QuantizationConfig(op_types_to_quantize=("Conv", "Relu")),
        fp32_metrics=DetectorAccuracyMetrics(map_50=0.92),
        int8_metrics=DetectorAccuracyMetrics(map_50=0.85),
        gate=gate,
        model_size=size_cmp,
        host_cpu_latency=latency,
    )
    assert report.releasable is False
    fail_summary = format_report_summary(report)
    assert "gate=FAIL" in fail_summary
    assert "drop=0.0700>max=0.0200" in fail_summary
    assert "<=" not in fail_summary

    passing_gate = evaluate_accuracy_gate(
        role="detector",
        fp32_metrics=DetectorAccuracyMetrics(map_50=0.92),
        int8_metrics=DetectorAccuracyMetrics(map_50=0.91),
        max_map_drop=0.02,
    )
    passing_report = build_accuracy_report(
        role="detector",
        fp32_model_sha256="a" * 64,
        int8_model_sha256="b" * 64,
        calibration_dataset_hash="c" * 64,
        eval_dataset_hash="d" * 64,
        quantization_config=QuantizationConfig(op_types_to_quantize=("Conv", "Relu")),
        fp32_metrics=DetectorAccuracyMetrics(map_50=0.92),
        int8_metrics=DetectorAccuracyMetrics(map_50=0.91),
        gate=passing_gate,
        model_size=size_cmp,
        host_cpu_latency=latency,
    )
    model_dest = tmp_path / "detector.int8.onnx"
    pass_summary = format_report_summary(passing_report, int8_model_path=model_dest)
    assert str(model_dest) in pass_summary
    assert "gate=PASS" in pass_summary
    assert "<=" in pass_summary
    assert "calib_hash=" in pass_summary
    assert "eval_hash=" in pass_summary
    assert "host_cpu_speedup=" in pass_summary

    out_report = tmp_path / "accuracy-report.json"
    write_accuracy_report(report, out_report)
    assert out_report.is_file()


def test_evaluate_model_rejects_nan_outputs(
    tmp_path: Path,
    detector_calib_and_eval_dirs: tuple[Path, Path],
) -> None:
    """evaluate_model raises EvaluationError when an ONNX model emits NaN values."""
    calib_dir, eval_dir = detector_calib_and_eval_dirs
    datasets = load_and_validate_datasets(calib_dir, eval_dir, role="detector")

    nan_const = helper.make_tensor(
        "nan_out",
        TensorProto.FLOAT,
        [1, 1, 6],
        np.full((1, 1, 6), np.nan, dtype=np.float32).flatten().tolist(),
    )
    node = helper.make_node("Constant", inputs=[], outputs=["output0"], value=nan_const)
    graph = helper.make_graph(
        [node],
        "nan_graph",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 128, 128])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, [1, 1, 6])],
    )
    model_proto = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 17)],
        ir_version=9,
    )
    nan_onnx = tmp_path / "nan_det.onnx"
    onnx.save(model_proto, str(nan_onnx))

    entry = ModelEntry(
        role="detector",
        file="nan_det.onnx",
        sha256=compute_sha256(nan_onnx),
        precision="fp32",
        input=InputTensorSpec(
            tensor_name="images",
            shape=(1, 3, 128, 128),
            dtype="float32",
            layout="NCHW",
            color_order="RGB",
            normalization=ScaleNormalization(scale=1.0 / 255.0),
            resize_policy=LetterboxResizePolicy(pad_value=114),
        ),
        output=DetectorOutputSpec(
            tensors=(OutputTensorDescriptor("output0", (1, 1, 6), "float32"),),
            semantics=DetectorOutputSemantics(
                box_format="xywh",
                coords_normalized=False,
                nms_applied=False,
                score_semantics="objectness_times_class",
            ),
        ),
        postprocess=DetectorPostprocessSpec(conf_threshold=0.35, nms_iou_threshold=0.45),
    )

    with pytest.raises(EvaluationError, match="NaN"):
        evaluate_model(onnx_path=nan_onnx, model_entry=entry, datasets=datasets)

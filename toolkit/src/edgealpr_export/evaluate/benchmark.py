"""Single-threaded host CPU ONNX Runtime inference latency benchmarking."""

from __future__ import annotations

import platform
import time
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort

from edgealpr_export.errors import EvaluationError
from edgealpr_export.types import HostCpuLatencyComparison, LatencyStats


def benchmark_model_cpu_latency(
    *,
    onnx_path: Path,
    input_name: str,
    sample_tensor: npt.NDArray[np.float32],
    warmup_runs: int = 5,
    timed_runs: int = 30,
) -> LatencyStats:
    """Measure single-threaded CPUExecutionProvider inference latency on the host."""
    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL

    try:
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise EvaluationError(
            f"Failed to initialize ONNX Runtime session for latency benchmark ({onnx_path}): {exc}"
        ) from exc

    feed = {input_name: sample_tensor}
    try:
        for _ in range(warmup_runs):
            _ = cast(list[object], session.run(None, feed))

        samples_ms: list[float] = []
        for _ in range(timed_runs):
            t0 = time.perf_counter_ns()
            _ = cast(list[object], session.run(None, feed))
            elapsed_ns = time.perf_counter_ns() - t0
            samples_ms.append(elapsed_ns / 1_000_000.0)
    except Exception as exc:
        raise EvaluationError(
            f"ONNX Runtime inference failed during latency benchmark ({onnx_path}): {exc}"
        ) from exc

    arr = np.asarray(samples_ms, dtype=np.float64)
    host_arch = platform.machine() or "unknown"
    return LatencyStats(
        mean_ms=float(np.mean(arr)),
        median_ms=float(np.median(arr)),
        p95_ms=float(np.percentile(arr, 95)),
        min_ms=float(np.min(arr)),
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
        host_arch=host_arch,
        provider="CPUExecutionProvider",
        intra_op_num_threads=1,
    )


def benchmark_fp32_vs_int8(
    *,
    fp32_onnx_path: Path,
    int8_onnx_path: Path,
    input_name: str,
    sample_tensor: npt.NDArray[np.float32],
    warmup_runs: int = 5,
    timed_runs: int = 30,
) -> HostCpuLatencyComparison:
    """Benchmark both FP32 and INT8 ONNX models under identical host CPU settings."""
    fp32_stats = benchmark_model_cpu_latency(
        onnx_path=fp32_onnx_path,
        input_name=input_name,
        sample_tensor=sample_tensor,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )
    int8_stats = benchmark_model_cpu_latency(
        onnx_path=int8_onnx_path,
        input_name=input_name,
        sample_tensor=sample_tensor,
        warmup_runs=warmup_runs,
        timed_runs=timed_runs,
    )
    speedup_ratio = fp32_stats.median_ms / max(int8_stats.median_ms, 1e-9)
    return HostCpuLatencyComparison(
        fp32=fp32_stats,
        int8=int8_stats,
        speedup_ratio=float(speedup_ratio),
    )

"""Deterministic PyTorch-vs-ONNX Runtime numerical parity verification."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import numpy as np
import numpy.typing as npt
import onnxruntime as ort
import torch

from edgealpr_export.errors import ParityError
from edgealpr_export.export.checkpoints import LoadedCheckpoint
from edgealpr_export.export.exporter import ExportedOnnxArtifact
from edgealpr_export.parity.preprocess import preprocess_image
from edgealpr_export.parity.samples import load_samples
from edgealpr_export.types import ParityReport, ParitySampleResult


def compare_output_arrays(
    pt_outputs: Sequence[npt.NDArray[np.generic]],
    ort_outputs: Sequence[npt.NDArray[np.generic]],
    *,
    sample_id: str,
    atol: float,
    rtol: float,
) -> ParitySampleResult:
    """Compare PyTorch and ONNX Runtime output tensors per Contract A SPEC.md Section 4."""
    if len(pt_outputs) != len(ort_outputs):
        return ParitySampleResult(
            sample_id=sample_id,
            passed=False,
            max_abs_diff=0.0,
            max_rel_diff=0.0,
            has_non_finite=False,
            failure_reason=(
                f"Output count mismatch: PyTorch produced {len(pt_outputs)}, "
                f"ONNX Runtime produced {len(ort_outputs)}."
            ),
        )

    worst_abs = 0.0
    worst_rel = 0.0
    for idx, (pt_arr, ort_arr) in enumerate(zip(pt_outputs, ort_outputs, strict=True)):
        if pt_arr.shape != ort_arr.shape:
            return ParitySampleResult(
                sample_id=sample_id,
                passed=False,
                max_abs_diff=0.0,
                max_rel_diff=0.0,
                has_non_finite=False,
                failure_reason=(
                    f"Output[{idx}] shape mismatch: PyTorch {pt_arr.shape} vs "
                    f"ONNX Runtime {ort_arr.shape}."
                ),
            )
        if pt_arr.dtype != ort_arr.dtype:
            return ParitySampleResult(
                sample_id=sample_id,
                passed=False,
                max_abs_diff=0.0,
                max_rel_diff=0.0,
                has_non_finite=False,
                failure_reason=(
                    f"Output[{idx}] dtype mismatch: PyTorch {pt_arr.dtype} vs "
                    f"ONNX Runtime {ort_arr.dtype}."
                ),
            )

        pt_finite = bool(np.isfinite(pt_arr).all())
        ort_finite = bool(np.isfinite(ort_arr).all())
        if not pt_finite or not ort_finite:
            source = "PyTorch" if not pt_finite else "ONNX Runtime"
            return ParitySampleResult(
                sample_id=sample_id,
                passed=False,
                max_abs_diff=float("inf"),
                max_rel_diff=float("inf"),
                has_non_finite=True,
                failure_reason=f"Output[{idx}] from {source} contains NaN or Inf values.",
            )

        pt_f64 = pt_arr.astype(np.float64)
        ort_f64 = ort_arr.astype(np.float64)
        abs_diff = np.abs(ort_f64 - pt_f64)
        tol = float(atol) + float(rtol) * np.abs(pt_f64)
        rel_diff = np.where(
            abs_diff == 0.0,
            0.0,
            abs_diff / np.maximum(np.abs(pt_f64), 1e-12),
        )

        tensor_max_abs = float(np.max(abs_diff)) if abs_diff.size > 0 else 0.0
        tensor_max_rel = float(np.max(rel_diff)) if rel_diff.size > 0 else 0.0
        worst_abs = max(worst_abs, tensor_max_abs)
        worst_rel = max(worst_rel, tensor_max_rel)

        if not bool(np.all(abs_diff <= tol)):
            return ParitySampleResult(
                sample_id=sample_id,
                passed=False,
                max_abs_diff=worst_abs,
                max_rel_diff=worst_rel,
                has_non_finite=False,
                failure_reason=(
                    f"Output[{idx}] exceeded tolerance on {sample_id}: "
                    f"max_abs_diff={tensor_max_abs:.6g}, max_rel_diff={tensor_max_rel:.6g} "
                    f"(atol={atol:.6g}, rtol={rtol:.6g})."
                ),
            )

    return ParitySampleResult(
        sample_id=sample_id,
        passed=True,
        max_abs_diff=worst_abs,
        max_rel_diff=worst_rel,
        has_non_finite=False,
        failure_reason=None,
    )


def _run_pytorch_inference(
    loaded: LoadedCheckpoint,
    input_arr: npt.NDArray[np.float32],
) -> list[npt.NDArray[np.generic]]:
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    loaded.model.eval()
    with torch.no_grad():
        raw_out: object = loaded.model(torch.from_numpy(input_arr))

    if isinstance(raw_out, torch.Tensor):
        return [raw_out.detach().cpu().numpy()]
    if isinstance(raw_out, list | tuple):
        arrays: list[npt.NDArray[np.generic]] = []
        for idx, item in enumerate(raw_out):
            if not isinstance(item, torch.Tensor):
                raise ParityError(
                    f"PyTorch model output[{idx}] is not a Tensor: {type(item).__name__}"
                )
            arrays.append(item.detach().cpu().numpy())
        return arrays
    raise ParityError(f"Unsupported PyTorch model return type: {type(raw_out).__name__}")


def verify_parity(
    loaded: LoadedCheckpoint,
    artifact: ExportedOnnxArtifact,
    *,
    samples_dir: Path | None = None,
    atol: float = 1e-4,
    rtol: float = 1e-3,
) -> ParityReport:
    """Run PyTorch CPU vs ONNX Runtime CPU parity across sample images."""
    sample_source, samples = load_samples(loaded.role, samples_dir)

    sess_options = ort.SessionOptions()
    sess_options.intra_op_num_threads = 1
    sess_options.inter_op_num_threads = 1
    sess_options.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
    sess_options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    try:
        session = ort.InferenceSession(
            str(artifact.onnx_path),
            sess_options=sess_options,
            providers=["CPUExecutionProvider"],
        )
    except Exception as exc:
        raise ParityError(
            f"Failed to initialize ONNX Runtime session for {artifact.onnx_path}: {exc}"
        ) from exc

    results: list[ParitySampleResult] = []
    for sample in samples:
        input_arr = preprocess_image(sample.image, loaded.input_spec)
        pt_outputs = _run_pytorch_inference(loaded, input_arr)
        try:
            raw_ort = cast(
                list[object],
                session.run(None, {artifact.input_name: input_arr}),
            )
        except Exception as exc:
            raise ParityError(
                f"ONNX Runtime inference failed on sample {sample.sample_id!r}: {exc}"
            ) from exc
        ort_outputs = [np.asarray(item) for item in raw_ort]
        results.append(
            compare_output_arrays(
                pt_outputs,
                ort_outputs,
                sample_id=sample.sample_id,
                atol=atol,
                rtol=rtol,
            )
        )

    all_passed = all(result.passed for result in results)
    has_non_finite = any(result.has_non_finite for result in results)
    max_abs = float("inf") if has_non_finite else max(result.max_abs_diff for result in results)
    max_rel = float("inf") if has_non_finite else max(result.max_rel_diff for result in results)

    report = ParityReport(
        passed=all_passed,
        num_samples=len(results),
        atol=atol,
        rtol=rtol,
        max_abs_diff=max_abs,
        max_rel_diff=max_rel,
        sample_source=sample_source,
        samples=tuple(results),
    )

    if not report.passed:
        reasons = "; ".join(
            result.failure_reason or f"{result.sample_id} failed"
            for result in report.samples
            if not result.passed
        )
        raise ParityError(
            f"Parity verification failed across {sum(not r.passed for r in report.samples)}/"
            f"{report.num_samples} sample(s) (atol={atol:.6g}, rtol={rtol:.6g}): {reasons}"
        )

    return report

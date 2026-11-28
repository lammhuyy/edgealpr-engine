"""Draft manifest fragment and OCR charset file builder."""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from edgealpr_export.errors import ManifestValidationError, MetadataError
from edgealpr_export.export.checkpoints import LoadedCheckpoint
from edgealpr_export.export.exporter import ExportedOnnxArtifact
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.manifest_fragment.validator import (
    validate_accuracy_report,
    validate_schema_payload,
)
from edgealpr_export.types import (
    AccuracyGateResult,
    AccuracyReport,
    CalibrateMethodName,
    ColorOrder,
    DetectorAccuracyMetrics,
    DetectorOutputSemantics,
    DetectorOutputSpec,
    DetectorPostprocessSpec,
    DetectorScoreSemantics,
    DraftManifestFragment,
    GateMetricName,
    HostCpuLatencyComparison,
    InputTensorSpec,
    Int8ManifestFragment,
    LatencyStats,
    LetterboxResizePolicy,
    MeanStdNormalization,
    ModelEntry,
    ModelRole,
    ModelSizeComparison,
    NormalizationSpec,
    OcrAccuracyMetrics,
    OcrOutputSemantics,
    OcrOutputSpec,
    OcrPostprocessSpec,
    OcrScoreSemantics,
    OutputTensorDescriptor,
    ParityReport,
    ProvenanceRecord,
    QuantizationConfig,
    QuantizationDType,
    QuantizedOnnxArtifact,
    QuantizeProvenanceRecord,
    ResizePolicy,
    ScaleNormalization,
    StretchResizePolicy,
    TensorDim,
    TensorDType,
    TensorLayout,
)

BoxFormat = str


@dataclass(frozen=True, slots=True)
class LoadedFp32Fragment:
    """Validated Feature 001 FP32 manifest fragment and associated model/charset."""

    fragment_path: Path
    model_path: Path
    model: ModelEntry
    source_git_hash: str | None
    charset: tuple[str, ...] | None = None
    charset_path: Path | None = None


@dataclass(frozen=True, slots=True)
class LoadedInt8Fragment:
    """Validated Feature 002 INT8 manifest fragment and associated model/metrics/charset."""

    fragment_path: Path
    model_path: Path
    model: ModelEntry
    source_git_hash: str | None
    eval_dataset_hash: str
    fp32_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics
    int8_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics
    gate: AccuracyGateResult
    releasable: bool
    fp32_model_sha256: str
    charset: tuple[str, ...] | None = None
    charset_path: Path | None = None

    def __post_init__(self) -> None:
        if self.model.precision != "int8":
            raise ValueError("LoadedInt8Fragment.model must have precision='int8'")
        if self.gate.role != self.model.role:
            raise ValueError(
                f"LoadedInt8Fragment.gate.role ({self.gate.role!r}) "
                f"must match model.role ({self.model.role!r})"
            )
        if not self.gate.passed:
            raise ValueError("LoadedInt8Fragment.gate.passed must be True")
        if self.releasable is not True:
            raise ValueError("LoadedInt8Fragment.releasable must be True")


def _parse_normalization(raw: Mapping[str, Any]) -> NormalizationSpec:
    if "scale" in raw:
        return ScaleNormalization(scale=float(raw["scale"]))
    mean_raw = tuple(float(v) for v in raw["mean"])
    std_raw = tuple(float(v) for v in raw["std"])
    return MeanStdNormalization(mean=mean_raw, std=std_raw)


def _parse_resize_policy(raw: Mapping[str, Any]) -> ResizePolicy:
    if raw["mode"] == "letterbox":
        return LetterboxResizePolicy(pad_value=int(raw["pad_value"]))
    return StretchResizePolicy()


def _parse_input_spec(raw: Mapping[str, Any]) -> InputTensorSpec:
    shape_tuple = tuple(
        cast(TensorDim, int(dim) if dim is not None else None) for dim in raw["shape"]
    )
    return InputTensorSpec(
        tensor_name=str(raw["tensor_name"]),
        shape=shape_tuple,
        dtype=cast(TensorDType, raw["dtype"]),
        layout=cast(TensorLayout, raw["layout"]),
        color_order=cast(ColorOrder, raw["color_order"]),
        normalization=_parse_normalization(raw["normalization"]),
        resize_policy=_parse_resize_policy(raw["resize_policy"]),
    )


def _parse_output_tensors(raw_list: list[Mapping[str, Any]]) -> tuple[OutputTensorDescriptor, ...]:
    return tuple(
        OutputTensorDescriptor(
            tensor_name=str(item["tensor_name"]),
            shape=tuple(
                cast(TensorDim, int(dim) if dim is not None else None) for dim in item["shape"]
            ),
            dtype=cast(TensorDType, item["dtype"]),
        )
        for item in raw_list
    )


def _reject_json_constant(constant: str) -> object:
    raise ValueError(f"Non-finite JSON constant {constant!r} is not allowed")


def _load_and_validate_ocr_charset(
    base_dir: Path,
    ocr_post: OcrPostprocessSpec,
    output_tensors: tuple[OutputTensorDescriptor, ...],
) -> tuple[tuple[str, ...], Path]:
    base_resolved = base_dir.resolve()
    resolved_charset = (base_resolved / ocr_post.charset_file).resolve()
    if not resolved_charset.is_relative_to(base_resolved):
        raise ManifestValidationError(
            f"OCR charset_file escapes fragment directory: {ocr_post.charset_file}"
        )
    if not resolved_charset.is_file():
        raise ManifestValidationError(f"OCR charset_file not found: {resolved_charset}")
    try:
        lines = resolved_charset.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError) as exc:
        raise ManifestValidationError(
            f"Unable to read UTF-8 OCR charset_file {resolved_charset}: {exc}"
        ) from exc
    if not lines:
        raise ManifestValidationError(f"OCR charset_file is empty: {resolved_charset}")
    if not (0 <= ocr_post.blank_token_index < len(lines)):
        raise ManifestValidationError(
            f"OCR blank_token_index ({ocr_post.blank_token_index}) out of range "
            f"[0, {len(lines) - 1}]"
        )
    last_dim = output_tensors[0].shape[-1]
    if last_dim is not None and len(lines) != last_dim:
        raise ManifestValidationError(
            f"OCR charset_file length ({len(lines)}) does not match output class dim ({last_dim})"
        )
    return tuple(lines), resolved_charset


def _parse_role_specs(
    *,
    role: ModelRole,
    output_dict: Mapping[str, Any],
    post_dict: Mapping[str, Any],
    fragment_dir: Path,
    load_charset: bool = True,
) -> tuple[
    DetectorOutputSpec | OcrOutputSpec,
    DetectorPostprocessSpec | OcrPostprocessSpec,
    tuple[str, ...] | None,
    Path | None,
]:
    output_tensors = _parse_output_tensors(cast(list[Mapping[str, Any]], output_dict["tensors"]))
    sem_dict = cast(Mapping[str, Any], output_dict["semantics"])
    if role == "detector":
        output_spec: DetectorOutputSpec | OcrOutputSpec = DetectorOutputSpec(
            tensors=output_tensors,
            semantics=DetectorOutputSemantics(
                box_format=cast(Any, sem_dict["box_format"]),
                coords_normalized=bool(sem_dict["coords_normalized"]),
                nms_applied=bool(sem_dict["nms_applied"]),
                score_semantics=cast(DetectorScoreSemantics, sem_dict["score_semantics"]),
            ),
        )
        postprocess_spec: DetectorPostprocessSpec | OcrPostprocessSpec = DetectorPostprocessSpec(
            conf_threshold=float(post_dict["conf_threshold"]),
            nms_iou_threshold=float(post_dict["nms_iou_threshold"]),
        )
        return output_spec, postprocess_spec, None, None

    output_spec = OcrOutputSpec(
        tensors=output_tensors,
        semantics=OcrOutputSemantics(
            score_semantics=cast(OcrScoreSemantics, sem_dict["score_semantics"]),
        ),
    )
    ocr_post = OcrPostprocessSpec(
        charset_file=str(post_dict["charset_file"]),
        blank_token_index=int(post_dict["blank_token_index"]),
        decoding=cast(Any, post_dict["decoding"]),
    )
    if not load_charset:
        return output_spec, ocr_post, None, None
    charset, charset_path = _load_and_validate_ocr_charset(
        fragment_dir,
        ocr_post,
        output_tensors,
    )
    return output_spec, ocr_post, charset, charset_path


def _read_json_mapping(path: Path, *, label: str) -> dict[str, Any]:
    try:
        raw_text = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise MetadataError(f"Unable to read {label} {path}: {exc}") from exc

    try:
        parsed_raw = json.loads(raw_text, parse_constant=_reject_json_constant)
    except (json.JSONDecodeError, ValueError) as exc:
        raise ManifestValidationError(f"Invalid JSON in {label} {path}: {exc}") from exc

    if not isinstance(parsed_raw, dict):
        raise ManifestValidationError(f"{label} {path} must contain a JSON object.")
    return cast(dict[str, Any], parsed_raw)


def load_fp32_fragment(
    model_path: Path,
    fragment_path: Path,
    *,
    load_charset: bool = True,
) -> LoadedFp32Fragment:
    """Load and validate Feature 001 manifest.fragment.json alongside an FP32 ONNX model."""
    parsed_raw = _read_json_mapping(fragment_path, label="manifest fragment")

    schema_errors = validate_schema_payload(
        parsed_raw,
        "draft-manifest-fragment.schema.json",
        label="FP32 draft fragment",
    )
    if schema_errors:
        raise ManifestValidationError("; ".join(schema_errors))

    model_dict = cast(dict[str, Any], parsed_raw["model"])
    actual_sha256 = compute_sha256(model_path)
    expected_sha256 = str(model_dict["sha256"])
    if actual_sha256 != expected_sha256:
        raise ManifestValidationError(
            f"FP32 ONNX model SHA-256 mismatch for {model_path}: "
            f"fragment declares {expected_sha256}, actual file is {actual_sha256}."
        )

    role = cast(ModelRole, model_dict["role"])
    input_spec = _parse_input_spec(cast(Mapping[str, Any], model_dict["input"]))
    output_spec, postprocess_spec, charset, charset_path = _parse_role_specs(
        role=role,
        output_dict=cast(Mapping[str, Any], model_dict["output"]),
        post_dict=cast(Mapping[str, Any], model_dict["postprocess"]),
        fragment_dir=fragment_path.parent,
        load_charset=load_charset,
    )

    try:
        model_entry = ModelEntry(
            role=role,
            file=str(model_dict["file"]),
            sha256=expected_sha256,
            precision="fp32",
            input=input_spec,
            output=output_spec,
            postprocess=postprocess_spec,
        )
    except ValueError as exc:
        raise ManifestValidationError(f"Invalid FP32 model entry in fragment: {exc}") from exc

    source_git_hash = cast(str | None, parsed_raw["source_git_hash"])
    return LoadedFp32Fragment(
        fragment_path=fragment_path,
        model_path=model_path,
        model=model_entry,
        source_git_hash=source_git_hash,
        charset=charset,
        charset_path=charset_path,
    )


def _parse_role_metrics(
    role: ModelRole,
    raw: Mapping[str, Any],
) -> DetectorAccuracyMetrics | OcrAccuracyMetrics:
    if role == "detector":
        return DetectorAccuracyMetrics(map_50=float(raw["map_50"]))
    return OcrAccuracyMetrics(
        plate_exact_match=float(raw["plate_exact_match"]),
        char_accuracy=float(raw["char_accuracy"]),
    )


def _parse_gate_result(raw: Mapping[str, Any]) -> AccuracyGateResult:
    return AccuracyGateResult(
        role=cast(ModelRole, raw["role"]),
        metric_name=cast(GateMetricName, raw["metric_name"]),
        fp32_value=float(raw["fp32_value"]),
        int8_value=float(raw["int8_value"]),
        observed_drop=float(raw["observed_drop"]),
        max_allowed_drop=float(raw["max_allowed_drop"]),
        passed=bool(raw["passed"]),
    )


def load_int8_fragment(
    model_path: Path,
    fragment_path: Path,
    *,
    load_charset: bool = True,
) -> LoadedInt8Fragment:
    """Load and validate Feature 002 manifest.int8.fragment.json alongside an INT8 ONNX model."""
    parsed_raw = _read_json_mapping(fragment_path, label="INT8 manifest fragment")

    schema_errors = validate_schema_payload(
        parsed_raw,
        "int8-manifest-fragment.schema.json",
        label="INT8 draft fragment",
    )
    if schema_errors:
        raise ManifestValidationError("; ".join(schema_errors))

    model_dict = cast(dict[str, Any], parsed_raw["model"])
    actual_sha256 = compute_sha256(model_path)
    expected_sha256 = str(model_dict["sha256"])
    if actual_sha256 != expected_sha256:
        raise ManifestValidationError(
            f"INT8 ONNX model SHA-256 mismatch for {model_path}: "
            f"fragment declares {expected_sha256}, actual file is {actual_sha256}."
        )

    role = cast(ModelRole, model_dict["role"])
    input_spec = _parse_input_spec(cast(Mapping[str, Any], model_dict["input"]))
    output_spec, postprocess_spec, charset, charset_path = _parse_role_specs(
        role=role,
        output_dict=cast(Mapping[str, Any], model_dict["output"]),
        post_dict=cast(Mapping[str, Any], model_dict["postprocess"]),
        fragment_dir=fragment_path.parent,
        load_charset=load_charset,
    )

    try:
        model_entry = ModelEntry(
            role=role,
            file=str(model_dict["file"]),
            sha256=expected_sha256,
            precision="int8",
            calibration_dataset_hash=str(model_dict["calibration_dataset_hash"]),
            input=input_spec,
            output=output_spec,
            postprocess=postprocess_spec,
        )
        metrics_dict = cast(Mapping[str, Any], parsed_raw["metrics"])
        fp32_metrics = _parse_role_metrics(role, cast(Mapping[str, Any], metrics_dict["fp32"]))
        int8_metrics = _parse_role_metrics(role, cast(Mapping[str, Any], metrics_dict["int8"]))
        gate = _parse_gate_result(cast(Mapping[str, Any], parsed_raw["gate"]))
        prov_dict = cast(Mapping[str, Any], parsed_raw["provenance"])
        return LoadedInt8Fragment(
            fragment_path=fragment_path,
            model_path=model_path,
            model=model_entry,
            source_git_hash=cast(str | None, parsed_raw["source_git_hash"]),
            eval_dataset_hash=str(parsed_raw["eval_dataset_hash"]),
            fp32_metrics=fp32_metrics,
            int8_metrics=int8_metrics,
            gate=gate,
            releasable=bool(parsed_raw["releasable"]),
            fp32_model_sha256=str(prov_dict["fp32_model_sha256"]),
            charset=charset,
            charset_path=charset_path,
        )
    except ValueError as exc:
        raise ManifestValidationError(f"Invalid INT8 manifest fragment: {exc}") from exc


def _parse_latency_stats(raw: Mapping[str, Any]) -> LatencyStats:
    return LatencyStats(
        mean_ms=float(raw["mean_ms"]),
        median_ms=float(raw["median_ms"]),
        p95_ms=float(raw["p95_ms"]),
        min_ms=float(raw["min_ms"]),
        warmup_runs=int(raw["warmup_runs"]),
        timed_runs=int(raw["timed_runs"]),
        host_arch=str(raw["host_arch"]),
        provider=cast(Any, raw["provider"]),
        intra_op_num_threads=int(raw["intra_op_num_threads"]),
    )


def load_accuracy_report(report_path: Path) -> AccuracyReport:
    """Load and schema-validate a Feature 002 accuracy-report.json file."""
    parsed_raw = _read_json_mapping(report_path, label="accuracy report")
    validate_accuracy_report(parsed_raw)

    role = cast(ModelRole, parsed_raw["role"])
    qcfg_raw = cast(Mapping[str, Any], parsed_raw["quantization_config"])
    qcfg = QuantizationConfig(
        format=cast(Any, qcfg_raw["format"]),
        per_channel=bool(qcfg_raw["per_channel"]),
        activation_type=cast(QuantizationDType, qcfg_raw["activation_type"]),
        weight_type=cast(QuantizationDType, qcfg_raw["weight_type"]),
        activation_symmetric=bool(qcfg_raw["activation_symmetric"]),
        weight_symmetric=bool(qcfg_raw["weight_symmetric"]),
        reduce_range=bool(qcfg_raw["reduce_range"]),
        calibrate_method=cast(CalibrateMethodName, qcfg_raw["calibrate_method"]),
        op_types_to_quantize=tuple(str(op) for op in qcfg_raw["op_types_to_quantize"]),
    )

    size_raw = cast(Mapping[str, Any], parsed_raw["model_size"])
    model_size = ModelSizeComparison(
        fp32_bytes=int(size_raw["fp32_bytes"]),
        int8_bytes=int(size_raw["int8_bytes"]),
        size_ratio=float(size_raw["size_ratio"]),
        reduction_percent=float(size_raw["reduction_percent"]),
    )

    lat_raw = cast(Mapping[str, Any], parsed_raw["host_cpu_latency"])
    host_cpu_latency = HostCpuLatencyComparison(
        fp32=_parse_latency_stats(cast(Mapping[str, Any], lat_raw["fp32"])),
        int8=_parse_latency_stats(cast(Mapping[str, Any], lat_raw["int8"])),
        speedup_ratio=float(lat_raw["speedup_ratio"]),
    )

    deltas_raw = cast(Mapping[str, Any], parsed_raw["metric_deltas"])
    metric_deltas = {str(k): float(v) for k, v in deltas_raw.items()}

    try:
        fp32_metrics = _parse_role_metrics(
            role,
            cast(Mapping[str, Any], parsed_raw["fp32_metrics"]),
        )
        int8_metrics = _parse_role_metrics(
            role,
            cast(Mapping[str, Any], parsed_raw["int8_metrics"]),
        )
        return AccuracyReport(
            contract_version=str(parsed_raw["contract_version"]),
            role=role,
            fp32_model_sha256=str(parsed_raw["fp32_model_sha256"]),
            int8_model_sha256=str(parsed_raw["int8_model_sha256"]),
            calibration_dataset_hash=str(parsed_raw["calibration_dataset_hash"]),
            eval_dataset_hash=str(parsed_raw["eval_dataset_hash"]),
            quantization_config=qcfg,
            fp32_metrics=fp32_metrics,
            int8_metrics=int8_metrics,
            metric_deltas=metric_deltas,
            gate=_parse_gate_result(cast(Mapping[str, Any], parsed_raw["gate"])),
            releasable=bool(parsed_raw["releasable"]),
            model_size=model_size,
            host_cpu_latency=host_cpu_latency,
        )
    except ValueError as exc:
        raise ManifestValidationError(f"Invalid accuracy report {report_path}: {exc}") from exc


def write_charset_file(charset: tuple[str, ...], path: Path) -> None:
    """Write OCR character tokens in UTF-8, one token per line with LF endings."""
    if not charset:
        raise ManifestValidationError("OCR charset must not be empty.")
    for idx, token in enumerate(charset):
        if not token or "\n" in token or "\r" in token:
            raise ManifestValidationError(
                f"OCR charset[{idx}] must be a non-empty single-line token."
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    content = "\n".join(charset) + "\n"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(content)


def build_draft_manifest_fragment(
    *,
    loaded: LoadedCheckpoint,
    artifact: ExportedOnnxArtifact,
    provenance: ProvenanceRecord,
    parity: ParityReport,
) -> DraftManifestFragment:
    """Assemble a Contract A 0.1.0-aligned DraftManifestFragment."""
    model_sha256 = compute_sha256(artifact.onnx_path)
    output_spec: DetectorOutputSpec | OcrOutputSpec
    if loaded.role == "detector":
        if not isinstance(loaded.output_semantics, DetectorOutputSemantics) or not isinstance(
            loaded.postprocess_spec, DetectorPostprocessSpec
        ):
            raise ManifestValidationError(
                "Detector export requires DetectorOutputSemantics and DetectorPostprocessSpec."
            )
        output_spec = DetectorOutputSpec(
            tensors=artifact.output_tensors,
            semantics=loaded.output_semantics,
        )
    else:
        if not isinstance(loaded.output_semantics, OcrOutputSemantics) or not isinstance(
            loaded.postprocess_spec, OcrPostprocessSpec
        ):
            raise ManifestValidationError(
                "OCR export requires OcrOutputSemantics and OcrPostprocessSpec."
            )
        output_spec = OcrOutputSpec(
            tensors=artifact.output_tensors,
            semantics=loaded.output_semantics,
        )

    model_entry = ModelEntry(
        role=loaded.role,
        file=artifact.onnx_path.name,
        sha256=model_sha256,
        precision="fp32",
        input=loaded.input_spec,
        output=output_spec,
        postprocess=loaded.postprocess_spec,
    )
    return DraftManifestFragment(
        contract_version="0.1.0",
        source_git_hash=provenance.source_git_hash,
        model=model_entry,
        provenance=provenance,
        parity=parity,
    )


def _serialize_json_mapping(payload: Mapping[str, object]) -> str:
    """Serialize a mapping deterministically with sorted keys and LF ending."""
    return json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"


def serialize_fragment(fragment: DraftManifestFragment) -> str:
    """Serialize DraftManifestFragment deterministically with sorted keys and LF ending."""
    return _serialize_json_mapping(fragment.to_dict())


def write_fragment_file(fragment: DraftManifestFragment, path: Path) -> None:
    """Write deterministic UTF-8 manifest.fragment.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(serialize_fragment(fragment))


def build_int8_manifest_fragment(
    *,
    fp32_fragment: LoadedFp32Fragment,
    int8_artifact: QuantizedOnnxArtifact,
    calibration_dataset_hash: str,
    eval_dataset_hash: str,
    fp32_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics,
    int8_metrics: DetectorAccuracyMetrics | OcrAccuracyMetrics,
    gate: AccuracyGateResult,
    provenance: QuantizeProvenanceRecord,
) -> Int8ManifestFragment:
    """Assemble a deterministic Contract A 0.1.0-aligned Int8ManifestFragment."""
    fp32_model = fp32_fragment.model
    output_spec: DetectorOutputSpec | OcrOutputSpec
    if fp32_model.role == "detector":
        if not isinstance(fp32_model.output, DetectorOutputSpec):
            raise ManifestValidationError("Detector INT8 fragment requires DetectorOutputSpec.")
        output_spec = DetectorOutputSpec(
            tensors=int8_artifact.output_tensors,
            semantics=fp32_model.output.semantics,
        )
    else:
        if not isinstance(fp32_model.output, OcrOutputSpec):
            raise ManifestValidationError("OCR INT8 fragment requires OcrOutputSpec.")
        output_spec = OcrOutputSpec(
            tensors=int8_artifact.output_tensors,
            semantics=fp32_model.output.semantics,
        )

    int8_entry = ModelEntry(
        role=fp32_model.role,
        file=int8_artifact.onnx_path.name,
        sha256=int8_artifact.sha256,
        precision="int8",
        calibration_dataset_hash=calibration_dataset_hash,
        input=fp32_model.input,
        output=output_spec,
        postprocess=fp32_model.postprocess,
    )
    return Int8ManifestFragment(
        contract_version="0.1.0",
        source_git_hash=provenance.source_git_hash,
        model=int8_entry,
        eval_dataset_hash=eval_dataset_hash,
        fp32_metrics=fp32_metrics,
        int8_metrics=int8_metrics,
        gate=gate,
        releasable=True,
        provenance=provenance,
    )


def serialize_int8_fragment(fragment: Int8ManifestFragment) -> str:
    """Serialize Int8ManifestFragment deterministically with sorted keys and LF ending."""
    return _serialize_json_mapping(fragment.to_dict())


def write_int8_fragment_file(fragment: Int8ManifestFragment, path: Path) -> None:
    """Write deterministic UTF-8 manifest.int8.fragment.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(serialize_int8_fragment(fragment))

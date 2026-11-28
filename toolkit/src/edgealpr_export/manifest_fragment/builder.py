"""Draft manifest fragment and OCR charset file builder."""

from __future__ import annotations

import json
from pathlib import Path

from edgealpr_export.errors import ManifestValidationError
from edgealpr_export.export.checkpoints import LoadedCheckpoint
from edgealpr_export.export.exporter import ExportedOnnxArtifact
from edgealpr_export.manifest_fragment.provenance import compute_sha256
from edgealpr_export.types import (
    DetectorOutputSemantics,
    DetectorOutputSpec,
    DetectorPostprocessSpec,
    DraftManifestFragment,
    ModelEntry,
    OcrOutputSemantics,
    OcrOutputSpec,
    OcrPostprocessSpec,
    ParityReport,
    ProvenanceRecord,
)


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


def serialize_fragment(fragment: DraftManifestFragment) -> str:
    """Serialize DraftManifestFragment deterministically with sorted keys and LF ending."""
    return json.dumps(fragment.to_dict(), indent=2, sort_keys=True, allow_nan=False) + "\n"


def write_fragment_file(fragment: DraftManifestFragment, path: Path) -> None:
    """Write deterministic UTF-8 manifest.fragment.json."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        fh.write(serialize_fragment(fragment))

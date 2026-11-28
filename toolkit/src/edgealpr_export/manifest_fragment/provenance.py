"""Provenance collection: file SHA-256, git commit/dirty state, and library versions."""

from __future__ import annotations

import hashlib
import importlib.metadata
import platform
import re
import subprocess
from pathlib import Path

from edgealpr_export import __version__ as _PACKAGE_VERSION
from edgealpr_export.types import ProvenanceRecord, QuantizeProvenanceRecord

_GIT_HEX_RE = re.compile(r"^[0-9a-f]{7,40}$")
_TRACKED_DISTRIBUTIONS: tuple[str, ...] = (
    "jsonschema",
    "numpy",
    "onnx",
    "onnxruntime",
    "pillow",
    "torch",
    "typer",
)


def compute_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def detect_git_state(cwd: Path | None = None) -> tuple[str | None, bool | None]:
    """Return (commit_hex, is_dirty) inside a git repository, or (None, None) outside."""
    target_dir = cwd if cwd is not None else Path.cwd()
    try:
        head_proc = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=target_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None, None

    if head_proc.returncode != 0:
        return None, None

    commit_hash = head_proc.stdout.strip().lower()
    if _GIT_HEX_RE.match(commit_hash) is None:
        return None, None

    try:
        status_proc = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=target_dir,
            capture_output=True,
            text=True,
            check=False,
        )
    except OSError:
        return None, None

    if status_proc.returncode != 0:
        return None, None

    is_dirty = bool(status_proc.stdout.strip())
    return commit_hash, is_dirty


def collect_library_versions() -> dict[str, str]:
    """Collect sorted mapping of relevant export/inference runtime library versions."""
    versions: dict[str, str] = {
        "edgealpr_export": _PACKAGE_VERSION,
        "python": platform.python_version(),
    }
    for dist_name in _TRACKED_DISTRIBUTIONS:
        versions[dist_name] = importlib.metadata.version(dist_name)
    return dict(sorted(versions.items()))


def collect_provenance(
    weights_path: Path,
    *,
    repo_dir: Path | None = None,
) -> ProvenanceRecord:
    """Build an immutable ProvenanceRecord for an export invocation."""
    weights_sha256 = compute_sha256(weights_path)
    source_git_hash, git_dirty = detect_git_state(repo_dir)
    library_versions = collect_library_versions()
    return ProvenanceRecord(
        weights_sha256=weights_sha256,
        source_git_hash=source_git_hash,
        git_dirty=git_dirty,
        library_versions=library_versions,
    )


def collect_quantize_provenance(
    fp32_model_path: Path,
    *,
    repo_dir: Path | None = None,
) -> QuantizeProvenanceRecord:
    """Build an immutable QuantizeProvenanceRecord for a quantization invocation."""
    fp32_sha256 = compute_sha256(fp32_model_path)
    source_git_hash, git_dirty = detect_git_state(repo_dir)
    library_versions = collect_library_versions()
    return QuantizeProvenanceRecord(
        fp32_model_sha256=fp32_sha256,
        source_git_hash=source_git_hash,
        git_dirty=git_dirty,
        library_versions=library_versions,
    )

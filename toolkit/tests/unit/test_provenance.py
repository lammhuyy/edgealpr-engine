"""Unit tests for export provenance collection."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path

import pytest

from edgealpr_export.manifest_fragment.provenance import (
    collect_library_versions,
    collect_provenance,
    compute_sha256,
    detect_git_state,
)


def test_compute_sha256_matches_hashlib(tmp_path: Path) -> None:
    """Streaming SHA-256 digest matches hashlib reference output."""
    target = tmp_path / "weights.bin"
    payload = b"edgealpr-deterministic-bytes" * 100
    target.write_bytes(payload)
    assert compute_sha256(target) == hashlib.sha256(payload).hexdigest()


def test_collect_library_versions_contains_core_libraries() -> None:
    """Library versions map includes sorted runtime/export dependencies."""
    versions = collect_library_versions()
    assert list(versions.keys()) == sorted(versions.keys())
    for required in ("python", "torch", "onnx", "onnxruntime", "numpy", "typer", "jsonschema"):
        assert required in versions
        assert versions[required]


def test_detect_git_state_clean_dirty_and_outside_repo(tmp_path: Path) -> None:
    """Git provenance handles clean repos, dirty working trees, and non-git dirs."""
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    assert detect_git_state(outside_dir) == (None, None)

    repo_dir = tmp_path / "repo"
    repo_dir.mkdir()
    subprocess.run(["git", "init"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(
        ["git", "config", "user.email", "test@example.com"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    subprocess.run(
        ["git", "config", "user.name", "Tester"],
        cwd=repo_dir,
        check=True,
        capture_output=True,
    )
    tracked = repo_dir / "README.md"
    tracked.write_text("init\n", encoding="utf-8")
    subprocess.run(["git", "add", "README.md"], cwd=repo_dir, check=True, capture_output=True)
    subprocess.run(["git", "commit", "-m", "init"], cwd=repo_dir, check=True, capture_output=True)

    commit_hash, is_dirty = detect_git_state(repo_dir)
    assert commit_hash is not None and len(commit_hash) == 40
    assert is_dirty is False

    tracked.write_text("modified\n", encoding="utf-8")
    dirty_hash, dirty_flag = detect_git_state(repo_dir)
    assert dirty_hash == commit_hash
    assert dirty_flag is True

    weights_file = outside_dir / "model.pt"
    weights_file.write_bytes(b"weights")
    prov = collect_provenance(weights_file, repo_dir=outside_dir)
    assert prov.source_git_hash is None
    assert prov.git_dirty is None
    assert prov.weights_sha256 == compute_sha256(weights_file)


def test_detect_git_state_and_collect_provenance_handle_git_status_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Failures in `git status --porcelain` degrade cleanly to (None, None) provenance."""
    weights_file = tmp_path / "model.pt"
    weights_file.write_bytes(b"weights")
    commit_hex = "a" * 40

    def _fake_run_nonzero(
        cmd: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{commit_hex}\n", stderr="")
        return subprocess.CompletedProcess(cmd, 128, stdout="", stderr="status failed")

    monkeypatch.setattr(subprocess, "run", _fake_run_nonzero)
    assert detect_git_state(tmp_path) == (None, None)
    prov_nonzero = collect_provenance(weights_file, repo_dir=tmp_path)
    assert prov_nonzero.source_git_hash is None
    assert prov_nonzero.git_dirty is None

    def _fake_run_oserror(
        cmd: list[str],
        **kwargs: object,
    ) -> subprocess.CompletedProcess[str]:
        if cmd[:2] == ["git", "rev-parse"]:
            return subprocess.CompletedProcess(cmd, 0, stdout=f"{commit_hex}\n", stderr="")
        raise OSError("git status failed")

    monkeypatch.setattr(subprocess, "run", _fake_run_oserror)
    assert detect_git_state(tmp_path) == (None, None)
    prov_oserror = collect_provenance(weights_file, repo_dir=tmp_path)
    assert prov_oserror.source_git_hash is None
    assert prov_oserror.git_dirty is None

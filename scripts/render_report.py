#!/usr/bin/env python3
"""Stdlib-only deterministic Markdown report renderer for EdgeALPR results."""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_RESULTS_DIR = REPO_ROOT / "engine" / "bench" / "results"
DEFAULT_SUPPRESSIONS_DIR = REPO_ROOT / "engine" / "tests" / "suppressions"
DEFAULT_OUTPUT_PATH = REPO_ROOT / "docs" / "benchmark-report.md"


class ReportError(Exception):
    """Raised when stored JSON results or suppression files fail validation."""


def _require_non_empty_str(obj: dict[str, Any], key: str, source: Path, prefix: str = "") -> str:
    val = obj.get(key)
    label = f"{prefix}.{key}" if prefix else key
    if not isinstance(val, str) or not val.strip():
        raise ReportError(f"{source}: missing or empty required string field {label!r}")
    return val


def _require_str(obj: dict[str, Any], key: str, source: Path, prefix: str = "") -> str:
    val = obj.get(key)
    label = f"{prefix}.{key}" if prefix else key
    if not isinstance(val, str):
        raise ReportError(f"{source}: missing or non-string field {label!r}")
    return val


def _require_dict(obj: dict[str, Any], key: str, source: Path, prefix: str = "") -> dict[str, Any]:
    val = obj.get(key)
    label = f"{prefix}.{key}" if prefix else key
    if not isinstance(val, dict):
        raise ReportError(f"{source}: missing or non-object field {label!r}")
    return val


def _require_list(obj: dict[str, Any], key: str, source: Path, prefix: str = "", min_items: int = 0) -> list[Any]:
    val = obj.get(key)
    label = f"{prefix}.{key}" if prefix else key
    if not isinstance(val, list):
        raise ReportError(f"{source}: missing or non-array field {label!r}")
    if len(val) < min_items:
        raise ReportError(f"{source}: field {label!r} must have at least {min_items} item(s)")
    return val


def _require_int(
    obj: dict[str, Any],
    key: str,
    source: Path,
    prefix: str = "",
    minimum: int | None = None,
) -> int:
    val = obj.get(key)
    label = f"{prefix}.{key}" if prefix else key
    if isinstance(val, bool) or not isinstance(val, int):
        raise ReportError(f"{source}: missing or non-integer field {label!r}")
    if minimum is not None and val < minimum:
        raise ReportError(f"{source}: field {label!r} ({val}) < {minimum}")
    return val


def _require_number(
    obj: dict[str, Any],
    key: str,
    source: Path,
    prefix: str = "",
    minimum: float | None = None,
    exclusive_minimum: float | None = None,
    maximum: float | None = None,
) -> float:
    val = obj.get(key)
    label = f"{prefix}.{key}" if prefix else key
    if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
        raise ReportError(f"{source}: missing or non-numeric field {label!r}")
    fval = float(val)
    if minimum is not None and fval < minimum:
        raise ReportError(f"{source}: field {label!r} ({fval}) < {minimum}")
    if exclusive_minimum is not None and fval <= exclusive_minimum:
        raise ReportError(f"{source}: field {label!r} ({fval}) <= {exclusive_minimum}")
    if maximum is not None and fval > maximum:
        raise ReportError(f"{source}: field {label!r} ({fval}) > {maximum}")
    return fval


def _validate_common_metadata(doc: dict[str, Any], path: Path) -> None:
    hw = _require_dict(doc, "hardware", path)
    _require_non_empty_str(hw, "cpu_model", path, "hardware")
    _require_int(hw, "cpu_cores", path, "hardware", minimum=1)
    _require_int(hw, "ram_mb", path, "hardware", minimum=1)

    sw = _require_dict(doc, "software", path)
    for sw_key in ("os", "kernel", "compiler", "onnxruntime_version", "gstreamer_version", "git_commit"):
        _require_str(sw, sw_key, path, "software")


def _validate_benchmark_run(doc: dict[str, Any], path: Path) -> None:
    _require_non_empty_str(doc, "backend", path)
    gating = _require_non_empty_str(doc, "gating_mode", path)
    if gating not in ("on", "off"):
        raise ReportError(f"{path}: invalid gating_mode {gating!r} (expected 'on' or 'off')")

    clip = _require_dict(doc, "clip", path)
    _require_non_empty_str(clip, "path", path, "clip")
    _require_non_empty_str(clip, "name", path, "clip")
    if "ground_truth_path" in clip and clip["ground_truth_path"] is not None:
        _require_str(clip, "ground_truth_path", path, "clip")

    warmup = _require_dict(doc, "warmup", path)
    _require_number(warmup, "warmup_sec", path, "warmup", minimum=0.0)
    _require_non_empty_str(warmup, "method", path, "warmup")

    metrics = _require_dict(doc, "metrics", path)
    _require_int(metrics, "frames_produced", path, "metrics", minimum=1)
    _require_int(metrics, "frames_processed", path, "metrics", minimum=1)
    _require_number(metrics, "sustained_fps", path, "metrics", exclusive_minimum=0.0)
    _require_number(metrics, "wall_time_sec", path, "metrics", exclusive_minimum=0.0)
    _require_number(metrics, "cpu_time_sec", path, "metrics", minimum=0.0)
    _require_number(metrics, "process_cpu_pct", path, "metrics", minimum=0.0)
    _require_number(metrics, "host_cpu_total_pct", path, "metrics", minimum=0.0, maximum=100.0)

    per_core = _require_list(metrics, "cpu_per_core_pct", path, "metrics", min_items=1)
    for idx, entry in enumerate(per_core):
        if not isinstance(entry, dict):
            raise ReportError(f"{path}: metrics.cpu_per_core_pct[{idx}] must be an object")
        _require_int(entry, "core", path, f"metrics.cpu_per_core_pct[{idx}]", minimum=0)
        _require_number(entry, "util_pct", path, f"metrics.cpu_per_core_pct[{idx}]", minimum=0.0, maximum=100.0)

    _require_int(metrics, "peak_rss_kb", path, "metrics", minimum=0)
    rss_src = _require_non_empty_str(metrics, "peak_rss_source", path, "metrics")
    if rss_src not in ("proc_status_vmhwm", "engine_end_rss_fallback"):
        raise ReportError(f"{path}: invalid metrics.peak_rss_source {rss_src!r}")

    latency_ms = _require_dict(metrics, "latency_ms", path, "metrics")
    for stage in ("end_to_end", "stage1_capture", "stage2_inference", "stage3_output"):
        st = _require_dict(latency_ms, stage, path, "metrics.latency_ms")
        _require_int(st, "count", path, f"metrics.latency_ms.{stage}", minimum=0)
        for pct_key in ("min", "p50", "p95", "p99", "max"):
            _require_number(st, pct_key, path, f"metrics.latency_ms.{stage}", minimum=0.0)

    drops = _require_dict(metrics, "drops", path, "metrics")
    for drop_key in (
        "total",
        "pool_exhausted",
        "q1_overflow",
        "infer_error",
        "q2_overflow",
        "output_error",
        "shutdown",
        "tracks_capacity",
        "log_queue",
    ):
        _require_int(drops, drop_key, path, "metrics.drops", minimum=0)

    ocr = _require_dict(metrics, "ocr", path, "metrics")
    _require_int(ocr, "calls", path, "metrics.ocr", minimum=0)
    _require_int(ocr, "frames_processed", path, "metrics.ocr", minimum=1)
    _require_number(ocr, "calls_per_frame", path, "metrics.ocr", minimum=0.0)

    if "accuracy" not in metrics:
        raise ReportError(f"{path}: missing required field 'metrics.accuracy'")
    acc = metrics["accuracy"]
    if acc is not None:
        if not isinstance(acc, dict):
            raise ReportError(f"{path}: field 'metrics.accuracy' must be object or null")
        _require_int(acc, "matched", path, "metrics.accuracy", minimum=0)
        _require_int(acc, "total", path, "metrics.accuracy", minimum=0)
        _require_number(acc, "rate", path, "metrics.accuracy", minimum=0.0, maximum=1.0)
        plates = _require_list(acc, "observed_plates", path, "metrics.accuracy")
        for idx, plate in enumerate(plates):
            if not isinstance(plate, str):
                raise ReportError(f"{path}: metrics.accuracy.observed_plates[{idx}] must be string")

    _require_int(metrics, "jsonl_valid_lines", path, "metrics", minimum=0)


def _validate_verification_run(doc: dict[str, Any], path: Path) -> None:
    tool = _require_non_empty_str(doc, "tool", path)
    if tool not in ("sanitizers", "valgrind", "perf"):
        raise ReportError(f"{path}: invalid verification tool {tool!r}")
    status = _require_non_empty_str(doc, "status", path)
    if status not in ("pass", "fail"):
        raise ReportError(f"{path}: invalid status {status!r}")
    _require_int(doc, "project_findings_count", path, minimum=0)
    details = _require_dict(doc, "details", path)

    if tool == "sanitizers":
        runs = _require_list(details, "runs", path, "details", min_items=1)
        for idx, run in enumerate(runs):
            if not isinstance(run, dict):
                raise ReportError(f"{path}: details.runs[{idx}] must be an object")
            _require_non_empty_str(run, "preset", path, f"details.runs[{idx}]")
            _require_non_empty_str(run, "status", path, f"details.runs[{idx}]")
    elif tool == "valgrind":
        for k in ("unsuppressed_errors", "definite_leaks_bytes", "indirect_leaks_bytes", "suppressed_errors"):
            _require_int(details, k, path, "details", minimum=0)
        applied = _require_list(details, "applied_suppressions", path, "details")
        for idx, item in enumerate(applied):
            if not isinstance(item, dict):
                raise ReportError(f"{path}: details.applied_suppressions[{idx}] must be an object")
            _require_non_empty_str(item, "name", path, f"details.applied_suppressions[{idx}]")
            _require_int(item, "count", path, f"details.applied_suppressions[{idx}]", minimum=0)
    elif tool == "perf":
        _require_dict(details, "counters", path, "details")


def _check_finite_numbers(value: Any, source: Path, path: str = "$") -> None:
    if isinstance(value, bool):
        return
    if isinstance(value, float) and not math.isfinite(value):
        raise ReportError(f"{source}: non-finite number at {path}")
    if isinstance(value, dict):
        for k, v in value.items():
            _check_finite_numbers(v, source, f"{path}.{k}")
    elif isinstance(value, list):
        for i, item in enumerate(value):
            _check_finite_numbers(item, source, f"{path}[{i}]")


def load_results(results_dir: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    if not results_dir.exists() or not results_dir.is_dir():
        raise ReportError(f"Results directory does not exist: {results_dir}")

    json_files = sorted(results_dir.glob("*.json"))
    if not json_files:
        raise ReportError(f"No JSON result files found in {results_dir}")

    benchmarks: list[dict[str, Any]] = []
    verifications: list[dict[str, Any]] = []

    for path in json_files:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ReportError(f"{path}: invalid JSON ({exc})") from exc
        if not isinstance(doc, dict):
            raise ReportError(f"{path}: expected top-level JSON object")

        _check_finite_numbers(doc, path)
        schema_type = _require_non_empty_str(doc, "schema_type", path)
        _require_non_empty_str(doc, "schema_version", path)
        _require_non_empty_str(doc, "host_name", path)
        _require_non_empty_str(doc, "cpu_arch", path)
        _require_non_empty_str(doc, "timestamp_utc", path)
        _require_non_empty_str(doc, "reproduction_command", path)
        _validate_common_metadata(doc, path)

        doc["_source_file"] = path.name
        if schema_type == "benchmark_run":
            _validate_benchmark_run(doc, path)
            benchmarks.append(doc)
        elif schema_type == "verification_run":
            _validate_verification_run(doc, path)
            verifications.append(doc)
        else:
            raise ReportError(f"{path}: unsupported schema_type {schema_type!r}")

    return benchmarks, verifications


def _parse_justification(comment_line: str, source: Path, lineno: int) -> tuple[str, str]:
    m = re.match(r"^#\s*Justification:\s*(.+)$", comment_line.strip())
    if not m:
        raise ReportError(f"{source}:{lineno}: suppression rule missing adjacent '# Justification:' comment")
    text = m.group(1).strip()
    if "—" in text:
        lib, reason = [p.strip() for p in text.split("—", 1)]
    elif " - " in text:
        lib, reason = [p.strip() for p in text.split(" - ", 1)]
    elif ":" in text:
        lib, reason = [p.strip() for p in text.split(":", 1)]
    else:
        lib, reason = "third-party", text
    if not reason:
        raise ReportError(f"{source}:{lineno}: empty suppression justification")
    return lib, reason


def load_suppressions(suppressions_dir: Path) -> list[dict[str, str]]:
    if not suppressions_dir.exists() or not suppressions_dir.is_dir():
        raise ReportError(f"Suppressions directory does not exist: {suppressions_dir}")

    entries: list[dict[str, str]] = []
    for path in sorted(suppressions_dir.glob("*.supp")):
        lines = path.read_text(encoding="utf-8").splitlines()
        fname = path.name
        if fname == "valgrind.supp":
            i = 0
            last_comment = ""
            last_comment_line = 0
            while i < len(lines):
                stripped = lines[i].strip()
                if stripped.startswith("#"):
                    last_comment = stripped
                    last_comment_line = i + 1
                    i += 1
                    continue
                if stripped == "{":
                    lib, reason = _parse_justification(last_comment, path, last_comment_line or (i + 1))
                    i += 1
                    block_lines: list[str] = []
                    while i < len(lines) and lines[i].strip() != "}":
                        block_lines.append(lines[i].strip())
                        i += 1
                    if i >= len(lines):
                        raise ReportError(f"{path}: unclosed valgrind suppression block")
                    rule_name = block_lines[0] if block_lines else "<unnamed>"
                    body_text = "\n".join(block_lines)
                    if "edgealpr" in body_text.lower():
                        raise ReportError(f"{path}: project-code symbol suppressed in rule {rule_name!r}")
                    entries.append(
                        {
                            "file": fname,
                            "tool": "Valgrind memcheck",
                            "rule_name": rule_name,
                            "library": lib,
                            "justification": reason,
                        }
                    )
                    last_comment = ""
                i += 1
        else:
            tool_label = "LSan" if fname == "lsan.supp" else ("TSan" if fname == "tsan.supp" else fname)
            last_comment = ""
            last_comment_line = 0
            for idx, raw in enumerate(lines, 1):
                stripped = raw.strip()
                if not stripped:
                    continue
                if stripped.startswith("#"):
                    last_comment = stripped
                    last_comment_line = idx
                    continue
                if "edgealpr" in stripped.lower():
                    raise ReportError(f"{path}:{idx}: project-code symbol suppressed: {stripped!r}")
                lib, reason = _parse_justification(last_comment, path, last_comment_line or idx)
                entries.append(
                    {
                        "file": fname,
                        "tool": tool_label,
                        "rule_name": stripped,
                        "library": lib,
                        "justification": reason,
                    }
                )
                last_comment = ""
    return entries


def group_benchmarks(
    benchmarks: list[dict[str, Any]]
) -> tuple[dict[tuple[str, str], dict[str, dict[str, Any]]], list[str]]:
    grouped: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    superseded: list[str] = []
    for doc in benchmarks:
        key = (doc["host_name"], doc["backend"])
        mode = doc["gating_mode"]
        bucket = grouped.setdefault(key, {})
        if mode in bucket:
            prev = bucket[mode]
            if doc["timestamp_utc"] == prev["timestamp_utc"]:
                raise ReportError(
                    f"Duplicate benchmark runs for ({key[0]}, {key[1]}, gating={mode}) "
                    f"with identical timestamp {doc['timestamp_utc']}: "
                    f"{prev['_source_file']} vs {doc['_source_file']}"
                )
            if doc["timestamp_utc"] > prev["timestamp_utc"]:
                note = (
                    f"Benchmark ({key[0]}, {key[1]}, gating={mode}): selected `{doc['_source_file']}` "
                    f"({doc['timestamp_utc']}), superseded `{prev['_source_file']}` ({prev['timestamp_utc']})."
                )
                print(f"Warning: {note}", file=sys.stderr)
                superseded.append(note)
                bucket[mode] = doc
            else:
                note = (
                    f"Benchmark ({key[0]}, {key[1]}, gating={mode}): selected `{prev['_source_file']}` "
                    f"({prev['timestamp_utc']}), superseded `{doc['_source_file']}` ({doc['timestamp_utc']})."
                )
                print(f"Warning: {note}", file=sys.stderr)
                superseded.append(note)
        else:
            bucket[mode] = doc

    ordered: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
    for key in sorted(grouped.keys()):
        modes = grouped[key]
        for expected_mode in ("on", "off"):
            if expected_mode not in modes:
                print(
                    f"Warning: missing gating={expected_mode!r} benchmark JSON for "
                    f"({key[0]}, {key[1]}); rendering N/A",
                    file=sys.stderr,
                )
        ordered[key] = modes
    return ordered, sorted(superseded)


def group_verifications(
    verifications: list[dict[str, Any]]
) -> tuple[dict[str, dict[str, dict[str, Any]]], list[str]]:
    grouped: dict[str, dict[str, dict[str, Any]]] = {}
    superseded: list[str] = []
    for doc in verifications:
        host = doc["host_name"]
        tool = doc["tool"]
        bucket = grouped.setdefault(host, {})
        if tool in bucket:
            prev = bucket[tool]
            if doc["timestamp_utc"] == prev["timestamp_utc"]:
                raise ReportError(
                    f"Duplicate verification runs for ({host}, {tool}) "
                    f"with identical timestamp {doc['timestamp_utc']}"
                )
            if doc["timestamp_utc"] > prev["timestamp_utc"]:
                note = (
                    f"Verification ({host}, {tool}): selected `{doc['_source_file']}` "
                    f"({doc['timestamp_utc']}), superseded `{prev['_source_file']}` ({prev['timestamp_utc']})."
                )
                print(f"Warning: {note}", file=sys.stderr)
                superseded.append(note)
                bucket[tool] = doc
            else:
                note = (
                    f"Verification ({host}, {tool}): selected `{prev['_source_file']}` "
                    f"({prev['timestamp_utc']}), superseded `{doc['_source_file']}` ({doc['timestamp_utc']})."
                )
                print(f"Warning: {note}", file=sys.stderr)
                superseded.append(note)
        else:
            bucket[tool] = doc
    return {h: grouped[h] for h in sorted(grouped.keys())}, sorted(superseded)


def _fmt_num(val: Any, fmt: str = ".2f") -> str:
    if val is None:
        return "N/A"
    return format(val, fmt)


def _metric_val(run: dict[str, Any] | None, path: tuple[str, ...], fmt: str = ".2f") -> str:
    if run is None:
        return "N/A"
    cur: Any = run
    for p in path:
        if not isinstance(cur, dict) or p not in cur:
            return "N/A"
        cur = cur[p]
    return _fmt_num(cur, fmt)


BUILTIN_VALGRIND_SUPPRESSIONS: dict[str, tuple[str, str]] = {
    "dtv-addr-init": (
        "glibc (Valgrind default.supp)",
        "Dynamic linker (ld.so) thread-local storage DTV allocation in glibc suppressed by Valgrind built-in default.supp.",
    ),
}


def render_markdown(
    grouped_bench: dict[tuple[str, str], dict[str, dict[str, Any]]],
    grouped_verify: dict[str, dict[str, dict[str, Any]]],
    suppressions: list[dict[str, str]],
    superseded_notes: list[str] | None = None,
) -> str:
    lines: list[str] = []
    lines.append("# EdgeALPR Verification & Benchmark Report")
    lines.append("")
    lines.append(
        "Deterministic benchmark and verification summary rendered strictly from stored JSON "
        "results in `engine/bench/results/` and committed third-party suppression files in "
        "`engine/tests/suppressions/`."
    )
    lines.append("")

    # 1. Hardware & Software Versions Inventory
    host_meta: dict[str, dict[str, Any]] = {}
    for (host, _), modes in grouped_bench.items():
        sample = modes.get("on") or modes.get("off")
        if sample:
            host_meta[host] = sample
    for host, tools in grouped_verify.items():
        if host not in host_meta:
            for t in ("sanitizers", "valgrind", "perf"):
                if t in tools:
                    host_meta[host] = tools[t]
                    break

    lines.append("## Hardware & Software Versions")
    lines.append("")
    lines.append(
        "| Host | Arch | CPU | Cores | RAM (MiB) | OS | Kernel | Compiler | ONNX Runtime | GStreamer | Git Commit |"
    )
    lines.append("| --- | --- | --- | ---: | ---: | --- | --- | --- | --- | --- | --- |")
    for host in sorted(host_meta.keys()):
        doc = host_meta[host]
        hw = doc["hardware"]
        sw = doc["software"]
        lines.append(
            f"| `{host}` | `{doc['cpu_arch']}` | {hw['cpu_model']} | {hw['cpu_cores']} | {hw['ram_mb']} | "
            f"{sw['os']} | `{sw['kernel']}` | {sw['compiler']} | `{sw['onnxruntime_version']}` | "
            f"`{sw['gstreamer_version']}` | `{sw['git_commit']}` |"
        )
    lines.append("")

    # 2. Benchmark Results (One Section per Host / Backend)
    lines.append("## Benchmark Results")
    lines.append("")
    if not grouped_bench:
        lines.append("_No benchmark runs present._")
        lines.append("")
    for (host, backend), modes in grouped_bench.items():
        on_run = modes.get("on")
        off_run = modes.get("off")
        ref = on_run or off_run
        assert ref is not None
        lines.append(f"### Host `{host}` — Backend `{backend}` (`{ref['cpu_arch']}`)")
        lines.append("")
        lines.append(
            f"- **Test Clip**: `{ref['clip']['name']}` (`{ref['clip']['path']}`)  "
        )
        lines.append(
            f"- **Warm-up Excluded**: `{ref['warmup']['warmup_sec']} s` (`{ref['warmup']['method']}`)"
        )
        lines.append("")
        lines.append("| Metric | `ocr.gating: on` | `ocr.gating: off` |")
        lines.append("| --- | ---: | ---: |")

        def row(label: str, path: tuple[str, ...], fmt: str = ".2f", suffix: str = "") -> None:
            v_on = _metric_val(on_run, path, fmt)
            v_off = _metric_val(off_run, path, fmt)
            s_on = f"{v_on}{suffix}" if v_on != "N/A" else "N/A"
            s_off = f"{v_off}{suffix}" if v_off != "N/A" else "N/A"
            lines.append(f"| {label} | {s_on} | {s_off} |")

        row("Frames Produced", ("metrics", "frames_produced"), "d")
        row("Frames Processed", ("metrics", "frames_processed"), "d")
        row("Sustained FPS", ("metrics", "sustained_fps"), ".2f", " fps")
        row("Measured Wall Time", ("metrics", "wall_time_sec"), ".3f", " s")
        row("End-to-End Latency p50", ("metrics", "latency_ms", "end_to_end", "p50"), ".3f", " ms")
        row("End-to-End Latency p95", ("metrics", "latency_ms", "end_to_end", "p95"), ".3f", " ms")
        row("End-to-End Latency p99", ("metrics", "latency_ms", "end_to_end", "p99"), ".3f", " ms")
        row("Stage 1 (Capture) p50 / p95 / p99", ("metrics", "latency_ms", "stage1_capture", "p50"), ".3f", " ms")
        # Composite per-stage rows
        def stage_triple(label: str, stage: str) -> None:
            def fmt_triple(r: dict[str, Any] | None) -> str:
                if r is None:
                    return "N/A"
                st = r["metrics"]["latency_ms"][stage]
                return f"{st['p50']:.3f} / {st['p95']:.3f} / {st['p99']:.3f} ms"
            lines.append(f"| {label} | {fmt_triple(on_run)} | {fmt_triple(off_run)} |")

        lines.pop()  # Replace single Stage 1 line with full triple
        stage_triple("Stage 1 Capture (p50 / p95 / p99)", "stage1_capture")
        stage_triple("Stage 2 Inference (p50 / p95 / p99)", "stage2_inference")
        stage_triple("Stage 3 Output (p50 / p95 / p99)", "stage3_output")

        row("Process CPU Utilization", ("metrics", "process_cpu_pct"), ".2f", "%")
        row("Host CPU Utilization (All Cores Avg)", ("metrics", "host_cpu_total_pct"), ".2f", "%")
        row("Peak RSS (`VmHWM`)", ("metrics", "peak_rss_kb"), "d", " kB")
        row("Frame Drops (Pipeline Total)", ("metrics", "drops", "total"), "d")
        row("Tracker Capacity Drops", ("metrics", "drops", "tracks_capacity"), "d")
        row("Log Queue Drops", ("metrics", "drops", "log_queue"), "d")
        row("OCR Calls", ("metrics", "ocr", "calls"), "d")
        row("OCR Calls / Frame", ("metrics", "ocr", "calls_per_frame"), ".4f")

        def fmt_acc(r: dict[str, Any] | None) -> str:
            if r is None:
                return "N/A"
            acc = r["metrics"].get("accuracy")
            if not isinstance(acc, dict):
                return "N/A"
            return f"{acc['matched']}/{acc['total']} ({acc['rate'] * 100.0:.1f}%)"

        lines.append(f"| Plate Read Accuracy | {fmt_acc(on_run)} | {fmt_acc(off_run)} |")
        row("Valid JSONL Records", ("metrics", "jsonl_valid_lines"), "d")
        lines.append("")

        # Per-core CPU utilization table (accommodating arbitrary core counts)
        core_map_on = {c["core"]: c["util_pct"] for c in on_run["metrics"]["cpu_per_core_pct"]} if on_run else {}
        core_map_off = {c["core"]: c["util_pct"] for c in off_run["metrics"]["cpu_per_core_pct"]} if off_run else {}
        all_cores = sorted(set(core_map_on.keys()) | set(core_map_off.keys()))
        lines.append(f"#### Per-Core CPU Utilization (`{host}` / `{backend}`)")
        lines.append("")
        lines.append("| Core | `ocr.gating: on` (%) | `ocr.gating: off` (%) |")
        lines.append("| --- | ---: | ---: |")
        for core_id in all_cores:
            s_on = f"{core_map_on[core_id]:.2f}%" if core_id in core_map_on else "N/A"
            s_off = f"{core_map_off[core_id]:.2f}%" if core_id in core_map_off else "N/A"
            lines.append(f"| `cpu{core_id}` | {s_on} | {s_off} |")
        lines.append("")

    # 3. Verification Outcomes (Sanitizers, Valgrind, perf stat)
    lines.append("## Verification Outcomes (Sanitizers, Valgrind & `perf stat`)")
    lines.append("")
    if not grouped_verify:
        lines.append("_No verification summaries present._")
        lines.append("")
    for host, tools in grouped_verify.items():
        lines.append(f"### Host `{host}`")
        lines.append("")
        lines.append("| Check | Status | Project Findings | Details |")
        lines.append("| --- | --- | ---: | --- |")

        san = tools.get("sanitizers")
        if san:
            runs = san["details"].get("runs", [])
            summary = ", ".join(
                f"`{r['preset']}`={r['status']}" + (f" ({r['note']})" if r.get("note") else "")
                for r in runs
            )
            lines.append(
                f"| Sanitizers (ASan/UBSan/TSan) | **{san['status'].upper()}** | "
                f"{san['project_findings_count']} | {summary} |"
            )
        else:
            lines.append("| Sanitizers (ASan/UBSan/TSan) | N/A | N/A | Not archived on this host |")

        vg = tools.get("valgrind")
        if vg:
            d = vg["details"]
            lines.append(
                f"| Valgrind `memcheck` | **{vg['status'].upper()}** | "
                f"{vg['project_findings_count']} | "
                f"unsuppressed={d['unsuppressed_errors']}, "
                f"definite_leaks={d['definite_leaks_bytes']} B, "
                f"indirect_leaks={d['indirect_leaks_bytes']} B, "
                f"suppressed_third_party={d['suppressed_errors']} |"
            )
        else:
            lines.append("| Valgrind `memcheck` | N/A | N/A | Not archived on this host |")

        pf = tools.get("perf")
        if pf:
            c = pf["details"].get("counters", {})
            tc_ms = c.get("task_clock_ms")
            tc_str = f"{tc_ms:.3f} ms" if isinstance(tc_ms, (int, float)) else "N/A"
            lines.append(
                f"| `perf stat` (Hot Path) | **{pf['status'].upper()}** | "
                f"{pf['project_findings_count']} | "
                f"task_clock={tc_str}, context_switches={c.get('context_switches')}, "
                f"cycles={c.get('cycles')}, instructions={c.get('instructions')}, "
                f"IPC={c.get('ipc')}, cache_miss%={c.get('cache_miss_pct')}, "
                f"branch_miss%={c.get('branch_miss_pct')} |"
            )
        else:
            lines.append("| `perf stat` (Hot Path) | N/A | N/A | Not archived on this host |")
        lines.append("")

    # 4. Suppressed Third-Party Findings
    lines.append("## Suppressed Third-Party Findings")
    lines.append("")
    lines.append(
        "Project-code findings are fixed in source and never suppressed. Every suppression rule "
        "below targets third-party libraries only and carries a one-line justification."
    )
    lines.append("")

    # Collect Valgrind hit counts across archived valgrind summaries
    vg_hits: dict[str, list[str]] = {}
    for host, tools in grouped_verify.items():
        vg = tools.get("valgrind")
        if vg:
            for item in vg["details"].get("applied_suppressions", []):
                rule_name = item["name"]
                if "edgealpr" in rule_name.lower():
                    raise ReportError(f"Project-code symbol suppressed in Valgrind applied_suppressions: {rule_name!r}")
                vg_hits.setdefault(rule_name, []).append(f"{host}: {item['count']}")

    committed_rules = {sup["rule_name"] for sup in suppressions}
    all_supp_rows = list(suppressions)
    for rule_name in sorted(vg_hits.keys()):
        if rule_name not in committed_rules:
            lib, reason = BUILTIN_VALGRIND_SUPPRESSIONS.get(
                rule_name,
                (
                    "Third-party runtime (Valgrind default.supp)",
                    "Built-in Valgrind default.supp third-party system/runtime library suppression.",
                ),
            )
            all_supp_rows.append(
                {
                    "file": "valgrind default.supp",
                    "tool": "Valgrind memcheck",
                    "rule_name": rule_name,
                    "library": lib,
                    "justification": reason,
                }
            )

    lines.append("| File | Tool | Rule | Third-Party Library | Justification | Observed Hits |")
    lines.append("| --- | --- | --- | --- | --- | --- |")
    for sup in all_supp_rows:
        hits = ", ".join(vg_hits.get(sup["rule_name"], [])) or "—"
        lines.append(
            f"| `{sup['file']}` | {sup['tool']} | `{sup['rule_name']}` | "
            f"{sup['library']} | {sup['justification']} | {hits} |"
        )
    lines.append("")

    if superseded_notes:
        lines.append("### Superseded Duplicate Result Files")
        lines.append("")
        for note in superseded_notes:
            lines.append(f"- {note}")
        lines.append("")

    # 5. Reproduction Commands & Raspberry Pi 5 Prerequisites
    lines.append("## Reproduction Commands")
    lines.append("")
    lines.append("### Raspberry Pi 5 Prerequisites")
    lines.append("")
    lines.append("```bash")
    lines.append(
        "sudo apt-get update && sudo apt-get install -y \\\n"
        "  cmake g++ pkg-config python3 valgrind linux-perf \\\n"
        "  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \\\n"
        "  gstreamer1.0-tools gstreamer1.0-plugins-base gstreamer1.0-plugins-good gstreamer1.0-libav"
    )
    lines.append("sudo sysctl -w kernel.perf_event_paranoid=1")
    lines.append("```")
    lines.append("")
    lines.append("### Build, Benchmark, Verification & Report Commands")
    lines.append("")
    lines.append("```bash")
    lines.append("# 1. Build release engine & run CTest suite")
    lines.append("./engine/scripts/test.sh release-ort-gst")
    lines.append("")
    lines.append("# 2. Run unattended dual-mode (ocr.gating on/off) benchmark")
    lines.append(
        "./scripts/bench.sh --config engine/bench/bench_config.json "
        "--video engine/bench/bench_clip.mkv --ground-truth engine/bench/ground_truth.json "
        "--warmup-sec 5 --out-dir engine/bench/results"
    )
    lines.append("")
    lines.append("# 3. Run sanitizer, Valgrind memcheck, and perf stat verification")
    lines.append("./scripts/verify.sh sanitizers --out-dir engine/bench/results")
    lines.append("./scripts/verify.sh valgrind --duration-sec 3 --out-dir engine/bench/results")
    lines.append("./scripts/verify.sh perf --video engine/bench/bench_clip.mkv --duration-sec 5 --out-dir engine/bench/results")
    lines.append("")
    lines.append("# 4. Regenerate this report from stored JSON (zero rebuilds)")
    lines.append(
        "python3 ./scripts/render_report.py "
        "--results-dir engine/bench/results "
        "--suppressions-dir engine/tests/suppressions "
        "--output docs/benchmark-report.md"
    )
    lines.append("```")
    lines.append("")

    recorded_cmds: list[tuple[str, str, str]] = []
    seen_cmds: set[tuple[str, str, str]] = set()
    for (host, backend), modes in grouped_bench.items():
        for mode in ("on", "off"):
            run = modes.get(mode)
            if run:
                item = (host, f"benchmark ({backend})", run["reproduction_command"])
                if item not in seen_cmds:
                    seen_cmds.add(item)
                    recorded_cmds.append(item)
    for host, tools in grouped_verify.items():
        for tool in ("sanitizers", "valgrind", "perf"):
            v = tools.get(tool)
            if v:
                item = (host, f"verify ({tool})", v["reproduction_command"])
                if item not in seen_cmds:
                    seen_cmds.add(item)
                    recorded_cmds.append(item)
    if recorded_cmds:
        lines.append("### Recorded Per-Host Commands")
        lines.append("")
        lines.append("| Host | Run | Recorded Command |")
        lines.append("| --- | --- | --- |")
        for host, category, cmd in sorted(recorded_cmds):
            lines.append(f"| `{host}` | {category} | `{cmd}` |")
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="Render EdgeALPR benchmark & verification report")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--suppressions-dir", type=Path, default=DEFAULT_SUPPRESSIONS_DIR)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)

    try:
        benchmarks, verifications = load_results(args.results_dir)
        suppressions = load_suppressions(args.suppressions_dir)
        grouped_bench, bench_superseded = group_benchmarks(benchmarks)
        grouped_verify, verify_superseded = group_verifications(verifications)
        md = render_markdown(
            grouped_bench,
            grouped_verify,
            suppressions,
            superseded_notes=sorted(bench_superseded + verify_superseded),
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(md, encoding="utf-8")
        print(f"Rendered {args.output} ({len(grouped_bench)} host/backend benchmark group(s))")
        return 0
    except ReportError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

#!/usr/bin/env python3
"""Benchmark & JSONL schema validation runner for EdgeALPR gating 'on' vs 'off'."""

from __future__ import annotations

import argparse
import copy
import glob
import json
import math
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

DEFAULT_SCHEMA_PATH = (
    Path(__file__).resolve().parents[2] / "contracts" / "external-outputs" / "log_record.schema.json"
)


def _validate_against_schema_stdlib(doc: Any, schema: dict[str, Any], path: str = "$") -> list[str]:
    errors: list[str] = []
    expected_type = schema.get("type")
    if expected_type == "object":
        if not isinstance(doc, dict):
            return [f"{path}: expected object"]
    elif expected_type == "string":
        if not isinstance(doc, str):
            return [f"{path}: expected string"]
    elif expected_type == "integer":
        if isinstance(doc, bool) or not isinstance(doc, int):
            return [f"{path}: expected integer"]
    elif expected_type == "number":
        if isinstance(doc, bool) or not isinstance(doc, (int, float)) or not math.isfinite(doc):
            return [f"{path}: expected finite number"]

    if "enum" in schema and doc not in schema["enum"]:
        errors.append(f"{path}: value {doc!r} not in {schema['enum']}")

    if isinstance(doc, str):
        if "minLength" in schema and len(doc) < schema["minLength"]:
            errors.append(f"{path}: length {len(doc)} < minLength {schema['minLength']}")
        if "maxLength" in schema and len(doc) > schema["maxLength"]:
            errors.append(f"{path}: length {len(doc)} > maxLength {schema['maxLength']}")
        if "pattern" in schema and re.fullmatch(schema["pattern"], doc) is None:
            errors.append(f"{path}: {doc!r} does not match pattern {schema['pattern']!r}")

    if not isinstance(doc, bool) and isinstance(doc, (int, float)):
        if "minimum" in schema and doc < schema["minimum"]:
            errors.append(f"{path}: {doc} < minimum {schema['minimum']}")
        if "maximum" in schema and doc > schema["maximum"]:
            errors.append(f"{path}: {doc} > maximum {schema['maximum']}")

    if isinstance(doc, dict):
        for req in schema.get("required", []):
            if req not in doc:
                errors.append(f"{path}: missing required key {req!r}")
        props = schema.get("properties", {})
        forbid_add = schema.get("additionalProperties") is False
        for key, val in doc.items():
            if key in props:
                errors.extend(_validate_against_schema_stdlib(val, props[key], f"{path}.{key}"))
            elif forbid_add:
                errors.append(f"{path}: unexpected property {key!r}")
    return errors


def load_schema_validator(schema_path: Path):
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    try:
        import jsonschema  # type: ignore

        validator = jsonschema.Draft202012Validator(
            schema, format_checker=jsonschema.FormatChecker()
        )

        def _validate(doc: Any) -> list[str]:
            return [err.message for err in validator.iter_errors(doc)]

        return _validate
    except ImportError:
        return lambda doc: _validate_against_schema_stdlib(doc, schema)


def validate_jsonl_files(paths: list[Path], schema_path: Path) -> tuple[int, list[dict[str, Any]], list[str]]:
    validate = load_schema_validator(schema_path)
    total_lines = 0
    records: list[dict[str, Any]] = []
    errors: list[str] = []

    for path in paths:
        if not path.exists():
            continue
        with path.open("r", encoding="utf-8") as fh:
            for lineno, raw in enumerate(fh, start=1):
                line = raw.strip()
                if not line:
                    continue
                total_lines += 1
                try:
                    doc = json.loads(line)
                except json.JSONDecodeError as exc:
                    errors.append(f"{path}:{lineno}: malformed JSON: {exc}")
                    continue
                errs = validate(doc)
                if errs:
                    errors.append(f"{path}:{lineno}: {'; '.join(errs)}")
                else:
                    records.append(doc)
    return total_lines, records, errors


def collect_log_files(base_log: Path) -> list[Path]:
    files = [base_log]
    rotated = sorted(Path(p) for p in glob.glob(f"{base_log}.*"))
    files.extend(rotated)
    return files


def load_ground_truth(gt_path: Path) -> list[str]:
    data = json.loads(gt_path.read_text(encoding="utf-8"))
    if isinstance(data, list):
        return [str(x) for x in data]
    if isinstance(data, dict) and "plates" in data and isinstance(data["plates"], list):
        return [str(x) for x in data["plates"]]
    raise ValueError(f"Unsupported ground-truth JSON format in {gt_path}")


def compute_accuracy(gt_plates: list[str], records: list[dict[str, Any]]) -> dict[str, Any]:
    observed = {r["plate_text"] for r in records if isinstance(r.get("plate_text"), str)}
    matched = sum(1 for plate in gt_plates if plate in observed)
    total = len(gt_plates)
    rate = (matched / total) if total > 0 else 0.0
    return {"matched": matched, "total": total, "rate": rate}


def run_mode(
    mode: str,
    engine_bin: Path,
    base_cfg: dict[str, Any],
    out_dir: Path,
    schema_path: Path,
    video_override: str | None,
    intra_op_threads: int,
    duration_sec: int | None,
    gt_plates: list[str] | None,
) -> dict[str, Any]:
    cfg = copy.deepcopy(base_cfg)
    cfg.setdefault("ocr", {})
    cfg["ocr"]["gating"] = mode

    if video_override:
        cap = cfg.get("capture", cfg.get("camera", {}))
        cap["source"] = "file"
        cap["file_path"] = video_override

    log_path = out_dir / f"plates_gating_{mode}.jsonl"
    for existing in collect_log_files(log_path):
        existing.unlink(missing_ok=True)

    cfg["logging"]["path"] = str(log_path)
    cfg_path = out_dir / f"config_gating_{mode}.json"
    bench_path = out_dir / f"bench_gating_{mode}.json"
    cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    cmd = [
        str(engine_bin),
        "--config",
        str(cfg_path),
        "--intra-op-threads",
        str(intra_op_threads),
        "--benchmark-out",
        str(bench_path),
    ]
    if duration_sec is not None:
        cmd.extend(["--duration-sec", str(duration_sec)])

    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if proc.returncode != 0:
        raise RuntimeError(
            f"edgealpr_engine failed in gating={mode} (rc={proc.returncode}):\n{proc.stderr}"
        )

    bench = json.loads(bench_path.read_text(encoding="utf-8"))
    total_lines, records, schema_errors = validate_jsonl_files(
        collect_log_files(log_path), schema_path
    )
    if schema_errors:
        raise RuntimeError(
            f"JSONL schema validation failed for gating={mode}:\n" + "\n".join(schema_errors[:10])
        )

    if gt_plates is not None:
        bench["accuracy"] = compute_accuracy(gt_plates, records)
    bench["jsonl_valid_lines"] = total_lines
    bench_path.write_text(json.dumps(bench, indent=2) + "\n", encoding="utf-8")
    return bench


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="EdgeALPR gating benchmark & JSONL validator")
    parser.add_argument("--schema", type=Path, default=DEFAULT_SCHEMA_PATH)
    parser.add_argument("--validate-only", nargs="+", type=Path, help="Validate JSONL files and exit")
    parser.add_argument("--engine-bin", type=Path, help="Path to edgealpr_engine executable")
    parser.add_argument("--config-base", type=Path, help="Base runtime config JSON")
    parser.add_argument("--out-dir", type=Path, help="Output directory for bench JSON & logs")
    parser.add_argument("--video", type=str, default=None, help="Optional video file path override")
    parser.add_argument("--ground-truth", type=Path, default=None, help="Ground truth plates JSON")
    parser.add_argument("--intra-op-threads", type=int, default=1)
    parser.add_argument("--duration-sec", type=int, default=None)
    args = parser.parse_args(argv)

    if args.validate_only:
        total, _, errors = validate_jsonl_files(args.validate_only, args.schema)
        if errors:
            for err in errors:
                print(err, file=sys.stderr)
            return 1
        print(f"VALID: {total} JSONL record(s) matched {args.schema}")
        return 0

    if not args.engine_bin or not args.config_base or not args.out_dir:
        parser.error("--engine-bin, --config-base, and --out-dir are required unless --validate-only")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    base_cfg = json.loads(args.config_base.read_text(encoding="utf-8"))
    gt_plates = load_ground_truth(args.ground_truth) if args.ground_truth else None

    results = []
    for mode in ("on", "off"):
        results.append(
            run_mode(
                mode=mode,
                engine_bin=args.engine_bin,
                base_cfg=base_cfg,
                out_dir=args.out_dir,
                schema_path=args.schema,
                video_override=args.video,
                intra_op_threads=args.intra_op_threads,
                duration_sec=args.duration_sec,
                gt_plates=gt_plates,
            )
        )

    print("mode | frames | ocr_calls | ocr/frame | cpu_sec | wall_sec | cpu_% | acc | jsonl_lines")
    for r in results:
        acc = r["accuracy"]["rate"] if isinstance(r.get("accuracy"), dict) else None
        acc_str = f"{acc:.3f}" if acc is not None else "n/a"
        print(
            f"{r['mode']:>4} | {r['frames_processed']:>6} | {r['ocr_calls']:>9} | "
            f"{r['ocr_calls_per_frame']:>9.4f} | {r['cpu_time_sec']:>7.3f} | "
            f"{r['wall_time_sec']:>8.3f} | {r['cpu_utilization_pct']:>5.1f} | "
            f"{acc_str:>4} | {r['jsonl_valid_lines']}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))

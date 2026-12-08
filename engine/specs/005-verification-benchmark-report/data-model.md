# Phase 1 Data Model: Verification Layer and Reproducible Benchmark Report

**Feature**: `005-verification-benchmark-report` | **Date**: 2026-12-09

## 1. Engine Shutdown Metrics JSON (`--metrics-json <path>`)

Serialized once at shutdown in `engine/src/main.cpp` from `edgealpr::core::PipelineMetrics` after `pipeline->stop()`, matching `PipelineMetrics::format_shutdown_report()` 1:1.

| Field | Type | Description |
| --- | --- | --- |
| `run_context.mode` | `string` (`"on"` \| `"off"`) | Effective `ocr.gating` mode |
| `run_context.backend` | `string` | Configured backend (`"onnxruntime"`, `"fake"`, etc.) |
| `run_context.video_path` | `string` | File path or source identifier |
| `frames.produced` | `uint64` | Total frames produced by Stage 1 |
| `frames.processed` | `uint64` | Total frames completed in Stage 3 |
| `frames.dropped_total` | `uint64` | Sum of all frame drop reasons |
| `frames.dropped_pool_exhausted` | `uint64` | Frame pool exhaustion drops |
| `frames.dropped_q1_overflow` | `uint64` | Q1 (`capture -> inference`) drop-oldest evictions |
| `frames.dropped_infer_error` | `uint64` | Stage 2 inference/pool errors |
| `frames.dropped_q2_overflow` | `uint64` | Q2 (`inference -> output`) drop-oldest evictions |
| `frames.dropped_output_error` | `uint64` | Stage 3 sink write failures |
| `frames.dropped_shutdown` | `uint64` | Frames evicted during shutdown drain |
| `frames.accounting_ok` | `bool` | `produced == processed + dropped_total` |
| `buffer_pool.capacity` | `uint64` | Preallocated frame pool slot count |
| `buffer_pool.in_use_at_shutdown` | `uint64` | Must equal `0` at clean shutdown |
| `capture.errors` | `uint64` | Source capture errors |
| `capture.retries` | `uint64` | Source retry attempts |
| `memory_rss_kb.start_kb` | `uint64` | RSS at `Pipeline::start()` |
| `memory_rss_kb.end_kb` | `uint64` | RSS at `Pipeline::stop()` |
| `memory_rss_kb.delta_kb` | `int64` | Signed RSS delta (`end_kb - start_kb`) |
| `queues.<name>` | `object` | For `q1_cap_to_infer`, `q2_infer_to_out`, `q_log_writer`: `{enqueued, dequeued, dropped, depth_final, depth_peak, capacity}` |
| `alpr.ocr_calls` | `uint64` | Total OCR inferences executed |
| `alpr.ocr_calls_per_frame` | `number` | `ocr_calls / frames_processed` (`0.0` if `0`) |
| `alpr.tracks_created` | `uint64` | Total tentative tracks created |
| `alpr.tracks_confirmed` | `uint64` | Total confirmed tracks |
| `alpr.tracks_expired` | `uint64` | Total expired tracks |
| `alpr.tracks_dropped_capacity` | `uint64` | Detections dropped due to full track table |
| `log_writer.records_written` | `uint64` | JSONL records persisted to disk |
| `log_writer.records_dropped` | `uint64` | JSONL records dropped at `q_log_writer` |
| `log_writer.write_errors` | `uint64` | Log file write/rotation I/O errors |
| `process_timing.cpu_time_sec` | `number` | Process CPU seconds (`CLOCK_PROCESS_CPUTIME_ID`) |
| `process_timing.wall_time_sec` | `number` | Pipeline wall-clock seconds (`steady_clock`) |
| `latency_us.<stage>` | `object` | For `stage1_capture`, `stage2_inference`, `stage3_output`, `end_to_end`: `{count, min_us, p50_us, p95_us, p99_us, max_us}` |

**Invariants**: `frames.accounting_ok == true` and `buffer_pool.in_use_at_shutdown == 0`.

---

## 2. Benchmark Run Result (`schema_type: "benchmark_run"`)

Stored in `engine/bench/results/bench_<host_name>_<backend>_gating-<on|off>.json` and validated against `contracts/benchmark-result.schema.json`.

| Field | Type | Validation / Notes |
| --- | --- | --- |
| `schema_type` | `string` | Constant `"benchmark_run"` |
| `schema_version` | `string` | `"1.0.0"` |
| `host_name` | `string` | Required non-empty identity tag (e.g., `"pi5-edge"`, `"workstation-x64"`) |
| `cpu_arch` | `string` | Required non-empty (`uname -m`, e.g., `"aarch64"`, `"x86_64"`) |
| `backend` | `string` | Required non-empty (`"onnxruntime"`, future `"tensorrt"`, etc.) |
| `gating_mode` | `string` | `"on"` \| `"off"` |
| `timestamp_utc` | `string` | ISO-8601 UTC timestamp (`YYYY-MM-DDTHH:MM:SSZ`) |
| `reproduction_command` | `string` | Exact command to reproduce the run |
| `hardware` | `object` | `{cpu_model, cpu_cores, ram_mb}` |
| `software` | `object` | `{os, kernel, compiler, onnxruntime_version, gstreamer_version, git_commit}` |
| `clip` | `object` | `{path, name, ground_truth_path}` |
| `warmup` | `object` | `{warmup_sec, method}` (`warmup_sec >= 0`) |
| `metrics.frames_produced` | `uint64` | `>= 1` |
| `metrics.frames_processed` | `uint64` | `>= 1` (fails benchmark if `0` after warm-up) |
| `metrics.sustained_fps` | `number` | `frames_processed / wall_time_sec` (`> 0`) |
| `metrics.wall_time_sec` | `number` | `> 0` |
| `metrics.cpu_time_sec` | `number` | `>= 0` |
| `metrics.process_cpu_pct` | `number` | `(cpu_time_sec / wall_time_sec) * 100.0` |
| `metrics.host_cpu_total_pct` | `number` | Overall `/proc/stat` utilization `[0, 100]` |
| `metrics.cpu_per_core_pct` | `array` | Non-empty list of `{core: int, util_pct: number}` for `cpu0..cpuN-1` |
| `metrics.peak_rss_kb` | `uint64` | Max `VmHWM` observed via `/proc/<pid>/status` |
| `metrics.peak_rss_source` | `string` | `"proc_status_vmhwm"` \| `"engine_end_rss_fallback"` |
| `metrics.latency_ms.<stage>` | `object` | `end_to_end`, `stage1_capture`, `stage2_inference`, `stage3_output`; each `{count, min, p50, p95, p99, max}` in milliseconds |
| `metrics.drops` | `object` | `{total, pool_exhausted, q1_overflow, infer_error, q2_overflow, output_error, shutdown, tracks_capacity, log_queue}` |
| `metrics.ocr` | `object` | `{calls, frames_processed, calls_per_frame}` |
| `metrics.accuracy` | `object \| null` | `{matched, total, rate, observed_plates}` when ground truth supplied |
| `metrics.jsonl_valid_lines` | `uint64` | Count of schema-valid JSONL lines emitted during measured run |

---

## 3. Verification Outcome Summary (`schema_type: "verification_run"`)

Stored in `engine/bench/results/verify_<host_name>_<tool>.json` and validated against `contracts/verification-result.schema.json`.

| Field | Type | Validation / Notes |
| --- | --- | --- |
| `schema_type` | `string` | Constant `"verification_run"` |
| `schema_version` | `string` | `"1.0.0"` |
| `host_name` | `string` | Required non-empty identity tag |
| `cpu_arch` | `string` | Required non-empty |
| `tool` | `string` | `"sanitizers"` \| `"valgrind"` \| `"perf"` |
| `status` | `string` | `"pass"` \| `"fail"` |
| `timestamp_utc` | `string` | ISO-8601 UTC timestamp |
| `reproduction_command` | `string` | Exact command to reproduce the verification pass |
| `hardware` | `object` | `{cpu_model, cpu_cores, ram_mb}` |
| `software` | `object` | `{os, kernel, compiler, onnxruntime_version, gstreamer_version, git_commit}` |
| `project_findings_count` | `uint64` | Required `0` when `status == "pass"` |
| `details` | `object` | Tool-specific payload below |

- **`tool == "sanitizers"`**: `details.runs` = array of `{preset, sanitizers, status, exit_code, duration_sec, suppression_file}`.
- **`tool == "valgrind"`**: `details` = `{preset, clip, duration_sec, unsuppressed_errors, definite_leaks_bytes, indirect_leaks_bytes, suppressed_errors, suppression_file, applied_suppressions: [{name, count}]}`.
- **`tool == "perf"`**: `details` = `{preset, clip, perf_event_paranoid, counters: {task_clock_ms, context_switches, cpu_migrations, page_faults, cycles, instructions, ipc, branches, branch_misses, branch_miss_pct, cache_references, cache_misses, cache_miss_pct}, perf_record_file}`.

---

## 4. Third-Party Suppression Entry

Parsed directly from committed `*.supp` files in `engine/tests/suppressions/`:
- **Valgrind (`valgrind.supp`)**: block `{ <rule_name> ... }` immediately preceded by `# Justification: <library> — <one-line explanation>`.
- **LSan (`lsan.supp`)**: `leak:<pattern>` immediately preceded by `# Justification: <library> — <one-line explanation>`.
- **TSan (`tsan.supp`)**: `race:<pattern>` / `deadlock:<pattern>` immediately preceded by `# Justification: <library> — <one-line explanation>`.

**Validation Rules**:
1. Every active suppression rule MUST have an adjacent `# Justification:` comment; missing justification fails report generation / verification.
2. No rule body may reference any `edgealpr` symbol or source file; any match fails validation.

---

## 5. Report Grouping & Rendering Rules

1. Discover all `*.json` files in `--results-dir` (sorted lexicographically by filename for deterministic parsing).
2. Partition into `benchmark_run` and `verification_run` records; fail exit `1` on invalid JSON or missing required identity fields.
3. Group `benchmark_run` records by `(host_name, backend)` sorted ascending.
4. For each `(host_name, backend, gating_mode)` slot, if duplicates exist, select the record with greatest `timestamp_utc` (failing exit `1` on exact timestamp tie).
5. If only one of `"on"` or `"off"` exists for a `(host_name, backend)` group, emit a warning to `stderr` and render `"N/A"` in the missing mode's column.
6. Render `docs/benchmark-report.md` without wall-clock generation timestamps so repeated runs on identical inputs are byte-identical.

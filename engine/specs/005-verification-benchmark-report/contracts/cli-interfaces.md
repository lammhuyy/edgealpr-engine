# CLI & Script Interface Contracts

**Feature**: `005-verification-benchmark-report` | **Date**: 2026-12-09

## 1. `edgealpr_engine --metrics-json <path>`

- **Flag**: `--metrics-json <path>` (optional, repeatable-safe last-wins or single non-empty path).
- **Startup validation**: Missing argument or empty string prints diagnostic to `stderr` and exits `1`.
- **Shutdown behavior**: Immediately after `pipeline->stop()` and `metrics.format_shutdown_report()`, serializes `PipelineMetrics` to `<path>` via `nlohmann/json` (`indent=2`). Failure to open/write exits `2`.
- **Invariants**: Zero other behavioral changes to `edgealpr_engine`; `--benchmark-out <path>` remains intact.

## 2. `scripts/bench.sh`

Single unattended command running the full demo pipeline (file source, fixed test video, fixed config, ONNX Runtime backend) in both `ocr.gating: "on"` and `ocr.gating: "off"` modes.

- **Synopsis**:
  ```bash
  ./scripts/bench.sh \
    [--config <path>] \
    [--video <path>] \
    [--ground-truth <path>] \
    [--out-dir <dir>] \
    [--engine-bin <path>] \
    [--warmup-sec <int>] \
    [--duration-sec <int>] \
    [--intra-op-threads <int>] \
    [--host-name <name>] \
    [--backend <name>]
  ```
- **Defaults**:
  - `--config`: `engine/bench/bench_config.json`
  - `--video`: `engine/tests/fixtures/tiny_test_clip.mkv` (overridable; production Pi 5 run passes full test clip)
  - `--ground-truth`: `engine/bench/ground_truth.json` (if present; overridable)
  - `--out-dir`: `engine/bench/results`
  - `--engine-bin`: auto-detected (`engine/build/release-ort-gst/edgealpr_engine` or `engine/build/release-ort/edgealpr_engine`, overridable)
  - `--warmup-sec`: `5`
  - `--intra-op-threads`: `1`
  - `--host-name`: `$(hostname -s)`
  - `--backend`: `"onnxruntime"`
- **Execution contract**:
  1. Validates required binary, config, video, and SDK `LD_LIBRARY_PATH` before running.
  2. For each mode in `("on", "off")`:
     - Generates isolated temporary runtime config (`ocr.gating = <mode>`, isolated `logging.path`, `capture.source = "file"`, `capture.file_path = <video>`).
     - Runs warm-up pass when `--warmup-sec > 0` (`--duration-sec ${WARMUP_SEC}`, discarding output to scratch).
     - Runs measured pass with `--metrics-json <tmp_metrics.json>`, capturing `/proc/stat` snapshots before/after and polling `/proc/<pid>/status` `VmHWM` every `100ms`.
     - Fails non-zero if `frames_processed == 0` or `wall_time_sec <= 0` or `accounting_ok != true` or JSONL schema validation fails.
     - Computes per-core CPU utilization, sustained FPS, latency percentiles in ms, OCR ratio, and ground-truth accuracy (if `--ground-truth` exists).
     - Writes `bench_<host_name>_<backend>_gating-<mode>.json` conforming to `contracts/benchmark-result.schema.json`.

## 3. `scripts/verify.sh`

Single verification entrypoint supporting `sanitizers`, `valgrind`, `perf`, or `all`.

- **Synopsis**:
  ```bash
  ./scripts/verify.sh <sanitizers|valgrind|perf|all> \
    [--out-dir <dir>] \
    [--engine-bin <path>] \
    [--video <path>] \
    [--config <path>] \
    [--duration-sec <int>] \
    [--host-name <name>] \
    [--with-tsan-ort] \
    [--record]
  ```
- **Subcommands**:
  - `sanitizers`: Delegates exclusively to `engine/scripts/test.sh <preset>` for `asan-ubsan-ort`, `asan-ubsan-gst` (if GStreamer dev packages are present), `tsan`, and optionally `tsan-ort` (`--with-tsan-ort`). Exports `LSAN_OPTIONS=suppressions=...` and `TSAN_OPTIONS=suppressions=...` pointing to `engine/tests/suppressions/`. Writes `verify_<host>_sanitizers.json`.
  - `valgrind`: Verifies `valgrind` installed; runs `valgrind --tool=memcheck --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect --track-origins=yes --error-exitcode=1 --suppressions=engine/tests/suppressions/valgrind.supp --xml=yes --xml-file=<tmp.xml>` on a short bounded clip (`--duration-sec 3` default). Parses XML errors, leaks, and `<suppcounts>`. Writes `verify_<host>_valgrind.json`.
  - `perf`: Verifies `perf` installed and checks `/proc/sys/kernel/perf_event_paranoid` / counter accessibility; fails loudly with `sysctl` remediation if blocked. Runs `perf stat -x, -o <tmp.csv> -e task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,branches,branch-misses,cache-references,cache-misses`. Optional `--record` captures `perf record -F 99 -g` to scratch/artifact without flame-graph tooling. Writes `verify_<host>_perf.json`.
  - `all`: Executes `sanitizers`, `valgrind`, and `perf` sequentially, failing non-zero if any subcommand fails.

## 4. `scripts/render_report.py`

Stdlib-only Python 3 script rendering stored JSON results and suppression files into `docs/benchmark-report.md`.

- **Synopsis**:
  ```bash
  python3 scripts/render_report.py \
    [--results-dir engine/bench/results] \
    [--suppressions-dir engine/tests/suppressions] \
    [--output docs/benchmark-report.md]
  ```
- **Exit codes**:
  - `0`: Report rendered cleanly.
  - `1`: Missing/empty results directory, malformed JSON, missing required identity tags, duplicate `(host_name, backend, gating_mode)` with identical timestamp, or invalid/project-code suppression entry.

## 5. `engine/scripts/test.sh` (Portable Defaults Enhancement)

Preserves existing CLI (`./scripts/test.sh <preset>`) and `ONNXRUNTIME_ROOT` / `EDGEALPR_GOLDEN_FIXTURE_DIR` env overrides, while resolving defaults dynamically relative to the repo root and `uname -m` (`onnxruntime-aarch64` on `aarch64`, `onnxruntime-x64` on `x86_64`).

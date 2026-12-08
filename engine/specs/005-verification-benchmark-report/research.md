# Phase 0 Research: Verification Layer and Reproducible Benchmark Report

**Feature**: `005-verification-benchmark-report` | **Date**: 2026-12-09

## Research Decisions

### R1 — Machine-Readable Shutdown Metrics (`--metrics-json <path>`)

- **Decision**: Add an optional `--metrics-json <path>` CLI argument in `engine/src/main.cpp` that serializes the complete `edgealpr::core::PipelineMetrics` snapshot using the existing `nlohmann/json` dependency immediately after `pipeline->stop()` completes. Preserve `--benchmark-out <path>` untouched for backward compatibility with feature `004-alpr-tracking-ocr-logging`, and make zero changes to hot-path code or `edgealpr_core`.
- **Rationale**: Inspection of `engine/src/main.cpp` (`write_benchmark_json`) and `engine/src/core/metrics.cpp` (`format_shutdown_report`) shows `--benchmark-out` currently omits `stage1_capture`, `stage3_output`, and `end_to_end` latency histograms (note that `Pipeline::run_output` already records `end_to_end` from `frame.capture_ts_monotonic_ns`), full per-reason drop counts (`pool_exhausted`, `q1_overflow`, `infer_error`, `q2_overflow`, `output_error`, `shutdown`), queue depths/peaks (`q1`, `q2`, `log_queue`), `capture_errors`/`capture_retries`, `tracks_created`/`tracks_expired`, `log_write_errors`, `accounting_ok`, and `pool_in_use_at_shutdown`. Adding `--metrics-json` in `main.cpp` provides exact 1:1 machine-readable parity with `format_shutdown_report()` with zero new C++ dependencies and keeps `edgealpr_core` JSON-free.
- **Alternatives considered**:
  - *Parsing `stderr` output of `format_shutdown_report()`*: Brittle across formatting updates and extra `stderr` diagnostics from GStreamer or ONNX Runtime.
  - *Mutating `--benchmark-out` JSON layout in place*: Risks breaking existing feature `004` scripts/tests (`benchmark_alpr.py`, `test_onnxruntime_startup_and_pipeline`).
  - *Adding `nlohmann/json` directly to `edgealpr_core`*: Violates `edgealpr_core` JSON-free architectural isolation (`CMakeLists.txt`).

### R2 — Warm-Up Exclusion Without Changing Engine Hot-Path Behavior

- **Decision**: `scripts/bench.sh` executes an untimed warm-up pass (`--duration-sec ${WARMUP_SEC}`, default `5`, writing temporary logs/metrics to a discarded scratch directory) immediately prior to each mode's measured run, and validates that the measured steady-state run processes `frames_processed > 0` and `wall_time_sec > 0` (failing loudly with non-zero exit if the clip is shorter than or equal to the warm-up window when duration is inspectable, or if zero steady-state frames are measured). `/proc/stat` CPU sampling and `VmHWM` polling run exclusively across the measured pass.
- **Rationale**: Preserves the strict requirement of no other engine behavior changes beyond `--metrics-json`, warms OS page cache (video file, ONNX model weights, shared libraries) and Raspberry Pi 5 CPU frequency governors before timing begins, and keeps plate read accuracy deterministic across the entire fixed test clip without discarding early-clip plates. Moreover, `Pipeline::start()` already starts histograms and wall/CPU timers after model loading and buffer preallocation finish.
- **Alternatives considered**:
  - *Adding `--warmup-sec` / `--warmup-frames` inside `Pipeline`*: Alters hot-path thread logic beyond `--metrics-json` and would discard early-clip detections/logs, distorting plate read accuracy on short clips.

### R3 — Per-Core CPU Utilization (`/proc/stat`) & Peak RSS (`/proc/<pid>/status` `VmHWM`)

- **Decision**: In `scripts/bench.sh` (Bash + POSIX `awk`), start `edgealpr_engine` in the background, read `/proc/stat` `cpu` and `cpu0..cpuN-1` counters immediately before and after the measured run, and poll `/proc/${ENGINE_PID}/status` every `100ms` while the process is alive to track the maximum `VmHWM:` value in kB (falling back to `metrics.memory_rss_kb.end_kb` only if the process exits before the first poll, explicitly tagged via `peak_rss_source`). Compute per-core utilization as `100.0 * (d_total - d_idle) / d_total`, where `idle = idle + iowait` and `total = user + nice + system + idle + iowait + irq + softirq + steal`.
- **Rationale**: Accommodates arbitrary CPU core counts across machines (`4` cores on Raspberry Pi 5 vs. `8`–`32+` cores on `x86_64` workstations), requires zero external tools (`awk` is standard), and captures the Linux kernel's true process resident high-water mark (`VmHWM`) before `/proc/<pid>` is reaped at exit.
- **Alternatives considered**:
  - *`/usr/bin/time -v` / `getrusage`*: Provides process RSS only, not per-core host CPU utilization, and format varies across minimal environments.
  - *`mpstat` / `sysstat`*: Not installed by default on Raspberry Pi OS or minimal Ubuntu images.
  - *Python `psutil`*: Violates the stdlib-only Python script constraint.

### R4 — Single Test Runner Reuse (`engine/scripts/test.sh`) & Sanitizer Matrix

- **Decision**: `scripts/verify.sh sanitizers` delegates all builds and test executions exclusively to `engine/scripts/test.sh <preset>`, invoking existing sanitizer presets `asan-ubsan-ort`, `asan-ubsan-gst` (automatically included when `pkg-config --exists gstreamer-1.0` succeeds), and `tsan` (core pipeline + `FakeBackend`). Optionally add a `tsan-ort` preset in `engine/CMakePresets.json` (inheriting `tsan` with `EDGEALPR_ENABLE_ONNXRUNTIME=ON`) gated behind `--with-tsan-ort` and documented ONNX Runtime suppressions in `engine/tests/suppressions/tsan.supp`. Update `engine/scripts/test.sh` default `ONNXRUNTIME_ROOT` and `EDGEALPR_GOLDEN_FIXTURE_DIR` resolution to derive `REPO_ROOT` dynamically and pick `onnxruntime-aarch64` on `aarch64` vs. `onnxruntime-x64` on `x86_64` while keeping environment overrides intact.
- **Rationale**: Strictly avoids creating a second test runner, reuses the existing CMake sanitizer presets, and makes `engine/scripts/test.sh` portable across both `x86_64` workstations and Raspberry Pi 5 (`aarch64`).
- **Alternatives considered**:
  - *Calling `cmake`/`ctest` directly in `scripts/verify.sh`*: Duplicates `engine/scripts/test.sh`.
  - *Running TSan unconditionally on prebuilt uninstrumented `libonnxruntime.so`*: Uninstrumented vendor threadpools can trigger false-positive TSan reports without explicit suppressions.

### R5 — Valgrind `memcheck` & Third-Party Suppression Discipline

- **Decision**: Commit tool-specific third-party suppression files under `engine/tests/suppressions/` (`valgrind.supp`, `lsan.supp`, `tsan.supp`). Require every suppression entry to be immediately preceded by a `# Justification: <third-party library> — <one-line reason>` comment and prohibit any pattern matching `edgealpr` symbols. `scripts/verify.sh valgrind` uses `release-ort-gst` (or `release-ort`), runs `valgrind --tool=memcheck --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect --track-origins=yes --error-exitcode=1 --suppressions=engine/tests/suppressions/valgrind.supp --xml=yes --xml-file=<tmp.xml>` on a short bounded pipeline run (e.g., `engine/tests/fixtures/tiny_test_clip.mkv`, `--duration-sec 3`), and parses `<error>` and `<suppcounts>` from the XML to emit `verify_<host>_valgrind.json`.
- **Rationale**: Valgrind XML output provides exact, locale-independent counts for unsuppressed errors, definite/indirect leaks, and per-suppression match counts, enabling automated auditing in `scripts/render_report.py`.
- **Alternatives considered**:
  - *Scraping human-readable Valgrind `stderr`*: Fragile across Valgrind versions and CPU architectures (`x86_64` vs. `aarch64`).
  - *Generic unannotated suppressions*: Fails FR-009 ("each entry has a one-line justification") and hides regressions.

### R6 — `perf stat` Hot-Path Profiling & Raspberry Pi 5 Prerequisites

- **Decision**: `scripts/verify.sh perf` checks `command -v perf` and reads `/proc/sys/kernel/perf_event_paranoid`; if counter collection fails due to kernel permissions or reports `<not counted>`/`<not supported>` on core counters because of privilege restrictions, it fails loudly with `sysctl` remediation instructions rather than writing all-zero metrics. Runs `perf stat -x, -o <tmp.csv> -e task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,branches,branch-misses,cache-references,cache-misses -- <edgealpr_engine ...>` and writes parsed counters + derived IPC and miss percentages into `verify_<host>_perf.json`. An opt-in `--record` flag captures `perf record -F 99 -g` without invoking or requiring flame-graph tooling. Document exact Raspberry Pi 5 prerequisites (`linux-perf`, `valgrind`, GStreamer dev/plugins, `kernel.perf_event_paranoid=1`, `.sdk/onnxruntime-aarch64`).
- **Rationale**: Prevents silent all-zero `perf` summaries on locked-down kernels and keeps flame-graph tooling strictly out of scope.
- **Alternatives considered**:
  - *Silently accepting permission errors*: Produces misleading `0` counters in reports.
  - *Adding FlameGraph Perl/SVG scripts*: Explicit non-goal.

### R7 — Stdlib-Only Python Report Generator (`scripts/render_report.py`)

- **Decision**: Implement `scripts/render_report.py` using Python 3 standard library modules only (`argparse`, `json`, `math`, `pathlib`, `re`, `sys`). Scan all `*.json` files in `--results-dir` (default `engine/bench/results`) and `*.supp` files in `--suppressions-dir` (default `engine/tests/suppressions`), validate schemas/tags before rendering, group benchmarks deterministically by sorted `(host_name, backend)`, resolve duplicate `(host_name, backend, gating_mode)` entries by newest `timestamp_utc` (failing on identical timestamps), render `N/A` with a stderr warning for unpaired modes, omit non-deterministic wall-clock generation timestamps, and write `docs/benchmark-report.md`.
- **Rationale**: Guarantees zero third-party Python dependencies, zero engine rebuilds, byte-identical output on unchanged inputs (`SC-005`), and automatic multi-host/GPU drop-in support (`SC-006`).
- **Alternatives considered**:
  - *Jinja2 or `tabulate`*: Violates stdlib-only requirement.
  - *Pure Bash/AWK report rendering*: Fragile for JSON validation, schema checks, and dynamic multi-core table columns.

### R8 — Repository Layout Alignment

- **Decision**: Place the top-level orchestration scripts in repo-root `scripts/` (`scripts/bench.sh`, `scripts/verify.sh`, `scripts/render_report.py`, alongside `scripts/setup-ort-sdk.sh`), benchmark configs and stored JSON results in `engine/bench/` (`engine/bench/bench_config.json`, `engine/bench/results/`), third-party suppressions in `engine/tests/suppressions/`, and the generated Markdown report in repo-root `docs/benchmark-report.md`, while reusing `engine/scripts/test.sh` directly.
- **Rationale**: Aligns seamlessly with the existing monorepo structure (`README.md`: `scripts/`, `docs/`, `engine/tests/`) and the exact target layout (`scripts/`, `engine/bench/`, `tests/suppressions/`, `docs/`).

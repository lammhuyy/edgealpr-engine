---

description: "Task list for Verification Layer and Reproducible Benchmark Report"
---

# Tasks: Verification Layer and Reproducible Benchmark Report

**Input**: Design documents from `/specs/005-verification-benchmark-report/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/cli-interfaces.md](contracts/cli-interfaces.md), [contracts/benchmark-result.schema.json](contracts/benchmark-result.schema.json), [contracts/verification-result.schema.json](contracts/verification-result.schema.json), [quickstart.md](quickstart.md)

**Tests**: Included where explicitly required by the specification and plan (`--metrics-json` integration verification in `test_onnxruntime_startup_and_pipeline.cpp`, sanitizer/Valgrind/`perf stat` verification runs via `scripts/verify.sh` reusing `engine/scripts/test.sh`, and deterministic/drop-in validation of `scripts/render_report.py`).

**Target Hardware Note**: Development and initial smoke checks run on the `x86_64` host; Raspberry Pi 5 (`aarch64`) with prerequisites installed (`linux-perf`, `valgrind`, GStreamer, `kernel.perf_event_paranoid <= 1`, `.sdk/onnxruntime-aarch64`) will be accessible during implementation for unattended benchmark capture (`T010`), Pi 5 verification (`T017`), and final report rendering (`T021`).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (`[US1]`, `[US2]`, `[US3]`)
- Include exact file paths in descriptions

## Path Conventions

- All paths below are relative to the monorepo root `/home/fablabnnlh/edgealpr-engine/` (`scripts/`, `docs/`, `engine/bench/`, `engine/scripts/`, `engine/src/`, `engine/tests/`).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Directory scaffolding, fixed benchmark configuration, and cross-architecture `engine/scripts/test.sh` portability

- [X] T001 Create directory structure `engine/bench/results/` and `engine/tests/suppressions/` (ensuring `docs/` is ready) per `plan.md`
- [X] T002 [P] Create fixed dual-mode benchmark runtime configuration in `engine/bench/bench_config.json` (file source, ONNX Runtime backend, `ocr.gating: "on"`, 4-core pinning `0/1/2/3`, bounded pool/queues) and ground-truth plate list fixture template in `engine/bench/ground_truth.json`
- [X] T003 [P] Make `engine/scripts/test.sh` architecture-portable across `x86_64` and Raspberry Pi 5 (`aarch64`) by resolving `REPO_ROOT` dynamically and defaulting `ONNXRUNTIME_ROOT` to `.sdk/onnxruntime-aarch64` on `aarch64` or `.sdk/onnxruntime-x64` on `x86_64` (and `EDGEALPR_GOLDEN_FIXTURE_DIR` to `.sdk/golden-pkg`) while preserving all existing preset arguments and environment overrides (`ONNXRUNTIME_ROOT`, `EDGEALPR_GOLDEN_FIXTURE_DIR`, `ASAN_OPTIONS`, `LSAN_OPTIONS`, `UBSAN_OPTIONS`, `TSAN_OPTIONS`) per `contracts/cli-interfaces.md`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Machine-readable engine shutdown metrics (`--metrics-json <path>`) blocking benchmark and verification runs

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T004 Add `--metrics-json <path>` CLI flag (fail-loud exit `1` on missing/empty path) and shutdown-only `nlohmann/json` serialization of `PipelineMetrics` after `pipeline->stop()` (exit `2` on write failure, preserving `--benchmark-out` and making zero other engine behavior changes) in `engine/src/main.cpp`, serializing `EngineShutdownMetrics.run_context.mode`, `EngineShutdownMetrics.run_context.backend`, `EngineShutdownMetrics.run_context.video_path`, `EngineShutdownMetrics.frames.produced`, `EngineShutdownMetrics.frames.processed`, `EngineShutdownMetrics.frames.dropped_total`, `EngineShutdownMetrics.frames.dropped_pool_exhausted`, `EngineShutdownMetrics.frames.dropped_q1_overflow`, `EngineShutdownMetrics.frames.dropped_infer_error`, `EngineShutdownMetrics.frames.dropped_q2_overflow`, `EngineShutdownMetrics.frames.dropped_output_error`, `EngineShutdownMetrics.frames.dropped_shutdown`, `EngineShutdownMetrics.frames.accounting_ok`, `EngineShutdownMetrics.buffer_pool.capacity`, `EngineShutdownMetrics.buffer_pool.in_use_at_shutdown`, `EngineShutdownMetrics.capture.errors`, `EngineShutdownMetrics.capture.retries`, `EngineShutdownMetrics.memory_rss_kb.start_kb`, `EngineShutdownMetrics.memory_rss_kb.end_kb`, `EngineShutdownMetrics.memory_rss_kb.delta_kb`, `EngineShutdownMetrics.queues`, `EngineShutdownMetrics.alpr.ocr_calls`, `EngineShutdownMetrics.alpr.ocr_calls_per_frame`, `EngineShutdownMetrics.alpr.tracks_created`, `EngineShutdownMetrics.alpr.tracks_confirmed`, `EngineShutdownMetrics.alpr.tracks_expired`, `EngineShutdownMetrics.alpr.tracks_dropped_capacity`, `EngineShutdownMetrics.log_writer.records_written`, `EngineShutdownMetrics.log_writer.records_dropped`, `EngineShutdownMetrics.log_writer.write_errors`, `EngineShutdownMetrics.process_timing.cpu_time_sec`, `EngineShutdownMetrics.process_timing.wall_time_sec`, and `EngineShutdownMetrics.latency_us` per `data-model.md`
- [X] T005 Extend `engine/tests/integration/test_onnxruntime_startup_and_pipeline.cpp` to verify `--metrics-json <path>` produces valid JSON containing all `EngineShutdownMetrics.*` fields (`stage1_capture`, `stage2_inference`, `stage3_output`, `end_to_end`, drop breakdown, queue snapshots, `frames.accounting_ok == true`, `buffer_pool.in_use_at_shutdown == 0`) and fails exit `1` on empty `--metrics-json` argument (depends on T004)
- [X] T006 Verify warning-free builds and passing tests via `./engine/scripts/test.sh debug-ort` and `./engine/scripts/test.sh release-ort-gst` (or `release-ort` when GStreamer dev packages are absent) (depends on T003, T005)

**Checkpoint**: Foundation ready — US1 (Benchmark Run), US2 (Verification Runs), and US3 (Report Renderer) can now proceed

---

## Phase 3: User Story 1 - Reproducible Dual-Mode Pipeline Benchmark Run (Priority: P1) 🎯 MVP

**Goal**: Provide a single unattended Bash command (`scripts/bench.sh`) that runs the full demo pipeline (file source, fixed test video, fixed config, existing ONNX Runtime backend) in both `ocr.gating: "on"` and `"off"` modes, excludes a configurable warm-up period, samples per-core CPU from `/proc/stat` and peak RSS from `/proc/<pid>/status` (`VmHWM`), validates JSONL output, computes plate accuracy, and writes one tagged JSON file per run under `engine/bench/results/`.

**Independent Test**: Run `./scripts/bench.sh --config engine/bench/bench_config.json --video <clip> --warmup-sec 5 --out-dir engine/bench/results` unattended and verify two valid JSON files (`bench_<host>_onnxruntime_gating-on.json` and `bench_<host>_onnxruntime_gating-off.json`) conform to `contracts/benchmark-result.schema.json` with warm-up excluded, non-empty per-core CPU, `VmHWM` peak RSS, end-to-end (`p50`/`p95`/`p99`) and per-stage latency, sustained FPS, drop counts, OCR calls vs frames, and plate read accuracy.

### Implementation & Verification for User Story 1

- [X] T007 [US1] Implement CLI argument parsing, host hardware/software version discovery, isolated per-mode temporary config/log generation, untimed warm-up pass execution (`--warmup-sec`, default `5`, output discarded, loud non-zero failure if clip duration `<=` warm-up or `frames_processed == 0`), and `edgealpr_engine --metrics-json` invocation for both `ocr.gating: "on"` and `"off"` in `scripts/bench.sh` per `contracts/cli-interfaces.md` (depends on T002, T004)
- [X] T008 [US1] Implement `/proc/stat` before/after per-core CPU utilization computation (`cpu0..cpuN-1` + aggregate host CPU via POSIX `awk`), background `100ms` `/proc/<pid>/status` (`VmHWM`) peak RSS polling (with `peak_rss_source` tagging), JSONL schema validation, ground-truth plate accuracy evaluation, and per-run tagged JSON serialization (`bench_<host_name>_<backend>_gating-<mode>.json`) in `scripts/bench.sh` enforcing `BenchmarkRunResult.schema_type`, `BenchmarkRunResult.schema_version`, `BenchmarkRunResult.host_name`, `BenchmarkRunResult.cpu_arch`, `BenchmarkRunResult.backend`, `BenchmarkRunResult.gating_mode`, `BenchmarkRunResult.timestamp_utc`, `BenchmarkRunResult.reproduction_command`, `BenchmarkRunResult.hardware`, `BenchmarkRunResult.software`, `BenchmarkRunResult.clip`, `BenchmarkRunResult.warmup`, `BenchmarkRunResult.metrics.frames_produced`, `BenchmarkRunResult.metrics.frames_processed`, `BenchmarkRunResult.metrics.sustained_fps`, `BenchmarkRunResult.metrics.wall_time_sec`, `BenchmarkRunResult.metrics.cpu_time_sec`, `BenchmarkRunResult.metrics.process_cpu_pct`, `BenchmarkRunResult.metrics.host_cpu_total_pct`, `BenchmarkRunResult.metrics.cpu_per_core_pct`, `BenchmarkRunResult.metrics.peak_rss_kb`, `BenchmarkRunResult.metrics.peak_rss_source`, `BenchmarkRunResult.metrics.latency_ms`, `BenchmarkRunResult.metrics.drops`, `BenchmarkRunResult.metrics.ocr`, `BenchmarkRunResult.metrics.accuracy`, and `BenchmarkRunResult.metrics.jsonl_valid_lines` per `data-model.md` and `contracts/benchmark-result.schema.json` (depends on T007)
- [X] T009 [US1] Smoke-test `scripts/bench.sh` on `x86_64` against `engine/tests/fixtures/tiny_test_clip.mkv`, validating both emitted JSON files against `contracts/benchmark-result.schema.json`, verifying non-zero failure when `--warmup-sec` exceeds clip length or zero steady-state frames remain, and confirming clean cross-mode log isolation (depends on T006, T008)
- [X] T010 [US1] Execute `scripts/bench.sh` unattended on Raspberry Pi 5 (`aarch64`, ONNX Runtime, fixed test clip and ground truth) and archive `engine/bench/results/bench_<pi5_host>_onnxruntime_gating-on.json` and `engine/bench/results/bench_<pi5_host>_onnxruntime_gating-off.json` (depends on T009; requires Pi 5 target access)

**Checkpoint**: User Story 1 (`--metrics-json` + `scripts/bench.sh` + Pi 5 dual-mode JSON results) is complete and independently testable

---

## Phase 4: User Story 2 - Automated Sanitizer, Valgrind Memcheck, and Hot-Path `perf` Verification (Priority: P2)

**Goal**: Provide a single verification script (`scripts/verify.sh`) with `sanitizers` (delegating exclusively to `engine/scripts/test.sh <preset>`), `valgrind` (`memcheck` on a short clip with committed suppression files), and `perf` (`perf stat` on the pipeline hot path, optional `--record`), ensuring zero findings in project code and documented one-line justifications for every third-party suppression.

**Independent Test**: Run `./scripts/verify.sh sanitizers`, `./scripts/verify.sh valgrind`, and `./scripts/verify.sh perf` independently and verify each exits `0`, produces a schema-valid `verify_<host>_<tool>.json` under `engine/bench/results/` with `project_findings_count == 0`, and records any applied third-party suppressions from `engine/tests/suppressions/`.

### Implementation & Verification for User Story 2

- [X] T011 [P] [US2] Create committed third-party suppression files in `engine/tests/suppressions/valgrind.supp`, `engine/tests/suppressions/lsan.supp`, and `engine/tests/suppressions/tsan.supp` enforcing `ThirdPartySuppressionEntry.file`, `ThirdPartySuppressionEntry.tool`, `ThirdPartySuppressionEntry.rule_name`, `ThirdPartySuppressionEntry.library`, `ThirdPartySuppressionEntry.justification`, and `ThirdPartySuppressionEntry.hit_count` per `data-model.md` (every rule preceded by a `# Justification: <library> — <one-line reason>` comment, zero `edgealpr` project symbols permitted)
- [X] T012 [P] [US2] Add optional `tsan-ort` configure, build, and test preset (inheriting `tsan` with `EDGEALPR_ENABLE_ONNXRUNTIME=ON`) in `engine/CMakePresets.json` so `--with-tsan-ort` reuses `engine/scripts/test.sh tsan-ort` cleanly
- [X] T013 [US2] Implement `sanitizers` subcommand in `scripts/verify.sh` delegating exclusively to `engine/scripts/test.sh <preset>` across `asan-ubsan-ort`, `asan-ubsan-gst` (when `pkg-config --exists gstreamer-1.0` succeeds), `tsan` (core pipeline + `FakeBackend`), and optional `tsan-ort` (`--with-tsan-ort`), exporting `ASAN_OPTIONS`/`LSAN_OPTIONS`/`UBSAN_OPTIONS`/`TSAN_OPTIONS` pointing to `engine/tests/suppressions/`, and writing `engine/bench/results/verify_<host>_sanitizers.json` enforcing `VerificationOutcomeSummary.schema_type`, `VerificationOutcomeSummary.schema_version`, `VerificationOutcomeSummary.host_name`, `VerificationOutcomeSummary.cpu_arch`, `VerificationOutcomeSummary.tool`, `VerificationOutcomeSummary.status`, `VerificationOutcomeSummary.timestamp_utc`, `VerificationOutcomeSummary.reproduction_command`, `VerificationOutcomeSummary.hardware`, `VerificationOutcomeSummary.software`, `VerificationOutcomeSummary.project_findings_count`, and `VerificationOutcomeSummary.details` per `data-model.md` and `contracts/verification-result.schema.json` (depends on T003, T011, T012)
- [X] T014 [US2] Implement `valgrind` subcommand in `scripts/verify.sh` verifying `valgrind` availability, executing `valgrind --tool=memcheck --leak-check=full --show-leak-kinds=definite,indirect --errors-for-leak-kinds=definite,indirect --track-origins=yes --error-exitcode=1 --suppressions=engine/tests/suppressions/valgrind.supp --xml=yes --xml-file=<tmp.xml>` on a short bounded clip (`--duration-sec 3` default), parsing XML `<error>`/`<suppcounts>` counts, failing non-zero on any unsuppressed error or definite/indirect leak, and writing `engine/bench/results/verify_<host>_valgrind.json` enforcing `VerificationOutcomeSummary.*` per `data-model.md` and `contracts/verification-result.schema.json` (depends on T011, T013)
- [X] T015 [US2] Implement `perf` and `all` subcommands in `scripts/verify.sh` checking `perf` availability and `/proc/sys/kernel/perf_event_paranoid` (exiting non-zero with `sysctl` remediation if counter access is denied rather than recording zeros), running `perf stat -x, -o <tmp.csv>` across hot-path counters (`task-clock`, `context-switches`, `cpu-migrations`, `page-faults`, `cycles`, `instructions`, `branches`, `branch-misses`, `cache-references`, `cache-misses`), supporting opt-in `--record` without flame-graph tooling, and writing `engine/bench/results/verify_<host>_perf.json` enforcing `VerificationOutcomeSummary.*` per `data-model.md` and `contracts/verification-result.schema.json` (depends on T014)
- [X] T016 [US2] Run `./scripts/verify.sh sanitizers` and `./scripts/verify.sh valgrind` on `x86_64`, fix any findings originating in project code (never suppressing project code), update third-party-only entries in `engine/tests/suppressions/{valgrind,lsan,tsan}.supp` with one-line `# Justification:` comments if ONNX Runtime or GStreamer triggers external findings, and verify clean exit `0` with `project_findings_count == 0` (depends on T015)
- [X] T017 [US2] Run `./scripts/verify.sh all` (sanitizers, Valgrind `memcheck`, and `perf stat` with `kernel.perf_event_paranoid <= 1`) on Raspberry Pi 5 (`aarch64`), fix any ARM64/Pi 5 project-code findings if uncovered, refine third-party-only suppressions with one-line justifications if needed, and archive `engine/bench/results/verify_<pi5_host>_sanitizers.json`, `engine/bench/results/verify_<pi5_host>_valgrind.json`, and `engine/bench/results/verify_<pi5_host>_perf.json` (depends on T016; requires Pi 5 target access)

**Checkpoint**: User Stories 1 and 2 are independently verified with clean project-code sanitizer, Valgrind, and `perf stat` results

---

## Phase 5: User Story 3 - Multi-Host Markdown Benchmark Report Generation from Stored JSON (Priority: P3)

**Goal**: Provide a single stdlib-only Python 3 script (`scripts/render_report.py`) that scans `engine/bench/results/*.json` and `engine/tests/suppressions/*.supp` and deterministically renders `docs/benchmark-report.md` with per-`(host_name, backend)` sections, side-by-side gated vs. ungated comparison tables, hardware/software versions, sanitizer/Valgrind/`perf` outcomes, listed third-party suppressions with justifications, and exact reproduction commands—requiring zero engine rebuilds.

**Independent Test**: Run `python3 scripts/render_report.py` with no engine build, confirm `docs/benchmark-report.md` renders in `< 5s` with identical `sha256sum` across repeated runs, and verify dropping a synthetic second `(host_name, backend)` JSON pair into a temporary results directory adds a new report section with zero code edits.

### Implementation & Verification for User Story 3

- [X] T018 [US3] Implement JSON file discovery, strict input validation (enforcing `BenchmarkRunResult.*` and `VerificationOutcomeSummary.*` from `data-model.md`, failing exit `1` on malformed JSON, missing `host_name`/`cpu_arch`/`backend`/`gating_mode`, or duplicate identical `timestamp_utc`), deterministic `(host_name, backend)` grouping with newest-timestamp deduplication and unpaired-mode `N/A` warning, and `engine/tests/suppressions/*.supp` parser (enforcing `ThirdPartySuppressionEntry.*` from `data-model.md`, requiring `# Justification:` per rule and rejecting any `edgealpr` project symbol) in `scripts/render_report.py` using Python 3 stdlib only
- [X] T019 [US3] Implement deterministic Markdown rendering (no wall-clock generation timestamps) in `scripts/render_report.py` emitting `docs/benchmark-report.md` with hardware/software inventory table, one section per `(host_name, backend)` containing side-by-side gated (`on`) vs. ungated (`off`) metric tables and dynamic arbitrary-core per-core CPU tables, sanitizer/Valgrind/`perf stat` outcome summaries, a suppressed third-party findings table (file, tool, rule, library, one-line justification, observed hit count), exact reproduction commands, and Raspberry Pi 5 prerequisites per `contracts/cli-interfaces.md` (depends on T018)
- [X] T020 [US3] Validate `scripts/render_report.py` end-to-end on synthetic and stored inputs: verify `< 5s` no-rebuild execution, byte-identical `sha256sum` across repeated runs, automatic new section rendering when dropping an extra `(host_name, backend)` JSON pair into a scratch results dir, graceful `N/A` + stderr warning on unpaired gating mode, non-zero exit on malformed/incomplete JSON, and non-zero exit if a suppression entry references `edgealpr` or lacks `# Justification:` (depends on T019)
- [X] T021 [US3] Regenerate the committed report `docs/benchmark-report.md` from stored Raspberry Pi 5 (and archived host) JSON results in `engine/bench/results/` via `python3 scripts/render_report.py` and verify side-by-side gated vs. ungated tables, hardware/software versions, sanitizer/Valgrind/`perf` outcomes, listed third-party suppressions, and exact reproduction commands (depends on T010, T017, T020)

**Checkpoint**: All three user stories (benchmarking, verification, and zero-rebuild multi-host Markdown reporting) are complete and verified

---

## Phase 6: Polish & Cross-Cutting Concerns

**Purpose**: Documentation alignment, scope/suppression audit, and full quickstart validation

- [X] T022 [P] Update `README.md` and `engine/README.md` documenting `scripts/bench.sh`, `scripts/verify.sh`, `scripts/render_report.py`, `docs/benchmark-report.md`, and Raspberry Pi 5 prerequisites (`linux-perf`, `valgrind`, `kernel.perf_event_paranoid=1`)
- [X] T023 [P] Audit `scripts/`, `engine/bench/`, `engine/tests/suppressions/`, `engine/src/main.cpp`, and `docs/benchmark-report.md` to confirm zero non-goal additions (no cloud CI, no GPU numbers, no flame-graph tooling, no RTSP), zero new C++ or Python dependencies, single test runner reuse (`engine/scripts/test.sh`), and zero project-code suppressions
- [X] T024 Execute final validation pass following `engine/specs/005-verification-benchmark-report/quickstart.md` (confirming `engine/scripts/test.sh` passes cleanly and `python3 scripts/render_report.py` reproduces `docs/benchmark-report.md` byte-identically with zero rebuilds) (depends on T021, T022, T023)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: No dependencies — can start immediately (`T001`, `T002`, `T003`).
- **Foundational (Phase 2)**: Depends on Setup (`T003`) — BLOCKS all user stories (`T004` → `T005` → `T006`).
- **User Story 1 (Phase 3, P1)**: Depends on Phase 2 (`T004`, `T006`) and `T002`. `T007` → `T008` → `T009` → `T010` (Pi 5).
- **User Story 2 (Phase 4, P2)**: Depends on Phase 2 (`T003`, `T006`). `T011` and `T012` run in parallel → `T013` → `T014` → `T015` → `T016` → `T017` (Pi 5).
- **User Story 3 (Phase 5, P3)**: Code implementation (`T018` → `T019` → `T020`) can start immediately after Phase 1/2 using schema-conforming fixtures; final committed report generation (`T021`) integrates Pi 5 JSON outputs from `T010` and `T017`.
- **Polish (Phase 6)**: Depends on `T021` (`T022` and `T023` parallel → `T024`).

### User Story Dependencies

- **User Story 1 (P1)**: Independent after Foundational (Phase 2).
- **User Story 2 (P2)**: Independent of US1; shares `engine/bench/bench_config.json` and `engine/scripts/test.sh`.
- **User Story 3 (P3)**: Implementation and synthetic validation (`T018`–`T020`) are independent of US1/US2; final report commit (`T021`) consumes stored JSONs from `T010` and `T017`.

### Parallel Opportunities

- **Phase 1**: `T002` (`engine/bench/bench_config.json`) and `T003` (`engine/scripts/test.sh`) touch separate files and run in parallel.
- **After Phase 2**: US1 (`scripts/bench.sh`), US2 (`engine/tests/suppressions/`, `engine/CMakePresets.json`, `scripts/verify.sh`), and US3 (`scripts/render_report.py`) touch disjoint files and can be implemented in parallel before Pi 5 capture (`T010`, `T017`) and final report rendering (`T021`).
- **Phase 4**: `T011` (`engine/tests/suppressions/*.supp`) and `T012` (`engine/CMakePresets.json`) run in parallel.
- **Phase 6**: `T022` (`README.md`, `engine/README.md`) and `T023` (audit) run in parallel.

---

## Parallel Example: Across Stories After Phase 2

```bash
# Once T004–T006 (--metrics-json + clean build) pass, these three tracks run in parallel:
Track US1: T007 -> T008 -> T009 (scripts/bench.sh + x86_64 smoke test)
Track US2: (T011 || T012) -> T013 -> T014 -> T015 -> T016 (suppressions + scripts/verify.sh + x86_64 verify)
Track US3: T018 -> T019 -> T020 (scripts/render_report.py + determinism & drop-in tests)

# Then on Raspberry Pi 5:
Pi 5 capture: T010 (scripts/bench.sh) and T017 (scripts/verify.sh all) -> T021 (render docs/benchmark-report.md)
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 (`T001`–`T003`) and Phase 2 (`T004`–`T006`).
2. Complete Phase 3 (`T007`–`T010`): `scripts/bench.sh` running unattended dual-mode `on`/`off` benchmarks on Pi 5 and producing schema-valid tagged JSON files.
3. **STOP and VALIDATE**: Confirm warm-up exclusion, `/proc/stat` per-core CPU, `VmHWM` peak RSS, latency percentiles, drops, OCR ratio, and accuracy.

### Incremental Delivery

1. Phase 1 + Phase 2 → `--metrics-json` engine foundation ready.
2. Phase 3 (US1) → Unattended Pi 5 dual-mode benchmark JSON files archived (MVP).
3. Phase 4 (US2) → Clean sanitizer, Valgrind `memcheck`, and `perf stat` runs with justified third-party suppressions archived.
4. Phase 5 (US3) → Zero-rebuild deterministic `docs/benchmark-report.md` rendered from stored JSON.
5. Phase 6 → Docs updated, scope audited, quickstart verified.

---

## Phase 7: Convergence

- [X] T025 Fix `perf stat -x,` unit column (`cols[1]`) parsing in `scripts/verify.sh` so `task-clock` is converted accurately to milliseconds (fixing the 1,000,000x nanosecond-as-ms bug in `engine/bench/results/verify_pi5-fabcom_perf.json`) and re-run `./scripts/verify.sh perf` on Raspberry Pi 5 (`ssh fabcom@pi5-fabcom.local`) per FR-008 (contradicts)
- [X] T026 Convert `gst-discoverer-1.0` `H:MM:SS.frac` duration output to decimal seconds in `scripts/bench.sh` so the clip-shorter-than-warmup failure guard works on hosts without `ffprobe` per FR-002 (partial)
- [X] T027 Harden the `perf_event_paranoid > 1` permission check in `scripts/verify.sh` to fail loudly with `sysctl` remediation whenever hardware counters (`cycles` and `instructions`) are unavailable even if software `task-clock` succeeds per FR-008 (partial)
- [X] T028 Enforce complete required-field schema validation for `BenchmarkRunResult` and `VerificationOutcomeSummary` in `scripts/render_report.py` `load_results()` so missing nested fields (such as `hardware.cpu_model`, `clip`, `metrics.latency_ms.end_to_end`, `project_findings_count`) exit `1` with a `ReportError` naming the offending file and field rather than crashing with `KeyError` or silently exiting `0` per FR-014 (partial)
- [X] T029 Preserve effective `--video`, `--config`, `--duration-sec`, and `--record` flags in `reproduction_command` in `scripts/verify.sh` (defaulting `perf` to `engine/bench/bench_clip.mkv` when `--video` is omitted) and render recorded per-run reproduction commands in `scripts/render_report.py` per FR-013 (partial)
- [X] T030 Surface Valgrind built-in (`default.supp`) third-party suppressions observed in `applied_suppressions` (such as `dtv-addr-init` in `verify_sandbox_valgrind.json`) with a one-line justification and observed hit counts in `scripts/render_report.py` so 100% of active suppressions appear in `docs/benchmark-report.md` and totals reconcile per SC-003 (partial)
- [X] T031 Display `task_clock_ms` and `context_switches` in the `perf stat` outcome details row and note superseded duplicate result files when resolving differing timestamps in `scripts/render_report.py` per US2/AC4 (partial)
- [X] T032 Support `GIT_COMMIT` override (or preserve `.git` metadata) in `scripts/bench.sh` and `scripts/verify.sh`, refresh Raspberry Pi 5 (`ssh fabcom@pi5-fabcom.local`) archived JSON results in `engine/bench/results/` with accurate `git_commit`, `task_clock_ms`, and `reproduction_command`, and regenerate `docs/benchmark-report.md` via `python3 scripts/render_report.py` per FR-005 (partial)

---

description: "Task list for ALPR Plate Tracking, OCR Gating & JSONL Persistence"
---

# Tasks: ALPR Plate Tracking, OCR Gating & JSONL Persistence

**Input**: Design documents from `/specs/004-alpr-tracking-ocr-logging/`

**Prerequisites**: [plan.md](plan.md) (required), [spec.md](spec.md) (required for user stories), [research.md](research.md), [data-model.md](data-model.md), [contracts/alpr-interfaces.md](contracts/alpr-interfaces.md), [quickstart.md](quickstart.md)

**Tests**: Included where explicitly requested by the specification and plan (tracker unit tests for birth/association/occlusion/expiry/capacity, OCR gating and `"off"` baseline parity tests, async log-writer queue/rotation/pinning/schema-validation tests against `../contracts/external-outputs/log_record.schema.json`, throttled-sink latency isolation integration test, and full verification via `scripts/test.sh`).

**Organization**: Tasks are grouped by user story to enable independent implementation and testing of each story.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies)
- **[Story]**: Which user story this task belongs to (`[US1]`, `[US2]`, `[US3]`)
- Include exact file paths in descriptions

## Path Conventions

- All engine paths below are relative to `engine/` unless prefixed with `../contracts/` (monorepo contracts root).

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: CMake module wiring, minor runtime-config schema extension, and test-only JSON Schema validator helper

- [X] T001 Add static library `edgealpr_tracker` (`src/tracker/tracker.cpp`, linking `edgealpr_contracts`), register `src/vision/ocr_gate/ocr_gate.cpp` in `edgealpr_vision` (linking `edgealpr_tracker`), and register `src/io/log_writer/rotating_file.cpp` and `src/io/log_writer/async_log_writer.cpp` in `edgealpr_io` in `CMakeLists.txt`
- [X] T002 [P] Extend `../contracts/external-outputs/runtime_config.schema.json` and `../contracts/CHANGELOG.md` for backward-compatible minor `0.3.0` optional `ocr`, `tracker`, and `thread_cpu_pinning.log_writer` fields (leaving `../contracts/external-outputs/log_record.schema.json` and `../contracts/pipeline-messages/messages.hpp` untouched at `0.1.0`)
- [X] T003 [P] Create test-only schema-driven JSONL validator loading `../contracts/external-outputs/log_record.schema.json` via `nlohmann::json` and `<regex>` in `tests/unit/log_record_schema_validator.hpp`

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core `Stage2Packet` pooling, pipeline/metrics/pinning extensions, and runtime configuration parsing/validation blocking all user stories

**⚠️ CRITICAL**: No user story work can begin until this phase is complete

- [X] T004 [P] Define `FinalizedTrackRecord` (`FinalizedTrackRecord.track_id`, `FinalizedTrackRecord.plate_text`, `FinalizedTrackRecord.plate_text_len`, `FinalizedTrackRecord.confidence`, `FinalizedTrackRecord.bbox` per `data-model.md`) and `Stage2Packet` (`Stage2Packet.detection`, `Stage2Packet.finalized_tracks`, `Stage2Packet.is_flush_only` per `data-model.md`), and extend `ResultPool` to pre-reserve and recycle `Stage2Packet` (raising default per-frame detection/finalized reservation to `64`) in `include/edgealpr/core/result_pool.hpp` and `src/core/result_pool.cpp`
- [X] T005 [P] Add `PipelineMetrics.ocr_calls`, `PipelineMetrics.tracks_created`, `PipelineMetrics.tracks_confirmed`, `PipelineMetrics.tracks_expired`, `PipelineMetrics.tracks_dropped_capacity`, `PipelineMetrics.log_queue`, `PipelineMetrics.log_records_written`, `PipelineMetrics.log_write_errors`, `PipelineMetrics.cpu_time_sec`, and `PipelineMetrics.wall_time_sec` (per `data-model.md`) plus shutdown report formatting in `include/edgealpr/core/metrics.hpp` and `src/core/metrics.cpp`
- [X] T006 [P] Add 4-core CPU affinity validation supporting `log_writer_core` alongside capture, inference, and output cores in `include/edgealpr/core/thread_pinning.hpp` and `src/core/thread_pinning.cpp`
- [X] T007 Extend `IFrameProcessor` (`process(frame, out, finalized_out)`, `flush_finalized()`, `stage_stats()`), `IResultSink` (`start()`, `stop()`, `write_finalized_records()`, `log_writer_stats()`), `PipelineOptions::log_writer_core`, and `Pipeline` (`q2_` transporting pooled `Stage2Packet`, EOS/stop flush packet emission, `CLOCK_PROCESS_CPUTIME_ID` and `steady_clock` run timing, sink start/stop lifecycle, and metrics collection) in `include/edgealpr/core/pipeline.hpp` and `src/core/pipeline.cpp` (depends on T004, T005, T006)
- [X] T008 [P] Define `OcrConfig` (`OcrConfig.gating_enabled`, `OcrConfig.max_retries` per `data-model.md`), `TrackerRuntimeConfig` (`TrackerRuntimeConfig.max_tracks`, `TrackerRuntimeConfig.min_confirm_frames`, `TrackerRuntimeConfig.max_missed_frames`, `TrackerRuntimeConfig.iou_threshold` per `data-model.md`), and `ThreadCpuPinningConfig.log_writer_core` (per `data-model.md`) in `include/edgealpr/io/config.hpp`
- [X] T009 Implement optional `ocr`, `tracker`, and `thread_cpu_pinning.log_writer` parsing, backward-compatible `0.1.0`/`0.2.0` defaults (`thresholds.min_confirm_frames` fallback), and fail-loud startup validation in `src/io/config.cpp` enforcing `data-model.md` constraints for `OcrConfig.gating_enabled`, `OcrConfig.max_retries`, `TrackerRuntimeConfig.max_tracks`, `TrackerRuntimeConfig.min_confirm_frames`, `TrackerRuntimeConfig.max_missed_frames`, `TrackerRuntimeConfig.iou_threshold`, and `ThreadCpuPinningConfig.log_writer_core`, and wire `log_writer_core` in `to_pipeline_options()` (depends on T008)
- [X] T010 [P] Extend `tests/unit/test_config.cpp` covering valid `0.3.0` `ocr`/`tracker`/`log_writer` config parsing, `0.1.0`/`0.2.0` default compatibility, and fail-loud rejection of invalid `ocr.gating`, out-of-range retries/capacity/IoU, and negative `log_writer` core (depends on T009)

**Checkpoint**: Foundation ready — US1 (Tracker), US2 (OCR Gating), and US3 (Async Log Writer) can now proceed

---

## Phase 3: User Story 1 - Multi-Frame Plate Tracking with Fixed-Capacity Storage (Priority: P1) 🎯 MVP

**Goal**: Associate per-frame detector boxes one-to-one via greedy IoU matching in a preallocated fixed-capacity track table (`64`), confirming tracks after `N` consecutive hits (`3`), expiring them after `M` consecutive misses (`15`), and ignoring/counting excess detections when full with zero hot-path allocations.

**Independent Test**: Run `test_tracker` (via `./scripts/test.sh debug`) verifying birth, greedy IoU association, tentative interruption streak reset, `N=3` confirmation, `< M` occlusion survival, `M=15` expiry with slot reuse, `64`-slot overflow ignoring/counting, `flush_active()`, and `0` hot-path heap allocations under `EDGEALPR_ENABLE_ALLOC_TRAP`.

### Implementation & Verification for User Story 1

- [X] T011 [P] [US1] Define `TrackerConfig` (`TrackerConfig.max_tracks`, `TrackerConfig.min_confirm_frames`, `TrackerConfig.max_missed_frames`, `TrackerConfig.iou_threshold` per `data-model.md`), `Track` (`Track.active`, `Track.track_id`, `Track.bbox`, `Track.detector_confidence`, `Track.confirmed`, `Track.consecutive_hits`, `Track.missed_frames`, `Track.ocr_attempts`, `Track.ocr_finalized`, `Track.emitted`, `Track.has_best_ocr`, `Track.best_ocr_text`, `Track.best_ocr_text_len`, `Track.best_ocr_conf`, `Track.best_bbox` per `data-model.md`), `TrackerStats` (`TrackerStats.tracks_created`, `TrackerStats.tracks_confirmed`, `TrackerStats.tracks_expired`, `TrackerStats.tracks_dropped_capacity` per `data-model.md`), `TrackerUpdateResult` (`TrackerUpdateResult.det_to_track_slot`, `TrackerUpdateResult.expired_tracks` per `data-model.md`), `compute_iou()`, and `Tracker` class interface in `include/edgealpr/tracker/tracker.hpp`
- [X] T012 [US1] Implement `compute_iou()` and zero-allocation fixed-capacity greedy IoU `Tracker` (`configure()`, `update()`, `flush_active()`, `mutable_track_at()`, `track_at()`, `stats()`) in `src/tracker/tracker.cpp` enforcing `data-model.md` constraints for `TrackerConfig.max_tracks`, `TrackerConfig.min_confirm_frames`, `TrackerConfig.max_missed_frames`, `TrackerConfig.iou_threshold`, `Track.track_id`, `Track.consecutive_hits`, `Track.missed_frames`, and `TrackerStats.tracks_dropped_capacity` (depends on T001, T011)
- [X] T013 [US1] Write tracker unit tests in `tests/unit/test_tracker.cpp` and register `test_tracker` (with `EDGEALPR_ENABLE_ALLOC_TRAP=1` in Debug) in `tests/CMakeLists.txt` covering birth, greedy one-to-one IoU association, tentative miss streak reset, `N=3` confirmation, `< M` occlusion survival, `M=15` expiry and slot reclamation, capacity-`64` overflow ignoring/counting, `flush_active()`, and zero hot-path allocations (depends on T012)

**Checkpoint**: User Story 1 (`edgealpr_tracker` + `test_tracker`) is complete and independently testable

---

## Phase 4: User Story 2 - Confidence-Based OCR Gating with Runtime Baseline Switch (Priority: P2)

**Goal**: Refactor `AlprInferenceStage::process` into `detect -> track -> gate -> OCR` reusing `Preprocessor`, crop, `OnnxRuntimeBackend`, and CTC decode unchanged; under `ocr.gating: "on"`, run OCR once on track confirmation with up to `3` retries below `0.6` keeping the best read and populating `DetectionResult::ocr_results` only on frames where OCR ran; under `ocr.gating: "off"`, preserve pre-change per-frame OCR behavior verbatim.

**Independent Test**: Run `test_ocr_gate` (via `./scripts/test.sh debug`) verifying tentative suppression, single OCR call on confirmation (`>= 0.6`), up to `3` retries below `0.6` keeping best read, early stop on threshold crossing, expiry/shutdown best-read finalization, empty-read non-emission, sparse `DetectionResult::ocr_results`, `ocr.gating: "off"` per-frame regression parity, and zero hot-path allocations.

### Implementation & Verification for User Story 2

- [X] T014 [P] [US2] Define `OcrGateConfig` (`OcrGateConfig.gating_enabled`, `OcrGateConfig.conf_threshold`, `OcrGateConfig.max_retries` per `data-model.md`), `OcrGateStats` (`OcrGateStats.ocr_calls`, `OcrGateStats.ocr_skipped_tentative`, `OcrGateStats.ocr_skipped_finalized`, `OcrGateStats.ocr_retries`, `OcrGateStats.tracks_finalized_threshold`, `OcrGateStats.tracks_finalized_retries_exhausted`, `OcrGateStats.tracks_finalized_expired`, `OcrGateStats.tracks_finalized_shutdown` per `data-model.md`), and `OcrGate` interface in `include/edgealpr/vision/ocr_gate.hpp`
- [X] T015 [US2] Implement `OcrGate` (`configure()`, `should_run()`, `record_attempt()`, `finalize_on_expiry()`, `finalize_on_shutdown()`, `note_ocr_call()`, `stats()`) in `src/vision/ocr_gate/ocr_gate.cpp` enforcing `data-model.md` constraints for `OcrGateConfig.gating_enabled`, `OcrGateConfig.conf_threshold`, `OcrGateConfig.max_retries`, `Track.ocr_attempts`, `Track.best_ocr_text`, `Track.best_ocr_text_len`, `Track.best_ocr_conf`, `Track.best_bbox`, `Track.ocr_finalized`, `Track.emitted`, and `FinalizedTrackRecord` single-emission (depends on T001, T004, T011, T014)
- [X] T016 [US2] Refactor `AlprInferenceStage` in `include/edgealpr/vision/alpr_inference_stage.hpp` and `src/vision/alpr_inference_stage.cpp` into `detect -> track -> gate -> OCR` reusing existing `Preprocessor`, `ocr_pre_.process_crop()`, `IInferenceBackend`/`OnnxRuntimeBackend`, and `OcrPostprocessor` (CTC decode) unchanged, preserving 3-arg `AlprInferenceStageConfig` compatibility, reproducing pre-change per-frame OCR when `ocr.gating: "off"`, populating `DetectionResult::ocr_results` only on frames where OCR ran when `ocr.gating: "on"`, emitting `FinalizedTrackRecord`s on finalization/expiry/flush, and performing zero heap allocations after `initialize()` (depends on T007, T012, T015)
- [X] T017 [US2] Write OCR gating and `AlprInferenceStage` unit tests in `tests/unit/test_ocr_gate.cpp` and register `test_ocr_gate` (with `EDGEALPR_ENABLE_ALLOC_TRAP=1` in Debug) in `tests/CMakeLists.txt` verifying tentative skipping, single confirmation read (`>= 0.6`), `<= 3` retries retaining best result, early threshold stop, expiry/shutdown flush, empty-read non-emission, sparse `DetectionResult::ocr_results`, `ocr.gating: "off"` parity, and zero hot-path allocations (depends on T015, T016)

**Checkpoint**: User Stories 1 and 2 (`detect -> track -> gate -> OCR` + `ocr.gating: on | off`) are complete and independently testable

---

## Phase 5: User Story 3 - Finalized Per-Track JSONL Persistence with Non-Blocking Rotation (Priority: P3)

**Goal**: Persist one schema-valid JSONL record per confirmed track on finalization via a T3-owned asynchronous log-writer helper thread (`T3_helper`) fed by a bounded drop-newest queue, serializing with `nlohmann/json` and rotating files by size (`10 MB`) so slow or full disks drop and count excess records without ever stalling inference.

**Independent Test**: Run `test_async_log_writer` and `test_pipeline_throttled_sink` (via `./scripts/test.sh debug` and `./scripts/test.sh tsan`) verifying drop-newest saturation counting, zero T3 enqueue allocations, `T3_helper` CPU core pinning, size-based `.1..N` rotation without split lines, unchanged Stage 2 inference latency under a throttled sink, and 100% validation against `../contracts/external-outputs/log_record.schema.json`.

### Implementation & Verification for User Story 3

- [X] T018 [P] [US3] Implement POD `FixedLogRecord` (`FixedLogRecord.wall_ts_epoch_us`, `FixedLogRecord.track_id`, `FixedLogRecord.plate_text`, `FixedLogRecord.plate_text_len`, `FixedLogRecord.confidence`, `FixedLogRecord.bbox` per `data-model.md`) and fixed-capacity drop-newest SPSC `LogRecordQueue` (`try_push_drop_newest()`, `pop_wait()`, `close()`, `snapshot()`) in `include/edgealpr/io/log_writer/log_record_queue.hpp`
- [X] T019 [P] [US3] Implement RAII size-based rotating POSIX fd writer `RotatingFile` (`RotatingFileConfig.path`, `RotatingFileConfig.max_file_size_bytes`, `RotatingFileConfig.max_rotated_files` per `data-model.md`, line-atomic `.1..N` rotation, `stdout`/`-` pass-through, write/rotation error counters, and `set_simulated_delay()`/`set_inject_write_error()` test hooks) in `include/edgealpr/io/log_writer/rotating_file.hpp` and `src/io/log_writer/rotating_file.cpp` (depends on T001)
- [X] T020 [US3] Implement `AsyncLogWriter` (`AsyncLogWriterConfig.file`, `AsyncLogWriterConfig.queue_capacity`, `AsyncLogWriterConfig.gated_mode`, `AsyncLogWriterConfig.pin_thread`, `AsyncLogWriterConfig.log_writer_core`, `AsyncLogWriterConfig.model_package_version`, `AsyncLogWriterConfig.backend_name` per `data-model.md`) in `include/edgealpr/io/log_writer/async_log_writer.hpp` and `src/io/log_writer/async_log_writer.cpp` implementing `core::IResultSink`, spawning single pinned `T3_helper` with startup `std::promise<int>` handshake, zero-allocation POD enqueue on T3 (`write_result` for ungated mode, `write_finalized_records` for gated mode), and `nlohmann::json` serialization + `RotatingFile` writes strictly on `T3_helper` (depends on T001, T006, T007, T018, T019)
- [X] T021 [US3] Wire `AsyncLogWriter`, `AlprInferenceStageConfig` tracker/OCR gating parameters, 4-core pinning validation (`log_writer_core`), and `--benchmark-out <path.json>` CLI flag (writing per-mode benchmark JSON fields per `data-model.md` §5.2: `mode`, `video_path`, `ocr_calls`, `frames_produced`, `frames_processed`, `ocr_calls_per_frame`, `cpu_time_sec`, `wall_time_sec`, `cpu_utilization_pct`, `accuracy`, `tracks_confirmed`, `tracks_dropped_capacity`, `log_records_written`, `log_records_dropped`, `stage2_latency_us`, `rss_kb`) in `src/main.cpp` (depends on T007, T009, T016, T020)
- [X] T022 [P] [US3] Write async log-writer unit tests in `tests/unit/test_async_log_writer.cpp` and register `test_async_log_writer` (with `EDGEALPR_SOURCE_DIR` and `EDGEALPR_ENABLE_ALLOC_TRAP=1` in Debug) in `tests/CMakeLists.txt` verifying drop-newest saturation and exact drop counting, zero T3 enqueue allocations, `T3_helper` CPU core pinning, size-based `.1..N` rotation without split lines, injected disk-full/write-error resilience, clean drain on `stop()`, and schema validation against `../contracts/external-outputs/log_record.schema.json` via `tests/unit/log_record_schema_validator.hpp` (depends on T003, T020)
- [X] T023 [US3] Write throttled-sink pipeline integration test in `tests/integration/test_pipeline_throttled_sink.cpp` and register `test_pipeline_throttled_sink` (with `EDGEALPR_SOURCE_DIR`) in `tests/CMakeLists.txt` proving Stage 2 inference latency percentiles stay statistically unchanged under throttled disk writes, `log_queue.counters.dropped` matches exact unpersisted record counts, `accounting_ok()` and `pool_in_use_at_shutdown == 0` hold, and persisted JSONL lines validate against `../contracts/external-outputs/log_record.schema.json` (depends on T003, T007, T020)

**Checkpoint**: All three user stories (Tracking, OCR Gating, and Async Rotating JSONL Persistence) are complete and independently verified

---

## Phase 6: Polish, Benchmark Harness & Cross-Cutting Verification

**Purpose**: Sample configuration, per-mode benchmark/accuracy runner, end-to-end ONNX/GStreamer regression updates, include hygiene, and full preset/sanitizer verification via `scripts/test.sh`

- [X] T024 [P] Add sample runtime configuration in `configs/alpr_bench_example.json` and stdlib Python benchmark/validation script in `scripts/benchmark_alpr.py` (running `ocr.gating: "on"` vs `"off"` on a recorded video + ground-truth plate manifest, reporting OCR call ratio, accuracy, and CPU time, validating JSONL against `../contracts/external-outputs/log_record.schema.json`, and outputting per-mode `bench_gating_on.json` / `bench_gating_off.json`)
- [X] T025 [P] Extend `tests/integration/test_onnxruntime_startup_and_pipeline.cpp` and `tests/integration/test_gst_file_source.cpp` to verify end-to-end gated vs. ungated ONNX Runtime runs, `ocr.gating: "off"` pre-change parity, single-record-per-track deduplication in gated mode, and schema validation against `../contracts/external-outputs/log_record.schema.json` (depends on T003, T016, T020, T021)
- [X] T026 Verify backend-agnostic include hygiene across `include/edgealpr/tracker/`, `src/tracker/`, `include/edgealpr/vision/`, and `src/vision/`, run `./scripts/test.sh debug`, `./scripts/test.sh debug-ort`, `./scripts/test.sh debug-ort-gst`, `./scripts/test.sh asan-ubsan`, `./scripts/test.sh tsan`, and `cmake --preset aarch64-cross-ort && cmake --build --preset aarch64-cross-ort -j`, and confirm `specs/004-alpr-tracking-ocr-logging/quickstart.md` validation checks pass (depends on T010, T013, T017, T022, T023, T024, T025)

---

## Dependencies & Execution Order

### Phase Dependencies

- **Setup (Phase 1)**: T001–T003 have no dependencies and can start immediately (`T002` and `T003` parallel with `T001`).
- **Foundational (Phase 2)**: T004–T010 depend on Phase 1 and block Phases 3–5 (`T004`, `T005`, `T006`, `T008` run in parallel; `T007` follows `T004–T006`; `T009` follows `T008`; `T010` follows `T009`).
- **User Story 1 (Phase 3 — P1 MVP)**: Depends on `T001` (Phase 1) and can proceed immediately once Phase 2 completes (`T011 -> T012 -> T013`).
- **User Story 2 (Phase 4 — P2)**: Depends on US1 (`T011`, `T012`) and Phase 2 (`T004`, `T007`). `T014` can start in parallel with `T012`; `T015` follows `T011`, `T014`; `T016` follows `T007`, `T012`, `T015`; `T017` follows `T015`, `T016`.
- **User Story 3 (Phase 5 — P3)**: Core writer components (`T018`, `T019`, `T020`, `T022`, `T023`) depend only on Phase 1 (`T001`, `T003`) and Phase 2 (`T006`, `T007`), so they can run in parallel with US1 and US2. `T021` (`src/main.cpp` integration) converges US1, US2, and US3 (`T007`, `T009`, `T016`, `T020`).
- **Polish (Phase 6)**: `T024` can run in parallel once `T021` CLI contract is fixed; `T025` follows `T003`, `T016`, `T020`, `T021`; `T026` runs final full-matrix validation after all prior tasks complete.

### User Story Dependency Graph

```text
Phase 1 (Setup: T001–T003)
   └─> Phase 2 (Foundational: T004–T010)
          ├─> Phase 3 [US1 Tracking: T011 -> T012 -> T013]
          │      └─> Phase 4 [US2 OCR Gating: T014 -> T015 -> T016 -> T017]
          └─> Phase 5 [US3 Async Log Writer: (T018 || T019) -> T020 -> (T022 || T023)]
                         └─────────────────────────┬──────────────────────────┘
                                                   v
                                        T021 (main.cpp CLI + --benchmark-out)
                                                   │
                                                   v
                                  Phase 6 (Polish: T024 || T025 -> T026)
```

---

## Parallel Execution Examples

### Phase 2 (Foundational)
```bash
# Parallel core & config headers/sources:
Task: "T004 Stage2Packet + ResultPool in include/edgealpr/core/result_pool.hpp & src/core/result_pool.cpp"
Task: "T005 PipelineMetrics additions in include/edgealpr/core/metrics.hpp & src/core/metrics.cpp"
Task: "T006 4-core pinning validation in include/edgealpr/core/thread_pinning.hpp & src/core/thread_pinning.cpp"
Task: "T008 OcrConfig & TrackerRuntimeConfig structs in include/edgealpr/io/config.hpp"
```

### Phase 3 + Phase 5 (Cross-Story Parallelism)
```bash
# Developer A implements US1 Tracker while Developer B implements US3 Log Writer primitives:
Task: "T011 [US1] Tracker header in include/edgealpr/tracker/tracker.hpp"
Task: "T018 [US3] FixedLogRecord & LogRecordQueue in include/edgealpr/io/log_writer/log_record_queue.hpp"
Task: "T019 [US3] RotatingFile in include/edgealpr/io/log_writer/rotating_file.hpp & src/io/log_writer/rotating_file.cpp"
```

### Phase 5 (US3 Verification)
```bash
# Run unit and integration test authoring in parallel after T020:
Task: "T022 [US3] AsyncLogWriter unit + schema tests in tests/unit/test_async_log_writer.cpp"
Task: "T023 [US3] Throttled-sink integration test in tests/integration/test_pipeline_throttled_sink.cpp"
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)
1. Complete Phase 1 (Setup: `T001–T003`) and Phase 2 (Foundational: `T004–T010`).
2. Complete Phase 3 (User Story 1: `T011–T013`).
3. **STOP and VALIDATE**: Run `./scripts/test.sh debug` and confirm `test_tracker` passes birth, association, confirmation, occlusion, expiry, capacity-64 overflow, and zero-allocation checks.

### Incremental Delivery
1. **Increment 1 (US1)**: Fixed-capacity greedy IoU tracker (`edgealpr_tracker`) verified in isolation.
2. **Increment 2 (US2)**: `OcrGate` + refactored `AlprInferenceStage::process` (`detect -> track -> gate -> OCR`) with `ocr.gating: "on" | "off"` verified against pre-change baseline parity.
3. **Increment 3 (US3)**: T3-owned `AsyncLogWriter` (`T3_helper` + bounded drop-newest `LogRecordQueue` + `nlohmann/json` + `RotatingFile`) + `--benchmark-out` CLI integration verified under throttled-sink saturation, TSan, and Draft 2020-12 JSON Schema checks.
4. **Final Polish**: Benchmark harness (`scripts/benchmark_alpr.py`), ONNX/GStreamer gated integration tests, and full `./scripts/test.sh` + `aarch64` cross-compile sign-off.


---

## Phase 7: Convergence

- [X] T027 CRITICAL: Fix clang-tidy modernize-use-auto warnings-as-errors in src/vision/ocr_gate/ocr_gate.cpp (line 22) and src/io/log_writer/async_log_writer.cpp (lines 38, 62) and verify clang-tidy passes with zero errors across all feature sources per Constitution VIII (contradicts)
- [X] T028 Verify T3_helper OS CPU affinity mask after pinning in tests/unit/test_async_log_writer.cpp and add 4-core validate_pipeline_cpu_cores and PipelineOptions::log_writer_core pinning tests in tests/unit/test_thread_pinning.cpp per FR-016 (partial)
- [X] T029 Make AlprInferenceStage::flush_finalized() idempotent by updating track.emitted in tracker_ slots directly in src/vision/alpr_inference_stage.cpp and add a repeated-flush regression check in tests/unit/test_ocr_gate.cpp per FR-012 (partial)
- [X] T030 Size ResultPool max_finalized_per_frame from tracker.max_tracks via PipelineOptions in include/edgealpr/core/pipeline.hpp, src/core/pipeline.cpp, and src/io/config.cpp so configured max_tracks > 64 never silently drops finalized records on expiry or shutdown flush per FR-005 (partial)
- [X] T031 Implement draining in AsyncLogWriter::flush(), sanitize non-finite bbox coordinates before JSON serialization, and count nlohmann::json serialization exceptions in LogWriterStats::write_errors in src/io/log_writer/async_log_writer.cpp with unit tests in tests/unit/test_async_log_writer.cpp per FR-014 (partial)
- [X] T032 Initialize bytes_written_ from actual file size when RotatingFile::open_active_file() opens in append mode and truncate partial writes back to bytes_written_ on write_all_fd() failure in src/io/log_writer/rotating_file.cpp per FR-016 (partial)

---

description: "Actionable, dependency-ordered tasks for Engine Pipeline Skeleton"
---

# Tasks: Engine Pipeline Skeleton

**Input**: Design documents from `/specs/001-engine-pipeline-skeleton/`

**Prerequisites**: [plan.md](plan.md), [spec.md](spec.md), [research.md](research.md), [data-model.md](data-model.md), [contracts/engine-cli-and-runtime.md](contracts/engine-cli-and-runtime.md), [quickstart.md](quickstart.md)

**Tests**: Included across all user stories per Constitution Principles III, V, VI, VII, VIII, and IX (GoogleTest unit, `FakeBackend` conformance `CONF-01`/`CONF-05`–`CONF-08`/`CONF-11`–`CONF-16`, hot-path zero-allocation trap, saturation, CPU pinning, `SIGINT` shutdown, ASan/UBSan, TSan, and Valgrind verification).

**Organization**: Tasks are grouped by user story (P1–P4) so each story can be implemented, tested, and verified incrementally. All source paths below are relative to `engine/`.

## Format: `[ID] [P?] [Story] Description`

- **[P]**: Can run in parallel (different files, no dependencies on incomplete tasks)
- **[Story]**: User story label (`[US1]`–`[US4]`; omitted in Setup, Foundational, and Polish phases)
- Every task includes exact file paths and explicit `data-model.md` (`Entity.field`) citations for constrained fields.

---

## Phase 1: Setup (Shared Infrastructure)

**Purpose**: Initialize the C++17 CMake project, sanitizer/Valgrind presets, canonical `0.1.0` contract targets, directory layout, and sample skeleton configuration.

- [X] T001 Create project directory structure (`include/edgealpr/{core,backends,io}/`, `src/{core,backends,io}/`, `tests/{unit,conformance,integration}/`, `cmake/toolchains/`, `configs/`) per `plan.md`
- [X] T002 Create top-level `CMakeLists.txt` defining C++17 (`-Wall -Wextra -Werror -Wpedantic`, `CMAKE_EXPORT_COMPILE_COMMANDS ON`), `EDGEALPR_ENABLE_ONNXRUNTIME=OFF`, `EDGEALPR_ENABLE_TENSORRT=OFF`, `EDGEALPR_ENABLE_RTSP=OFF`, `EDGEALPR_BUILD_TESTS=ON`, `edgealpr_contracts` INTERFACE target pointing to `../contracts/pipeline-messages` and `../contracts/inference-backend`, `nlohmann_json` and `GTest` discovery (`find_package` with `FetchContent` fallback), and library/binary targets (`edgealpr_core`, `edgealpr_backends`, `edgealpr_io`, `edgealpr_engine`) in `CMakeLists.txt`
- [X] T003 [P] Create CMake configure/build/test presets (`debug`, `release`, `asan-ubsan`, `tsan`, `aarch64-cross`) and ARM64 cross-compilation toolchain file per `plan.md` and `research.md` §R6 in `CMakePresets.json` and `cmake/toolchains/aarch64-linux-gnu.cmake`
- [X] T004 [P] Create `.clang-tidy` configuration enforcing ownership, bugprone, concurrency, and modernize checks per Constitution Principles II & VIII in `.clang-tidy`
- [X] T005 [P] Create GoogleTest target registration for unit, conformance, and integration suites in `tests/CMakeLists.txt`
- [X] T006 [P] Create sample Contract D `0.1.0` skeleton runtime configuration (synthetic 30 fps, `fake` backend, `stdout` logging, RTSP disabled) matching `contracts/engine-cli-and-runtime.md` §2 in `configs/skeleton_30fps.json`

**Checkpoint**: CMake presets configure cleanly and target dependency boundaries enforce zero vendor headers in `edgealpr_core`.

---

## Phase 2: Foundational (Blocking Prerequisites)

**Purpose**: Core fixed-pool memory management and bounded drop-oldest SPSC queue primitives required by all user stories.

**⚠️ CRITICAL**: No user story work can begin until this phase is complete.

- [X] T007 [P] Implement fixed startup 64B-aligned `FrameBufferPool` (`acquire()`, `release()`, `in_use_count()`, `capacity()`) enforcing `data-model.md` constraints on `FrameBufferHandle.pool_slot`, `FrameBufferHandle.generation`, `FrameBufferHandle.data`, `FrameBufferHandle.capacity_bytes`, `FrameBufferHandle.stride_bytes`, `FrameBufferPool.slots_`, and `FrameBufferPool.free_slots_` in `include/edgealpr/core/frame_buffer_pool.hpp` and `src/core/frame_buffer_pool.cpp`
- [X] T008 [P] Implement pre-reserved `ResultPool` (`acquire()`, `release()`) recycling `DetectionResult` vector capacity per `data-model.md` (`ResultPool`, `DetectionResult.frame`, `DetectionResult.boxes`, `DetectionResult.track_ids`, `DetectionResult.ocr_results`) with zero hot-path allocations in `include/edgealpr/core/result_pool.hpp` and `src/core/result_pool.cpp`
- [X] T009 [P] Implement header-only `BoundedSpscQueue<T>` (preallocated ring buffer, short O(1) mutex + `std::condition_variable`, `push_drop_oldest()`, `pop_wait()`, `close()`, `drain_evict()`, `snapshot()`) per `research.md` §R1 and `data-model.md` (`BoundedSpscQueue.ring_`, `BoundedSpscQueue.capacity_`, `BoundedSpscQueue.counters_`, `BoundedSpscQueue.peak_depth_`, `BoundedSpscQueue.closed_`, `QueueCounters.enqueued`, `QueueCounters.dequeued`, `QueueCounters.dropped`) in `include/edgealpr/core/bounded_spsc_queue.hpp`
- [X] T010 [P] Write unit tests for `FrameBufferPool` covering startup allocation, zero-copy pointer identity, generation increment, stale-generation/double-release detection, and full reclamation (`in_use_count() == 0`) in `tests/unit/test_frame_buffer_pool.cpp`

**Checkpoint**: Foundation ready — fixed buffer pool, recycled result pool, and bounded drop-oldest queue compile cleanly and pool unit tests pass.

---

## Phase 3: User Story 1 - End-to-End Synthetic Pipeline Execution (Priority: P1) 🎯 MVP

**Goal**: Run the full three-thread producer-consumer pipeline end to end using a synthetic frame source, `FakeBackend` canned detections, and zero-allocation JSONL output, passing frames exclusively by handle and returning every buffer to the pool.

**Independent Test**: Run the pipeline with synthetic 30 fps input and `FakeBackend` canned detections, stop cleanly, and verify compact JSONL lines are emitted matching Contract D, sequence numbers increment strictly from `0`, zero pixel copies and zero hot-path heap allocations occur, zero-detection frames still release handles, and `pool.in_use_count() == 0`.

### Tests for User Story 1 ⚠️

> **NOTE: Write these tests FIRST, ensure they FAIL before implementation**

- [X] T011 [P] [US1] Write parameterized `IInferenceBackend` conformance test suite covering `CONF-01`, `CONF-05`–`CONF-08`, and `CONF-11`–`CONF-16` (including `operator new` zero-allocation trap on `infer()`) against `FakeBackend` in `tests/conformance/test_inference_backend_conformance.cpp`
- [X] T012 [P] [US1] Write unit tests for `JsonlWriter` covering Contract D `log_record.schema.json` formatting, JSON string escaping, `stdout` vs file output, zero-allocation formatting on hot path, and RFC 3339 UTC timestamp format in `tests/unit/test_jsonl_writer.cpp`
- [X] T013 [P] [US1] Write end-to-end 3-thread integration tests (instantiating `Pipeline` via `PipelineOptions` with programmatic `stop()`) covering synthetic frame production (`seq_no` from 0, `steady_clock` timestamps), zero-copy handle transfer, canned detection emission, zero-detection frame handling, hot-path `operator new` zero-allocation verification, and 100% pool reclamation in `tests/integration/test_pipeline_e2e.cpp`

### Implementation for User Story 1

- [X] T014 [P] [US1] Implement `FakeBackend` (`IInferenceBackend` `0.1.0`) packing canned detections into standard preallocated `TensorViewSet` output tensors (`[1, N, 6]` `kFloat32` boxes/conf/track_id + `[1, N, 16]` `kUInt8` null-padded plate strings) or raw tensor sequences with zero-allocation `infer()`, enforcing `data-model.md` constraints on `Status.code`, `Status.message`, `Result.status`, `Result.value`, `Shape.dims`, `Shape.rank`, `TensorSpec.name`, `TensorSpec.shape`, `TensorSpec.dtype`, `ModelSpec.model_path`, `ModelSpec.expected_sha256`, `ModelSpec.precision`, `ModelSpec.input`, `ModelSpec.outputs`, `ModelSpec.cache_dir`, `TensorView.data`, `TensorView.byte_size`, `TensorView.shape`, `TensorView.dtype`, `TensorView.name`, `TensorViewSet.tensors`, `TensorViewSet.count`, `BackendInfo.backend_name`, `BackendInfo.precision`, `BackendInfo.device`, `CannedDetection.bbox`, `CannedDetection.confidence`, `CannedDetection.track_id`, and `CannedDetection.plate_text` in `include/edgealpr/backends/fake_backend.hpp` and `src/backends/fake_backend.cpp`
- [X] T015 [P] [US1] Implement `SyntheticFrameSource` generating deterministic synthetic pixel patterns at configured FPS with `steady_clock` pacing and monotonic sequence numbering enforcing `data-model.md` constraints on `Frame.buffer`, `Frame.seq_no`, `Frame.capture_ts_monotonic_ns`, `Frame.width`, `Frame.height`, and `Frame.pixel_format` in `include/edgealpr/io/synthetic_source.hpp` and `src/io/synthetic_source.cpp`
- [X] T016 [P] [US1] Implement zero-allocation fixed-buffer `JsonlWriter` (writing compact JSONL lines to `stdout` or file without per-frame `nlohmann::json`) enforcing `data-model.md` constraints on `LogRecord.wall_ts_utc`, `LogRecord.track_id`, `LogRecord.plate_text`, `LogRecord.confidence`, `LogRecord.bbox`, `LogRecord.model_package_version`, and `LogRecord.backend_name` in `include/edgealpr/io/jsonl_writer.hpp` and `src/io/jsonl_writer.cpp`
- [X] T017 [US1] Implement three-thread `Pipeline` core accepting `PipelineOptions` (`data-model.md` §2.7: `PipelineOptions.width`, `PipelineOptions.height`, `PipelineOptions.fps`, `PipelineOptions.pixel_format`, `PipelineOptions.buffer_pool_size`, `PipelineOptions.q1_capacity`, `PipelineOptions.q2_capacity`, `PipelineOptions.pin_threads`, `PipelineOptions.capture_core`, `PipelineOptions.inference_core`, `PipelineOptions.output_core`, `PipelineOptions.model_package_version`, `PipelineOptions.backend_name`) so US1 runs standalone before `ConfigLoader`, with T1 owning `SyntheticFrameSource`, T2 owning `std::unique_ptr<IInferenceBackend>` and decoding `TensorViewSet` (`boxes` + `plate_texts`) via `inference_backend.hpp` alone (zero `fake_backend.hpp` include) into recycled `DetectionResult` shells enforcing `data-model.md` constraints on `DetectionBox.bbox`, `DetectionBox.confidence`, `OcrResult.text`, `OcrResult.confidence`, `DetectionResult.frame`, `DetectionResult.seq_no`, `DetectionResult.capture_ts_monotonic_ns`, `DetectionResult.boxes`, `DetectionResult.track_ids`, `DetectionResult.ocr_results`, and T3 owning `JsonlWriter` and releasing handles to `FrameBufferPool` and `ResultPool` in `include/edgealpr/core/pipeline.hpp` and `src/core/pipeline.cpp` (depends on T007, T008, T009, T014, T015, T016)

**Checkpoint**: User Story 1 MVP works end to end; `FakeBackend` conformance (`CONF-01`, `CONF-05`–`CONF-08`, `CONF-11`–`CONF-16`), `JsonlWriter`, and `test_pipeline_e2e` pass with zero hot-path allocations.

---

## Phase 4: User Story 2 - Non-Blocking Bounded Backpressure & Drop Accounting (Priority: P2)

**Goal**: Enforce non-blocking drop-oldest eviction on both inter-stage queues with immediate outside-lock handle reclamation, non-blocking pool-exhaustion handling, and graceful runtime fault degradation so exact drop accounting holds under saturation and faults.

**Independent Test**: Inject 80 ms per-frame latency (> 2× 30 fps interval) and fault rules into `FakeBackend`, plus simulate slow/failing Stage 3 output, and verify T1 never blocks, queue depths never exceed capacity, evicted handles return immediately to the pool, sequence gaps equal drop counts, and `produced == processed + dropped` holds with `in_use_count() == 0`.

### Tests for User Story 2 ⚠️

- [X] T018 [P] [US2] Write unit tests for `BoundedSpscQueue<T>` verifying fixed capacity, drop-oldest ordering, evicted item return for outside-lock handle reclamation, `QueueCounters` accuracy, `peak_depth` tracking, `close()` wakeup, and `drain_evict()` in `tests/unit/test_bounded_spsc_queue.cpp`
- [X] T019 [P] [US2] Write integration tests covering >= 2× Stage 2 slowdown saturation (non-blocking T1 cadence, `q1` drops matching sequence gaps), slow Stage 3 saturation (`q2` drops and `ResultPool` reclamation), `FakeBackend` fault injection (`dropped_infer_error`), and Stage 3 write error degradation (`dropped_output_error`) in `tests/integration/test_pipeline_saturation.cpp`

### Implementation for User Story 2

- [X] T020 [P] [US2] Add configurable simulated latency and call-indexed fault injection enforcing `data-model.md` §2.5 constraints on `FakeBackendConfig.simulated_latency`, `FaultRule.call_index`, and `FaultRule.Status` in `include/edgealpr/backends/fake_backend.hpp` and `src/backends/fake_backend.cpp`
- [X] T021 [US2] Wire non-blocking drop-oldest eviction cleanup (releasing evicted `FrameBufferHandle` and `ResultPool` shells strictly outside queue mutexes), pool-exhaustion non-blocking drop path (`dropped_pool_exhausted`), Stage 2 `infer()` error drop/release path (`dropped_infer_error`), and Stage 3 write-failure graceful degradation (`dropped_output_error`) in `src/core/pipeline.cpp` and `src/io/jsonl_writer.cpp` (depends on T017, T020)

**Checkpoint**: User Stories 1 and 2 both pass; saturation and fault-injection tests confirm zero blocking on capture, zero leaked handles, and exact drop accounting.

---

## Phase 5: User Story 3 - Runtime JSON Configuration, CPU Core Pinning & Fail-Loud Startup (Priority: P3)

**Goal**: Load and strictly validate Contract D `0.1.0` JSON runtime configuration via `nlohmann/json`, pre-validate CPU core IDs against `sched_getaffinity`, pin T1/T2/T3 via `pthread_setaffinity_np` before hot loops start, and fail loudly on any startup misconfiguration.

**Independent Test**: Start with valid config and verify each worker thread's active affinity matches its assigned CPU core; start with malformed JSON, unknown fields, `contract_version: "1.0.0"`, negative core ID (`-1` -> exit `1`), disallowed core ID (`999` -> exit `2`), undersized `buffer_pool_size`, or unsupported non-skeleton camera/backend/RTSP values and verify non-zero exit with clear diagnostics before any worker threads launch.

### Tests for User Story 3 ⚠️

- [X] T022 [P] [US3] Write unit tests for `ConfigLoader` covering valid Contract D `0.1.0` configs, missing/malformed JSON, unknown fields (`additionalProperties: false`), major contract version mismatch, numeric bounds (including negative core IDs), skeleton scope guards (`synthetic`/`fake`/`rtsp=false`), and undersized `buffer_pool_size` rejection in `tests/unit/test_config.cpp`
- [X] T023 [P] [US3] Write unit tests for `ThreadPinning` verifying valid `sched_getaffinity` core detection, `pthread_setaffinity_np` active thread mask verification, and fail-loud rejection of out-of-range or disallowed CPU core IDs in `tests/unit/test_thread_pinning.cpp`

### Implementation for User Story 3

- [X] T024 [P] [US3] Implement `RuntimeConfig` and strict `nlohmann/json` `ConfigLoader` validating all `data-model.md` §2.1 constraints (`RuntimeConfig.contract_version`, `RuntimeConfig.camera.source`, `RuntimeConfig.camera.width`, `RuntimeConfig.camera.height`, `RuntimeConfig.camera.fps`, `RuntimeConfig.camera.pixel_format`, `RuntimeConfig.camera.buffer_pool_size`, `RuntimeConfig.backend.type`, `RuntimeConfig.backend.precision`, `RuntimeConfig.backend.device_id`, `RuntimeConfig.backend.tensorrt_cache_dir`, `RuntimeConfig.thread_cpu_pinning.capture_core`, `RuntimeConfig.thread_cpu_pinning.inference_core`, `RuntimeConfig.thread_cpu_pinning.output_core`, `RuntimeConfig.thresholds.detector_conf`, `RuntimeConfig.thresholds.detector_nms_iou`, `RuntimeConfig.thresholds.ocr_conf`, `RuntimeConfig.thresholds.min_confirm_frames`, `RuntimeConfig.model_package_path`, `RuntimeConfig.logging.path`, `RuntimeConfig.logging.max_file_size_mb`, `RuntimeConfig.logging.max_rotated_files`, `RuntimeConfig.logging.queue_capacity`, `RuntimeConfig.rtsp.enabled`, `RuntimeConfig.q1_capacity`, `RuntimeConfig.q2_capacity`) and `RuntimeConfig -> PipelineOptions` adapter per `contracts/engine-cli-and-runtime.md` §2 in `include/edgealpr/io/config.hpp` and `src/io/config.cpp`
- [X] T025 [P] [US3] Implement Linux CPU affinity pre-validator (`sched_getaffinity`), per-thread `pthread_setaffinity_np` helper, and affinity query helper in `include/edgealpr/core/thread_pinning.hpp` and `src/core/thread_pinning.cpp`
- [X] T026 [US3] Integrate synchronized in-thread `pthread_setaffinity_np` startup handshake (fail-loud with clean thread join on pinning failure) driven by `PipelineOptions` into `include/edgealpr/core/pipeline.hpp` and `src/core/pipeline.cpp` (depends on T017, T024, T025)

**Checkpoint**: User Stories 1, 2, and 3 all pass; config validation and per-thread CPU core pinning are verified with zero silent fallbacks.

---

## Phase 6: User Story 4 - Graceful Shutdown on SIGINT & Shutdown Metrics Report (Priority: P4)

**Goal**: Provide async-signal-safe `sigaction(SIGINT)` self-pipe termination, deterministic ordered 3-thread shutdown (< 5 s, zero leaked threads/buffers), single-writer fixed-bucket `LatencyHistogram` (`steady_clock`, `p50`/`p95`/`p99`), structured shutdown metrics report on `stderr`, and the `edgealpr_engine` CLI executable.

**Independent Test**: Run `edgealpr_engine` at 30 fps synthetic input, send `SIGINT` (both immediately and after sustained runtime), and verify clean exit (`0`) within 5 seconds, zero leaked threads, `in_use_at_shutdown: 0`, `stderr` metrics report showing `p50`/`p95`/`p99` per stage + queue depths + `accounting_ok: true (produced == processed + dropped_total)`, and pure valid JSONL on `stdout`.

### Tests for User Story 4 ⚠️

- [X] T027 [P] [US4] Write unit tests for `LatencyHistogram` and `PipelineMetrics` verifying O(1) zero-allocation recording, `p50`/`p95`/`p99`/`min`/`max` percentile accuracy across microsecond-to-second ranges, empty-histogram (`count == 0`) safety, exact accounting check, and shutdown report formatting in `tests/unit/test_metrics.cpp`
- [X] T028 [US4] Add `SIGINT` graceful shutdown integration tests (immediate `SIGINT` before first frame, repeated `SIGINT`, mid-flight shutdown under load, exit latency < 5 s, exact `produced == processed + dropped`, `in_use_count() == 0`) to `tests/integration/test_pipeline_e2e.cpp` (depends on T013)

### Implementation for User Story 4

- [X] T029 [P] [US4] Implement single-writer fixed-bucket `LatencyHistogram` and `PipelineMetrics` + `stderr` shutdown report formatter enforcing `data-model.md` §2.6 constraints (`LatencyHistogram.buckets_`, `LatencyHistogram.overflow_count`, `LatencyHistogram.count`, `LatencyHistogram.min_ns`, `LatencyHistogram.max_ns`, `LatencyHistogram.sum_ns`, `PipelineMetrics.stage1_capture`, `PipelineMetrics.stage2_inference`, `PipelineMetrics.stage3_output`, `PipelineMetrics.end_to_end`, `PipelineMetrics.frames_produced`, `PipelineMetrics.frames_processed`, `PipelineMetrics.dropped_pool_exhausted`, `PipelineMetrics.dropped_q1_overflow`, `PipelineMetrics.dropped_infer_error`, `PipelineMetrics.dropped_q2_overflow`, `PipelineMetrics.dropped_output_error`, `PipelineMetrics.dropped_shutdown`) matching `contracts/engine-cli-and-runtime.md` §4 in `include/edgealpr/core/metrics.hpp` and `src/core/metrics.cpp`
- [X] T030 [P] [US4] Implement RAII `SignalHandler` using `sigaction(SIGINT)` + non-blocking self-pipe (`pipe2` + `poll`) with async-signal-safe repeated-signal handling per `research.md` §R3 in `include/edgealpr/io/signal_handler.hpp` and `src/io/signal_handler.cpp`
- [X] T031 [US4] Wire single-writer per-stage & end-to-end `steady_clock` latency recording and ordered shutdown sequence (stop/join T1 -> stop/evict/join T2 -> close/drain/join T3 -> pool/accounting verification) into `include/edgealpr/core/pipeline.hpp` and `src/core/pipeline.cpp` (depends on T021, T026, T029, T030)
- [X] T032 [US4] Implement `edgealpr_engine` CLI entry point (`--config`, `--duration-sec`, `--fake-latency-ms`, `--help`, exit codes `0`/`1`/`2`, `SignalHandler` wait loop, `stderr` metrics report) per `contracts/engine-cli-and-runtime.md` §1 in `src/main.cpp` (depends on T024, T029, T030, T031)

**Checkpoint**: All 4 user stories are complete and independently verified; `edgealpr_engine` runs end to end with `SIGINT` shutdown and full `stderr` metrics reporting.

---

## Phase 7: Polish & Cross-Cutting Verification

**Purpose**: Verify all Constitution Quality Gates across presets, static analysis (`clang-tidy`), `aarch64` cross-compilation, sanitizers, Valgrind, and 60-second 30 fps soak runs.

- [X] T033 [P] Verify Constitution Principle III include isolation (confirm zero vendor/third-party headers, zero `fake_backend.hpp`, and zero `nlohmann/json` includes in `include/edgealpr/core/` and `src/core/`) and run `clang-tidy` against `build/debug/compile_commands.json` using `.clang-tidy` (Constitution Principles II & VIII) across `src/`
- [X] T034 Build and pass full `ctest` suite under `debug`, `release`, `asan-ubsan`, and `tsan` CMake presets (`-Wall -Wextra -Werror`) per `quickstart.md` §2.1–2.4
- [X] T035 [P] Verify ARM64 cross-compilation cleanliness using the `aarch64-cross` CMake preset (`cmake/toolchains/aarch64-linux-gnu.cmake`, Constitution Principle IX) per `quickstart.md` §2.5
- [X] T036 Execute `quickstart.md` §3 validation scenarios: 60-second 30 fps `SIGINT` soak runs under `release`, `asan-ubsan`, `tsan`, and Valgrind `memcheck` (`--leak-check=full --show-leak-kinds=all --errors-for-leak-kinds=all`), plus 80 ms saturation and fail-loud startup checks (exit `1` vs `2`); confirm zero leaks, zero sanitizer findings, valid JSONL on `stdout`, and `accounting_ok: true`

---

## Dependencies & Execution Order

### Phase Dependencies

- **Phase 1 (Setup)**: No dependencies — start immediately (`T001`–`T006`).
- **Phase 2 (Foundational)**: Depends on Phase 1 (`T001`–`T006`) — **BLOCKS all user stories**.
- **Phase 3 (US1 - MVP)**: Depends on Phase 2 (`T007`–`T010`).
- **Phase 4 (US2 - Backpressure)**: Depends on Phase 2 (`T007`–`T009`) and integrates into US1's `FakeBackend` / `Pipeline` (`T014`, `T017`).
- **Phase 5 (US3 - Config & Pinning)**: `ConfigLoader` (`T024`) and `ThreadPinning` (`T025`) depend only on Phase 1/2 and can be built in parallel with US1/US2; wiring (`T026`) integrates into `Pipeline` (`T017`).
- **Phase 6 (US4 - SIGINT & Metrics)**: `LatencyHistogram`/`PipelineMetrics` (`T029`) and `SignalHandler` (`T030`) depend only on Phase 1 and can be built in parallel with US1–US3; wiring (`T031`) and `main.cpp` (`T032`) integrate after `T021`/`T026`.
- **Phase 7 (Polish & Verification)**: Depends on all user stories (`T001`–`T032`) being complete.

### User Story Dependency Graph

```text
Phase 1 (Setup) -> Phase 2 (Foundational: FrameBufferPool, ResultPool, BoundedSpscQueue)
                         │
                         ├──> Phase 3: US1 (MVP: FakeBackend, SyntheticSource, JsonlWriter, Pipeline)
                         │         │
                         │         ├──> Phase 4: US2 (Drop-Oldest Saturation & Runtime Faults)
                         │         │
                         │         └──> Phase 5: US3 (JSON Config & pthread_setaffinity_np)
                         │                   │
                         │                   └──> Phase 6: US4 (sigaction SIGINT, LatencyHistogram, CLI main)
                         │                             │
                         │                             └──> Phase 7: Polish (clang-tidy, aarch64, ASan/UBSan, TSan, Valgrind, 60s Soak)
```

### Parallel Opportunities

- **Phase 1**: `T003`, `T004`, `T005`, `T006` run in parallel once `T001` creates directories.
- **Phase 2**: `T007` (`FrameBufferPool`), `T008` (`ResultPool`), `T009` (`BoundedSpscQueue`), and `T010` (pool tests) touch distinct files and run in parallel.
- **Phase 3 (US1)**: All three test files (`T011`, `T012`, `T013`) run in parallel; `T014` (`FakeBackend`), `T015` (`SyntheticFrameSource`), and `T016` (`JsonlWriter`) run in parallel before `T017` (`Pipeline`).
- **Phase 4 (US2)**: `T018`, `T019`, and `T020` run in parallel before `T021`.
- **Phase 5 (US3)**: `T022`, `T023`, `T024`, and `T025` all touch distinct files and run in parallel before `T026`.
- **Phase 6 (US4)**: `T027`, `T029`, and `T030` run in parallel before `T031` and `T032`.
- **Phase 7 (Polish)**: `T033` (`clang-tidy`/include audit) and `T035` (`aarch64-cross`) run in parallel with `T034` (`ctest` presets).

---

## Parallel Example: User Story 1

```bash
# Write User Story 1 tests in parallel:
T011: tests/conformance/test_inference_backend_conformance.cpp
T012: tests/unit/test_jsonl_writer.cpp
T013: tests/integration/test_pipeline_e2e.cpp

# Implement independent User Story 1 stage components in parallel:
T014: include/edgealpr/backends/fake_backend.hpp + src/backends/fake_backend.cpp
T015: include/edgealpr/io/synthetic_source.hpp + src/io/synthetic_source.cpp
T016: include/edgealpr/io/jsonl_writer.hpp + src/io/jsonl_writer.cpp

# Then integrate into the three-thread Pipeline orchestrator:
T017: include/edgealpr/core/pipeline.hpp + src/core/pipeline.cpp
```

---

## Implementation Strategy

### MVP First (User Story 1 Only)

1. Complete Phase 1 (Setup) + Phase 2 (Foundational).
2. Complete Phase 3 (User Story 1 — `FakeBackend`, `SyntheticFrameSource`, `JsonlWriter`, `Pipeline`).
3. **STOP & VALIDATE**: Run `test_frame_buffer_pool`, `test_inference_backend_conformance`, `test_jsonl_writer`, and `test_pipeline_e2e` to prove end-to-end 3-thread handle flow and zero hot-path allocations.

### Incremental Delivery

1. Setup + Foundational (`T001`–`T010`) -> Build presets, `.clang-tidy`, `aarch64` toolchain, core pools, and bounded queue ready.
2. Add US1 (`T011`–`T017`) -> Working 3-thread synthetic MVP pipeline.
3. Add US2 (`T018`–`T021`) -> Proven non-blocking backpressure and fault resilience.
4. Add US3 (`T022`–`T026`) -> Contract D JSON config validation and deterministic CPU core pinning.
5. Add US4 (`T027`–`T032`) -> `SIGINT` graceful shutdown, `p50`/`p95`/`p99` histograms, and runnable `edgealpr_engine` CLI.
6. Polish (`T033`–`T036`) -> Full `clang-tidy`, `aarch64-cross`, `debug`/`release`/`asan-ubsan`/`tsan`, and Valgrind 60-second soak sign-off.

---

## Phase 8: Convergence

- [X] T037 CRITICAL: Ignore `SIGPIPE` in `SignalHandler` (restoring prior disposition on destruction) and handle broken-pipe `EPIPE` errors cleanly in `JsonlWriter` (with regression test) so broken `stdout`/file destinations increment `dropped_output_error` and release handles without terminating the pipeline per Constitution VI, FR-016 (contradicts)
- [X] T038 Synchronize `SyntheticFrameSource::notify_stop()` under `wait_mu_` before `wait_cv_.notify_all()` in `src/io/synthetic_source.cpp` to eliminate the lost-wakeup race on shutdown, and add a low-FPS immediate-stop test in `tests/integration/test_pipeline_e2e.cpp` per FR-013 (partial)
- [X] T039 Validate optional `rtsp` fields (`host`, `port`, `path`, `width`, `height`, `fps`, `bitrate_kbps`) whenever present in `src/io/config.cpp` even when `rtsp.enabled` is `false`, and add negative schema tests in `tests/unit/test_config.cpp` per FR-010 (partial)
- [X] T040 Verify Stage 2 (`t2_inference_`) active CPU affinity mask alongside Stage 1 and Stage 3 in `tests/unit/test_thread_pinning.cpp` per SC-006 (partial)
- [X] T041 Validate concrete `input.byte_size` against `input.shape` and `input.dtype` for dynamic input shapes in `FakeBackend::infer()` (`src/backends/fake_backend.cpp`) and add a conformance check in `tests/conformance/test_inference_backend_conformance.cpp` per CONF-06 (partial)

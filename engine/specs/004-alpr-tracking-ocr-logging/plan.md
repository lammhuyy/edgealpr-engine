# Implementation Plan: ALPR Plate Tracking, OCR Gating & JSONL Persistence

**Branch**: `004-alpr-tracking-ocr-logging` | **Date**: 2026-12-08 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/004-alpr-tracking-ocr-logging/spec.md`

## Summary

Extend `edgealpr-engine` with stateful multi-frame plate tracking, confidence-based OCR gating, and non-blocking per-track JSONL persistence on top of the existing `detect -> OCR` pipeline:
- **Tracking (`src/tracker/`)**: Fixed-capacity (`default 64`) preallocated track table with deterministic greedy IoU association (`iou >= 0.3`, Hungarian deferred unless justified by a measured crossing failure), `N`-frame confirmation (`default 3`), `M`-frame missed-frame expiry (`default 15`), and counted overflow drops when full. Zero heap allocations after startup.
- **OCR Gating (`src/vision/ocr_gate/` & `src/vision/alpr_inference_stage.cpp`)**: Refactor `AlprInferenceStage::process` into `detect -> track -> gate -> OCR`, reusing `Preprocessor`, `ocr_pre_.process_crop()`, `OnnxRuntimeBackend`/`FakeBackend`, and `OcrPostprocessor` (CTC decode) unchanged. Under `ocr.gating: "on"`, OCR runs once upon track confirmation with up to `3` retries below `0.6` confidence retaining the best result, and `DetectionResult::ocr_results[i]` is populated only on frames where OCR ran. Under `ocr.gating: "off"`, pre-change per-detection per-frame OCR behavior is preserved verbatim as the benchmark and regression baseline.
- **Async Log Writer (`src/io/log_writer/`)**: Single internal helper thread (`T3_helper`) owned by T3 and fed exclusively through a bounded drop-newest SPSC queue (`LogRecordQueue`) of POD `FixedLogRecord`s. `T3_helper` formats JSONL lines via `nlohmann/json` and writes through `RotatingFile` with size-based rotation (`default 10 MB`). Slow or full disks drop newest log records with exact counting and never stall T1/T2/T3.
- **Schema Validation & Benchmarking**: Test-only schema validation against `../contracts/external-outputs/log_record.schema.json` across unit/integration tests; optional `--benchmark-out <path.json>` CLI flag and `scripts/benchmark_alpr.py` producing per-mode JSON summaries (`ocr_calls`, `frames`, `cpu_time`, `accuracy`) for downstream reporting. All tests execute via `scripts/test.sh`.

## Technical Context

**Language/Version**: C++17 (`-std=c++17`, `-Wall -Wextra -Werror -Wpedantic`)

**Primary Dependencies**:
- `nlohmann/json` (`3.11.3`, startup runtime config parsing, off-hot-path `T3_helper` JSONL serialization, shutdown benchmark JSON emission, and test-only JSON Schema validation)
- Existing `edgealpr_core`, `edgealpr_io`, `edgealpr_model_package`, `edgealpr_vision`, `edgealpr_backends`, `edgealpr_capture`, and optional `edgealpr_backend_onnxruntime` (`EDGEALPR_ENABLE_ONNXRUNTIME`) / `GStreamer 1.x` (`EDGEALPR_ENABLE_GSTREAMER`)
- CMake `>= 3.20`, `CMakePresets.json`, GoogleTest (`v1.14.0`), and `scripts/test.sh`

**Storage**: Startup-only config/model-package reads; runtime JSONL append + size-based rotation (`.1`..`.N`, default `10 MB`) executed solely on `T3_helper`; optional shutdown benchmark JSON write.

**Testing**: GoogleTest suites run via `./scripts/test.sh <preset>` (`debug`, `debug-ort`, `debug-ort-gst`, `asan-ubsan`, `tsan`):
- `test_tracker` (birth, greedy IoU association, `N=3` confirmation, `< M` occlusion, `M=15` expiry, capacity `64` overflow counting, `EDGEALPR_ENABLE_ALLOC_TRAP` zero-alloc check)
- `test_ocr_gate` (gating `"on"` vs `"off"`, `<= 3` retries below `0.6`, best-result retention, sparse `DetectionResult`, early finalization, expiry/shutdown flush)
- `test_async_log_writer` (bounded drop-newest queue, `T3_helper` CPU pinning, `nlohmann/json` serialization, size-based rotation, error/disk-full handling, schema validation against `../contracts/external-outputs/log_record.schema.json`)
- `test_pipeline_throttled_sink` (unchanged Stage 2 inference latency under throttled sink + exact drop counters)
- Extended `test_config`, `test_onnxruntime_startup_and_pipeline`, and `test_gst_file_source` (regression parity with `ocr.gating: "off"` + gated end-to-end verification)

**Target Platform**: Linux `x86_64` and Linux `aarch64` (Raspberry Pi 5 cross-compile via `aarch64-cross-ort`).

**Project Type**: Native C++17 static libraries (`edgealpr_core`, `edgealpr_tracker`, `edgealpr_vision`, `edgealpr_io`, `edgealpr_capture`, `edgealpr_model_package`, `edgealpr_backends`, optional `edgealpr_backend_onnxruntime`) + `edgealpr_engine` CLI binary.

**Performance Goals**: Gated OCR call ratio `< 0.1` (`ocr_calls / frames`) in the common case on recorded plate clips; zero hot-path heap allocations on T1, T2 (`detect -> track -> gate -> OCR`), and T3 (`push to LogRecordQueue`); unchanged Stage 2 inference latency under throttled/stalled log storage; clean 10-minute continuous run.

**Constraints**: No modifications to `../contracts/pipeline-messages/messages.hpp` (`0.1.0`) or `../contracts/external-outputs/log_record.schema.json` (`0.1.0`); `Preprocessor`, `OnnxRuntimeBackend`, and `OcrPostprocessor` (CTC decode) reused unchanged; schema validation in tests only; non-goals (re-identification, multi-camera, super-resolution, remote upload, database, RTSP) excluded.

**Scale/Scope**: New `src/tracker/`, `src/vision/ocr_gate/`, and `src/io/log_writer/` modules; refactored `AlprInferenceStage::process`; backward-compatible `core` (`ResultPool`/`Stage2Packet`, `Pipeline`, `Metrics`) and `io/config` (`0.3.0`) extensions; benchmark script and unit/integration tests.

## Constitution Check

*Violations only (Principles II RAII & Explicit Ownership, III Backend-Agnostic Core, IV Three-Thread Model with Owned Resources [amended v1.0.1 for T3 single log-writer helper + bounded drop-newest queue + core pinning], V Bounded Queues & Backpressure, VI Fail-Loud Startup / Graceful Runtime Errors, VIII Measured Not Assumed, IX Build Discipline, and X Scope Control pass pre- and post-design without violation):*

1. **Principle I — Hot-Path Discipline**:
   - *Violation*: `nlohmann/json` object construction and string dumping allocate small heap buffers per finalized track inside `T3_helper` (`AsyncLogWriter::run_writer()`), off the hot path behind bounded drop-newest `LogRecordQueue`. (All hot-path stages — T1 capture, T2 `detect -> track -> gate -> OCR`, and T3 enqueue into `LogRecordQueue` — perform zero heap allocations after startup.)
   - *Justification*: Explicitly mandated by the design (`nlohmann/json` for serialization on the T3 log-writer helper thread); bounded behind `q_log_` so it never affects T1/T2/T3 latency. Recorded in `Complexity Tracking`.
2. **Principle VII — Contract Fidelity (`external-outputs` `0.1.0`)**:
   - *Violation*: Extends `../contracts/external-outputs/runtime_config.schema.json` backward-compatibly (`0.3.0`) with optional `ocr` (`gating`, `max_retries`), `tracker` (`max_tracks`, `min_confirm_frames`, `max_missed_frames`, `iou_threshold`), and `thread_cpu_pinning.log_writer` fields, while keeping `0.1.0` / `0.2.0` configs valid and keeping `log_record.schema.json` and `messages.hpp` at `0.1.0`.
   - *Justification*: Required to configure `ocr.gating: on | off`, tracker bounds (`N=3`, `M=15`, capacity `64`), OCR retries (`3`), and `T3_helper` CPU core pinning without breaking existing configs. Recorded in `Complexity Tracking`.

**Gate Result**: **PASS WITH JUSTIFIED VIOLATIONS** (verified pre- and post-design).

## Threads, Queues, and Ownership

```text
+-----------------------------------------------------------------------------------+
|                                  Startup (Main Thread)                            |
|  - Validates RuntimeConfig (0.1.0/0.2.0/0.3.0) & ModelPackage (SHA-256)           |
|  - Preallocates FrameBufferPool, ResultPool (Stage2Packet), Tracker table (64),   |
|    AlprInferenceStage det/ocr buffers, Q1, Q2, and AsyncLogWriter LogRecordQueue  |
|  - Validates CPU affinity cores for T1, T2, T3, and T3_helper before thread spawn |
+-----------------------------------------------------------------------------------+
          |                          |                              |
          v                          v                              v
+-------------------+      +-----------------------+      +-------------------------+
| T1: Capture       |      | T2: Inference         |      | T3: Output              |
| Core: capture     |      | Core: detector/infer  |      | Core: logger            |
| Owns:             |      | Owns:                 |      | Owns:                   |
| - IFrameSource    |      | - AlprInferenceStage  |      | - IResultSink           |
|   (Synthetic/Gst) |      |   - Preprocessor      |      |   (AsyncLogWriter)      |
|                   |      |   - Det & OCR Backend |      |                         |
|                   |      |   - Tracker (64 cap)  |      |   Converts Detection /  |
| Acquires slot     |      |   - OcrGate           |      |   FinalizedTrackRecord  |
| from FramePool    |      |   - Prealloc OCR buf  |      |   to POD FixedLogRecord |
|                   |      |                       |      |   (0 heap allocs)       |
|                   |      | Releases evicted/err  |      |                         |
|                   |      | handles; runs         |      | Releases FrameBuffer    |
|                   |      | detect->track->gate   |      | & Stage2Packet back to  |
|                   |      | ->OCR (0 allocs)      |      | pools immediately       |
+---------+---------+      +-----------+-----------+      +------------+------------+
          |                            ^  |                            ^  |
          |  push_drop_oldest          |  |  push_drop_oldest          |  | try_push_drop_newest
          |  (never blocks T1)         |  |  (never blocks T2)         |  | (never blocks T3)
          v                            |  v                            |  v
   +-------------+              +-------------+                 +---------------+
   |     Q1      |              |     Q2      |                 |     Q_log     |
   | Bounded SPSC|              | Bounded SPSC|                 | Bounded SPSC  |
   | Drop-Oldest |              | Drop-Oldest |                 | Drop-Newest   |
   | Payload:    |              | Payload:    |                 | Payload:      |
   | Frame       |              | Stage2Packet|                 | FixedLogRecord|
   | (1..N)      |              | (Detection  |                 | (POD, 0 alloc)|
   +-------------+              | + Finalized)|                 +-------+-------+
                                +-------------+                         |
                                                                        | pop_wait
                                                                        v
                                                          +-----------------------------+
                                                          | T3_helper: Log Writer       |
                                                          | Core: log_writer (or logger)|
                                                          | Owns:                       |
                                                          | - RotatingFile (POSIX fd)   |
                                                          | - nlohmann::json serializer |
                                                          |                             |
                                                          | Formats UTC + json.dump()   |
                                                          | Rotates at max_file_size_mb |
                                                          | Counts write/rotate errors  |
                                                          +-----------------------------+

Shared Pools (Mutex-Protected O(1) Slot Borrowing, Preallocated Once at Startup):
  - FrameBufferPool : Borrowed by T1 -> moved via Q1 -> T2 -> moved via Q2 -> T3 -> released
  - ResultPool      : Borrowed by T2 -> moved via Q2 -> T3 -> released (preserves capacities)
```

### CMake Target Dependency Graph

```text
edgealpr_contracts (INTERFACE: ../contracts/pipeline-messages, ../contracts/inference-backend)
  ^
  |--- edgealpr_core (STATIC: pools [Stage2Packet], SPSC queue, metrics, process_memory, pinning, pipeline)
  |
  |--- edgealpr_tracker (STATIC: src/tracker/tracker.cpp; PUBLIC: edgealpr_contracts)
  |
  |--- edgealpr_vision (STATIC: preprocess, det_post, ocr_post, src/vision/ocr_gate/ocr_gate.cpp,
  |        |                   alpr_inference_stage.cpp)
  |        `-- PUBLIC: edgealpr_contracts, edgealpr_core, edgealpr_model_package, edgealpr_tracker
  |
  `--- edgealpr_io (STATIC: config, synthetic_source, jsonl_writer, signal_handler,
           |               src/io/log_writer/rotating_file.cpp, src/io/log_writer/async_log_writer.cpp)
           `-- PUBLIC: edgealpr_contracts, edgealpr_core, nlohmann_json::nlohmann_json
```

## Project Structure

### Documentation (this feature)

```text
specs/004-alpr-tracking-ocr-logging/
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 decisions (R1–R6)
├── data-model.md                        # Phase 1 entities, state machines, benchmark schema
├── quickstart.md                        # Phase 1 test/benchmark/endurance validation guide
├── checklists/
│   └── requirements.md                  # Spec quality checklist
└── contracts/
    └── alpr-interfaces.md               # Runtime config 0.3.0, C++17 & CLI/benchmark contracts
```

### Source Code (repository root: `engine/`, plus `contracts/`)

```text
contracts/external-outputs/
└── runtime_config.schema.json           # Minor extension 0.3.0 (ocr, tracker, log_writer pinning)

engine/
├── CMakeLists.txt                       # Add edgealpr_tracker, ocr_gate.cpp, log_writer/*.cpp
├── scripts/
│   ├── test.sh                          # Existing build + CTest runner (all suites invoked here)
│   └── benchmark_alpr.py                # Runs gating "on" vs "off" benchmark, schema-checks JSONL, emits JSON
├── configs/
│   ├── file_source_example.json         # Updated with optional ocr/tracker defaults or benchmark configs
│   └── alpr_bench_example.json          # Sample runtime config with ocr.gating & tracker sections
├── include/edgealpr/
│   ├── core/
│   │   ├── metrics.hpp                  # Add ocr_calls, tracker stats, log_queue/written/errors, cpu/wall time
│   │   ├── pipeline.hpp                 # Stage2Packet hooks in IFrameProcessor/IResultSink, log_writer_core, flush
│   │   ├── result_pool.hpp              # Pool Stage2Packet (DetectionResult + pre-reserved FinalizedTrackRecord)
│   │   └── thread_pinning.hpp           # Validate optional 4th core (log_writer_core)
│   ├── io/
│   │   ├── config.hpp                   # Add OcrConfig, TrackerRuntimeConfig, ThreadCpuPinningConfig::log_writer_core
│   │   └── log_writer/
│   │       ├── log_record_queue.hpp     # Fixed-capacity drop-newest SPSC queue + FixedLogRecord POD
│   │       ├── rotating_file.hpp        # Size-based rotating POSIX fd writer (default 10 MB, .1..N)
│   │       └── async_log_writer.hpp     # T3-owned IResultSink spawning pinned T3_helper + nlohmann/json
│   ├── tracker/
│   │   └── tracker.hpp                  # Greedy IoU association, N=3 confirm, M=15 expiry, 64-slot table
│   └── vision/
│       ├── ocr_gate.hpp                 # OcrGate policy (threshold 0.6, <= 3 retries, best-read tracking)
│       └── alpr_inference_stage.hpp     # Refactored config/stats/flush_finalized keeping 3-arg compat
├── src/
│   ├── core/
│   │   ├── metrics.cpp                  # Format tracker, OCR calls/ratio, and log-writer stats
│   │   ├── pipeline.cpp                 # Stage2Packet transport, EOS/stop track flush, sink start/stop
│   │   ├── result_pool.cpp              # Pre-reserve & recycle Stage2Packet
│   │   └── thread_pinning.cpp           # Validate capture/inference/output/log_writer cores
│   ├── io/
│   │   ├── config.cpp                   # Parse/validate ocr.*, tracker.*, thread_cpu_pinning.log_writer
│   │   └── log_writer/
│   │       ├── rotating_file.cpp        # Size rotation, line-atomicity, error/delay hooks
│   │       └── async_log_writer.cpp     # T3_helper thread, pinning handshake, nlohmann/json dump
│   ├── tracker/
│   │   └── tracker.cpp                  # Zero-alloc greedy IoU tracker implementation
│   ├── vision/
│   │   ├── ocr_gate/
│   │   │   └── ocr_gate.cpp             # OcrGate state transitions & finalization rules
│   │   └── alpr_inference_stage.cpp     # Refactored into detect -> track -> gate -> OCR
│   └── main.cpp                         # Wire AsyncLogWriter, stage tracker/gating cfg, --benchmark-out
└── tests/
    ├── CMakeLists.txt                   # Register new unit & integration tests with alloc traps
    ├── unit/
    │   ├── log_record_schema_validator.hpp  # Test-only Draft 2020-12 validator loading log_record.schema.json
    │   ├── test_tracker.cpp                 # Birth, greedy IoU, N=3 confirm, occlusion, M=15 expiry, 64 cap
    │   ├── test_ocr_gate.cpp                # Gating on/off, <= 3 retries, best result, sparse DetectionResult
    │   ├── test_async_log_writer.cpp        # Drop-newest queue, pinning, rotation, disk-full, schema valid
    │   └── test_config.cpp                  # Extended for ocr.*, tracker.*, log_writer pinning validation
    └── integration/
        ├── test_pipeline_throttled_sink.cpp     # Throttled sink: Stage 2 latency unchanged, exact drops
        ├── test_onnxruntime_startup_and_pipeline.cpp # Extended for gating on vs off parity & schema checks
        └── test_gst_file_source.cpp             # Extended for gated file-source run + schema validation
```

**Structure Decision**: Organize the new domain modules exactly along the requested boundaries (`src/tracker/`, `src/vision/ocr_gate/`, and `src/io/log_writer/`), preserve `AlprInferenceStage`'s underlying `Preprocessor`, `OnnxRuntimeBackend`, and CTC `OcrPostprocessor` unchanged, keep schema validation strictly inside `tests/`, and run all suites through `scripts/test.sh`.

## Complexity Tracking

| Violation | Why Needed | Simpler Alternative Rejected Because |
| --- | --- | --- |
| **Principle I**: `nlohmann/json` object creation and `.dump()` heap allocations inside `T3_helper` (`AsyncLogWriter`) | Explicitly specified to use `nlohmann/json` for log record serialization on the dedicated log-writer helper thread inside T3. Allocations occur strictly off the T1/T2/T3 hot paths behind bounded drop-newest `LogRecordQueue`. | Custom `snprintf` formatting would bypass `nlohmann/json`; serializing on T3 would put allocations directly on the output thread's hot path. |
| **Principle VII**: Backward-compatible `external-outputs` `0.3.0` config extension (`ocr`, `tracker`, `thread_cpu_pinning.log_writer`) | Runtime configuration must expose `ocr.gating: on \| off`, OCR retry count, tracker thresholds/capacity (`N=3`, `M=15`, `64`), and `T3_helper` core pinning while keeping all existing `0.1.0`/`0.2.0` configs and `log_record.schema.json` `0.1.0` unbroken. | Hardcoding gating/tracker/pinning values would violate runtime configurability; breaking `0.1.0`/`0.2.0` schemas would regress existing tests. |

# Implementation Plan: Engine Pipeline Skeleton

**Branch**: `001-engine-pipeline-skeleton` | **Date**: 2026-11-29 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/001-engine-pipeline-skeleton/spec.md`

## Summary

Build the C++17 three-thread producer-consumer engine skeleton (`capture -> inference -> output`) running end to end with a synthetic frame source and `FakeBackend`, implementing contracts `pipeline-messages` `0.1.0` and `inference-backend` `0.1.0` directly from `../contracts/` alongside `external-outputs` `0.1.0` config/JSONL schemas. Frames are drawn from a fixed startup-allocated `FrameBufferPool` and moved across stages by `FrameBufferHandle` (zero pixel copies), paired with a pre-reserved `ResultPool` and zero-allocation JSONL formatting so the hot path performs zero heap allocations. Inter-stage communication uses bounded SPSC drop-oldest queues (`BoundedSpscQueue<T>` using short O(1) critical sections + `std::condition_variable`, selected via [research.md](research.md#r1-spsc-queue-lock-free-vs-mutex-based-with-drop-oldest-hot-path-trade-off)), `pthread_setaffinity_np` CPU pinning from `nlohmann/json` runtime config, `std::chrono::steady_clock` latency histograms, and `sigaction` self-pipe graceful shutdown with exact frame accounting (`produced == processed + dropped`).

## Technical Context

**Language/Version**: C++17 (`-std=c++17`, `-Wall -Wextra -Werror -Wpedantic`)

**Primary Dependencies**:
- Standard C++17 Library + POSIX/Linux Threads (`pthread_setaffinity_np`, `sched_getaffinity`, `sigaction`, `pipe2`, `poll`)
- `nlohmann/json` (startup JSON runtime config parsing & validation only; never used on hot path)
- Canonical monorepo `0.1.0` contract headers in `../contracts/pipeline-messages/messages.hpp` and `../contracts/inference-backend/inference_backend.hpp`
- CMake >= 3.20 with `CMakePresets.json` (`debug`, `release`, `asan-ubsan`, `tsan`)

**Storage**: Startup-only read of JSON runtime config file; append/stream JSONL records to `stdout` or configured file path (no database; log rotation deferred to later milestone).

**Testing**: GoogleTest (unit tests, `FakeBackend` conformance suite `CONF-01`/`CONF-05`–`CONF-08`/`CONF-11`–`CONF-16`, hot-path `operator new` zero-allocation trap, backpressure saturation, CPU pinning, `SIGINT` shutdown & 60s soak tests) under `debug`, `asan-ubsan`, `tsan`, and Valgrind `memcheck` (`release`).

**Target Platform**: Linux (`x86_64` workstations and `aarch64` Raspberry Pi 5; POSIX/Linux C++17 with zero x86-only intrinsics).

**Project Type**: Native C++17 real-time library (`edgealpr_core`, `edgealpr_backends`, `edgealpr_io`) + CLI executable (`edgealpr_engine`).

**Performance Goals**: Sustained 30 fps synthetic input for 60+ seconds (~1,800 frames) with sub-millisecond skeleton per-stage latency, non-blocking capture cadence under >= 2× downstream slowdown, and graceful shutdown < 5 s on `SIGINT`.

**Constraints**: Zero hot-path heap allocations, zero pixel copies between stages, zero unbounded lock waits, zero camera/ML/tracker/RTSP dependencies, exact sequence accounting (`produced == processed + dropped`), zero ASan/UBSan/TSan/Valgrind findings.

**Scale/Scope**: Single-process 3-thread skeleton (~12–15 headers/sources across `core`, `backends`, `io`, plus comprehensive GoogleTest suite); strictly excludes ONNX Runtime, TensorRT, physical cameras, tracker, OCR models, and RTSP.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design.*

| # | Principle | Pre-Design Gate | Post-Design Verification & Enforcement Mechanism | Status |
| --- | --- | --- | --- | --- |
| **I** | **Hot-Path Discipline** (zero heap allocs, zero blocking I/O, zero unbounded lock waits; fixed startup buffer pool) | PASS | `FrameBufferPool` (cache-line aligned contiguous `std::vector<uint8_t>`) and `ResultPool` (pre-reserved `DetectionResult` vectors) allocated once at startup. `FakeBackend::infer()` uses preallocated output tensors; `JsonlWriter` formats into a fixed line buffer (no per-frame `nlohmann::json`). `BoundedSpscQueue<T>` uses O(1) ~30 ns critical sections with zero I/O or allocs inside the lock ([research.md §R1–R2](research.md)). Verified via `operator new` hot-path counter test and Valgrind. | **PASS** |
| **II** | **RAII and Explicit Ownership** (no naked `new`/`delete` or raw owning pointers) | PASS | Backing memory owned by `std::vector` inside RAII pools; `IInferenceBackend` owned via `std::unique_ptr` inside T2; `FrameBufferHandle` carries `pool_slot` + `generation` with double-release/stale checks and deterministic return on every exit/eviction path; signal pipe FDs wrapped in RAII `SignalHandler`. Verified by ASan, Valgrind, and `clang-tidy`. | **PASS** |
| **III** | **Backend-Agnostic Core** (only `inference_backend.hpp` in core; `FakeBackend` first-class) | PASS | `edgealpr_core` links only `edgealpr_contracts` + `Threads::Threads` (zero vendor headers). `FakeBackend` implements `IInferenceBackend` in `engine/src/backends/fake_backend.cpp` and passes `CONF-01`, `CONF-05`–`CONF-08`, `CONF-11`–`CONF-16`. | **PASS** |
| **IV** | **Three-Thread Model with Owned Resources** (T1 capture, T2 inference, T3 output; single-owner isolation; bounded queues only; CPU core pinning) | PASS | T1 owns `SyntheticFrameSource` + Stage 1 histogram; T2 owns `std::unique_ptr<IInferenceBackend>` + Stage 2 histogram; T3 owns `JsonlWriter` + Stage 3 & E2E histograms. Cross-thread communication occurs strictly via `q1`, `q2`, pool `acquire`/`release`, and atomic stop flag. Every thread pins via `pthread_setaffinity_np` from runtime config. Verified by TSan and affinity tests. | **PASS** |
| **V** | **Bounded Queues and Backpressure** (fixed capacity, drop-oldest, capture never blocks, drop counter increments) | PASS | `BoundedSpscQueue<T>` enforces fixed startup capacity, evicts oldest on full, returns evicted item for immediate outside-lock `FrameBufferPool::release`, increments `QueueCounters::dropped`, and never blocks T1. Verified by saturation tests (`SC-004`). | **PASS** |
| **VI** | **Fail-Loud Startup, Graceful Runtime Errors** (reject unknown major contract versions & bad config at startup; degrade gracefully on runtime faults; no hot-path exceptions) | PASS | `ConfigLoader` validates JSON syntax, `contract_version` major == `0`, strict schema (`additionalProperties: false`), `sched_getaffinity` core validity, and `buffer_pool_size >= q1_cap + q2_cap + 3` before spawning threads (exits non-zero with diagnostic). Runtime faults (`FakeBackend` errors, sink write errors) release handles, increment drop counters, and never throw on hot path. | **PASS** |
| **VII** | **Contract Fidelity** (`pipeline-messages`, `inference-backend`, `external-outputs` `0.1.0`; `model-package` `0.1.0` deferred to real-model milestone) | PASS | Consumes `../contracts/pipeline-messages/messages.hpp` and `../contracts/inference-backend/inference_backend.hpp` directly via `edgealpr_contracts`; validates config against `runtime_config.schema.json` and emits JSONL matching `log_record.schema.json`; runs parameterized GoogleTest conformance suite against `FakeBackend`. (`model-package` `0.1.0` checksum/ONNX manifest loader is explicitly out of scope per user Non-Goals "no real models" and will be added when real backends are introduced.) | **PASS** |
| **VIII** | **Measured, Not Assumed** (per-stage latency, queue depths, drops from day one; `-Wall -Wextra -Werror`, `clang-tidy`, sanitizers, Valgrind) | PASS | `PipelineMetrics` with fixed-bucket `LatencyHistogram` (`p50`/`p95`/`p99` via `steady_clock`), queue current/peak depths, and exact produced/processed/dropped report printed on shutdown. CMake enforces `-Wall -Wextra -Werror`, exports `compile_commands.json` with `.clang-tidy` ownership/safety checks, and defines `debug`, `release` (Valgrind), `asan-ubsan`, and `tsan` presets. | **PASS** |
| **IX** | **Build Discipline** (CMake, C++17, GoogleTest, `aarch64` cross-compile ready, optional backends as CMake options) | PASS | CMake 3.20+ with `CMakePresets.json` (including `aarch64-cross` preset + `cmake/toolchains/aarch64-linux-gnu.cmake`), `CMAKE_CXX_STANDARD 17`, GoogleTest (`find_package` + `FetchContent` fallback), `EDGEALPR_ENABLE_ONNXRUNTIME=OFF`, `EDGEALPR_ENABLE_TENSORRT=OFF`, `EDGEALPR_ENABLE_RTSP=OFF`, portable Linux C++17 (no x86 intrinsics). | **PASS** |
| **X** | **Scope Control** (MVP-first; RTSP & TensorRT stretch goals excluded) | PASS | Zero camera, zero ONNX Runtime, zero TensorRT, zero tracker, zero OCR model, zero RTSP code or dependencies. | **PASS** |

**Gate Result**: **ALL 10 PRINCIPLES PASS** (pre-design and post-design). Zero unjustified violations.

---

## Architecture Diagram: Threads, Queues, and Ownership

```text
+===================================================================================================+
|                             STARTUP (Main Thread — Allocations Allowed)                           |
|  1. ConfigLoader (nlohmann/json) -> validate Contract D schema, major==0, pool >= q1+q2+3         |
|  2. validate_cpu_cores() via sched_getaffinity()                                                  |
|  3. Preallocate: FrameBufferPool [N slots, 64B-aligned] + ResultPool [N pre-reserved vectors]     |
|  4. FakeBackend::load(ModelSpec) -> preallocate canned output tensors (0 allocs in infer())       |
|  5. Install sigaction(SIGINT) -> non-blocking self-pipe -> Main sleeps in poll()                  |
+===================================================================================================+
                                                  |
                (spawn T3, T2, T1; each pins via pthread_setaffinity_np before loop)
                                                  v

  +---------------------------------+                           +---------------------------------+
  |   THREAD 1: Capture (T1)        |                           |     FIXED POOLS (Startup)       |
  |   Pinned: core["capture"]       |                           |  +---------------------------+  |
  |   Owns:                         |   1. acquire() -> handle  |  | FrameBufferPool (N slots) |  |
  |    - SyntheticFrameSource       | <------------------------ |  |   slot_id + generation    |  |
  |    - stage1_latency_hist        |                           |  +---------------------------+  |
  |    - frames_produced counter    |                           |  +---------------------------+  |
  |    - dropped_pool counter       |                           |  | ResultPool (N shells)     |  |
  |                                 |                           |  |   pre-reserved vectors    |  |
  |   * Stamps seq_no (0,1,2...)    |                           |  +---------------------------+  |
  |   * Stamps steady_clock ns      |                           +---------------------------------+
  |   * NEVER blocks on downstream  |                             ^       ^         ^         ^
  +----------------+----------------+                             |       |         |         |
                   |                                              |       |         |         |
                   | move(Frame{handle, seq, ts})                 |       |         |         |
                   | [NO PIXEL COPY]                              |       |         |         |
                   v                                              |       |         |         |
  +---------------------------------+                             |       |         |         |
  |  Q1: BoundedSpscQueue<Frame>    |--- (if full: evict oldest) -+       |         |         |
  |  Fixed capacity (e.g., 4)       |    release(evicted.buffer)          |         |         |
  |  Drop-oldest + q1.dropped++     |    [outside queue mutex]            |         |         |
  +----------------+----------------+                                     |         |         |
                   |                                                      |         |         |
                   | pop_wait() -> Frame                                  |         |         |
                   v                                                      |         |         |
  +---------------------------------+                                     |         |         |
  |   THREAD 2: Inference (T2)      |                                     |         |         |
  |   Pinned: core["detector"]      |--- (if infer() returns error) ------+         |         |
  |   Owns:                         |    release(frame.buffer) +                    |         |
  |    - unique_ptr<IInferenceBackend>   dropped_infer_error++                      |         |
  |      (FakeBackend instance)     |                                               |         |
  |    - stage2_latency_hist        |  <-- ResultPool::acquire() (pre-reserved)     |         |
  |                                 |                                               |         |
  |   * Passes TensorView of frame  |                                               |         |
  |   * Decodes TensorViewSet       |                                               |         |
  |     ([boxes] + [plate_texts])   |                                               |         |
  |     via inference_backend.hpp   |                                               |         |
  |   * Moves handle -> DetectionResult                                             |         |
  +----------------+----------------+                                               |         |
                   |                                                                |         |
                   | move(DetectionResult{handle, seq, ts, boxes, tracks, ocr})     |         |
                   | [NO PIXEL COPY, NO VECTOR ALLOC]                               |         |
                   v                                                                |         |
  +---------------------------------+                                               |         |
  |  Q2: BoundedSpscQueue<DetResult>|--- (if full: evict oldest) -------------------+         |
  |  Fixed capacity (logging.q_cap) |    release(evicted.frame) +                             |
  |  Drop-oldest + q2.dropped++     |    ResultPool::release(evicted)                         |
  +----------------+----------------+    [outside queue mutex]                                |
                   |                                                                          |
                   | pop_wait() -> DetectionResult                                            |
                   v                                                                          |
  +---------------------------------+                                                         |
  |   THREAD 3: Output (T3)         |                                                         |
  |   Pinned: core["logger"]        |                                                         |
  |   Owns:                         |                                                         |
  |    - JsonlWriter (fixed line buf|                                                         |
  |      -> stdout or file)         |--- ALWAYS on completion or write error -----------------+
  |    - stage3_latency_hist        |    FrameBufferPool::release(res.frame)
  |    - e2e_latency_hist           |    ResultPool::release(res)
  |    - frames_processed counter   |    (frames_processed++ OR dropped_output_error++)
  +---------------------------------+

  SHUTDOWN ON SIGINT (Main Thread via sigaction self-pipe):
    stop T1 -> t1.join() -> stop T2 + close Q1 -> t2.join() [evict unstarted Q1 -> dropped_shutdown]
    -> close Q2 -> t3.join() [drain Q2] -> assert pool.in_use==0 & produced==processed+dropped
    -> print Shutdown Metrics Report (p50/p95/p99, queue depths, counters) to stderr
```

---

## Project Structure

### Documentation (this feature)

```text
engine/specs/001-engine-pipeline-skeleton/
├── plan.md                                # This file (/speckit-plan output)
├── research.md                            # Phase 0: SPSC vs mutex drop-oldest, zero-alloc, signal, histogram
├── data-model.md                          # Phase 1: Contract & engine entities + state machines
├── quickstart.md                          # Phase 1: Presets, Valgrind, sanitizers & 60s soak validation guide
├── contracts/
│   └── engine-cli-and-runtime.md          # Phase 1: CLI flags, exit codes, JSONL & metrics formats, module boundaries
├── checklists/
│   └── requirements.md                    # Spec quality checklist
└── tasks.md                               # Phase 2 output (/speckit-tasks — NOT created here)
```

### Source Code (`engine/` root)

```text
engine/
├── .clang-tidy                            # Ownership, bugprone, concurrency & modernize static-analysis checks
├── CMakeLists.txt                         # Top-level CMake (C++17, -Wall -Wextra -Werror, export compile_commands.json)
├── CMakePresets.json                      # Presets: debug, release (Valgrind), asan-ubsan, tsan, aarch64-cross
├── cmake/
│   └── toolchains/
│       └── aarch64-linux-gnu.cmake        # ARM64 cross-compilation toolchain file (Raspberry Pi 5 target)
├── configs/
│   └── skeleton_30fps.json                # Sample Contract D 0.1.0 config (synthetic 30fps + fake + stdout)
├── include/
│   └── edgealpr/
│       ├── core/
│       │   ├── bounded_spsc_queue.hpp     # BoundedSpscQueue<T> (drop-oldest, O(1) mutex+cv, QueueCounters, depths)
│       │   ├── frame_buffer_pool.hpp      # Fixed startup 64B-aligned FrameBufferPool + generation tracking
│       │   ├── result_pool.hpp            # Pre-reserved DetectionResult shell pool (0 hot-path allocs)
│       │   ├── metrics.hpp                # LatencyHistogram (steady_clock, p50/p95/p99) + PipelineMetrics report
│       │   ├── thread_pinning.hpp         # sched_getaffinity pre-validation + pthread_setaffinity_np pinning
│       │   └── pipeline.hpp               # Three-thread Pipeline orchestrator + deterministic shutdown
│       ├── backends/
│       │   └── fake_backend.hpp           # FakeBackend (IInferenceBackend 0.1.0, canned detections, fault/latency)
│       └── io/
│           ├── config.hpp                 # RuntimeConfig + strict Contract D 0.1.0 validator (nlohmann/json)
│           ├── synthetic_source.hpp       # SyntheticFrameSource (30fps steady_clock pacer, seq_no, pixel fill)
│           ├── jsonl_writer.hpp           # Zero-alloc fixed-buffer JSONL formatter (stdout or file, Contract D)
│           └── signal_handler.hpp         # RAII sigaction(SIGINT) + non-blocking self-pipe + poll waiter
├── src/
│   ├── main.cpp                           # CLI entry point (--config, --duration-sec, --fake-latency-ms)
│   ├── core/
│   │   ├── frame_buffer_pool.cpp
│   │   ├── result_pool.cpp
│   │   ├── metrics.cpp
│   │   ├── thread_pinning.cpp
│   │   └── pipeline.cpp
│   ├── backends/
│   │   └── fake_backend.cpp
│   └── io/
│       ├── config.cpp
│       ├── synthetic_source.cpp
│       ├── jsonl_writer.cpp
│       └── signal_handler.cpp
└── tests/
    ├── CMakeLists.txt                     # Registers unit, conformance, and integration GoogleTest targets
    ├── unit/
    │   ├── test_frame_buffer_pool.cpp     # Pool acquire/release, stale generation, double release, zero-copy address
    │   ├── test_bounded_spsc_queue.cpp    # Drop-oldest eviction, non-blocking push, counters, peak depth, close/drain
    │   ├── test_metrics.cpp               # LatencyHistogram p50/p95/p99 accuracy, count==0 safety, report formatting
    │   ├── test_config.cpp                # Valid Contract D config, malformed JSON, bad major version, undersized pool
    │   ├── test_thread_pinning.cpp        # Valid core affinity verification + invalid core fail-loud rejection
    │   └── test_jsonl_writer.cpp          # Compact JSONL schema validity, escaping, zero-alloc, write-error degradation
    ├── conformance/
    │   └── test_inference_backend_conformance.cpp  # Parameterized CONF-01, CONF-05..08, CONF-11..16 (w/ operator new trap)
    └── integration/
        ├── test_pipeline_e2e.cpp          # End-to-end 3-thread run, exact accounting, zero hot-path allocs, SIGINT
        └── test_pipeline_saturation.cpp   # 2x slowdown backpressure, non-blocking capture, sequence gap == drop count
```

**Structure Decision**: Single CMake project rooted at `engine/` following the exact requested layout (`engine/include/`, `engine/src/{core,backends,io}/`, `engine/tests/`) with clean target separation (`edgealpr_contracts` -> `edgealpr_core`, `edgealpr_backends`, `edgealpr_io` -> `edgealpr_engine`). Canonical contract headers remain in `../contracts/` and are consumed directly via include paths so zero header duplication occurs.

---

## CMake Presets Matrix

| Preset | Build Dir | Compiler Flags | Purpose |
| --- | --- | --- | --- |
| `debug` | `build/debug` | `-O0 -g -Wall -Wextra -Werror -Wpedantic` | Fast local dev & unit testing |
| `release` | `build/release` | `-O2 -g -DNDEBUG -Wall -Wextra -Werror` | **Valgrind `memcheck`**, `perf` profiling, and 60 s soak tests |
| `asan-ubsan` | `build/asan-ubsan` | `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror` | Memory safety, leak detection, and UB verification |
| `tsan` | `build/tsan` | `-O1 -g -fno-omit-frame-pointer -fsanitize=thread -Wall -Wextra -Werror` | Multi-threaded race detection on queues, pools, and shutdown |
| `aarch64-cross` | `build/aarch64-cross` | `aarch64-linux-gnu-g++`, `-O2 -Wall -Wextra -Werror` | ARM64 (Raspberry Pi 5) cross-compilation gate (Principle IX) |

---

## Complexity Tracking

> Scoped skeleton deferrals recorded per Constitution Governance (explicitly aligned with feature Non-Goals: no real models, camera, tracker, or RTSP).

| Constitution Item | Scoped Deferral | Justification & Target Milestone |
| --- | --- | --- |
| Principle VII (`model-package` `0.1.0`) | Manifest/SHA-256 package loader not implemented in skeleton | Feature explicitly excludes real ML models (`FakeBackend` uses synthetic `ModelSpec`). `model-package` `0.1.0` loader will be added in the next milestone with the ONNX Runtime backend. |
| Principle VII (Contract D §1 log file rotation) | Size-based file archive rotation (`plates.jsonl.1..N`) deferred | Skeleton writes compact JSONL to `stdout` or a single file path (schema fields still parsed/validated in `ConfigLoader`). Rotation will be added with NVMe production logging. |
| Principle VIII (`perf` final benchmark report) | `perf` CPU flamegraph/benchmark archive deferred | Skeleton delivers day-one latency histograms, queue depths, sanitizer runs, and Valgrind `memcheck` on 60 s 30 fps soak runs; `perf` hardware profiling applies to the final real-inference benchmark report. |

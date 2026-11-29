# Phase 0 Research: Engine Pipeline Skeleton

**Feature**: `001-engine-pipeline-skeleton`  
**Date**: 2026-11-29  
**Spec**: [spec.md](spec.md)

This document resolves all architectural and technical trade-offs for the three-thread C++17 engine skeleton, anchored to the `edgealpr-engine` constitution and the `0.1.0` monorepo contracts.

---

## R1. SPSC Queue: Lock-Free vs. Mutex-Based with Drop-Oldest (Hot-Path Trade-Off)

### Problem Statement

Each inter-stage boundary (`T1 -> T2` carrying `Frame`, and `T2 -> T3` carrying `DetectionResult`) is strictly single-producer, single-consumer (SPSC), bounded to a fixed startup capacity, and MUST implement **drop-oldest** eviction on overflow while guaranteeing:
1. Capture thread (`T1`) never blocks waiting for downstream capacity (Constitution Principle V).
2. Evicted items immediately return their `FrameBufferHandle` (and recycled `DetectionResult` storage) to the fixed pool with zero leaks and zero races (Contract C §3.2–3.3).
3. Hot-path execution performs zero heap allocations and zero unbounded lock waits (Constitution Principle I).
4. Zero data races under ThreadSanitizer (`TSan`) and zero busy-spin CPU waste on edge targets (Raspberry Pi 5).

### Evaluation of Alternatives

| Criterion | A. Classic Wait-Free SPSC Ring (Lamport) | B. Lock-Free CAS Drop-Oldest Ring (Atomic `head_` + Per-Slot State) | C. Short-Critical-Section `std::mutex` + `std::condition_variable` Bounded Ring |
| --- | --- | --- | --- |
| **Supports drop-oldest natively?** | **No.** Classic wait-free SPSC only allows producer to write `tail_` and consumer to write `head_`, which naturally supports *drop-newest* only. | **Partially / Complex.** Both producer and consumer must mutate `head_` via CAS. If consumer is mid-move of a non-trivial `T` (e.g., `DetectionResult` containing vectors), producer cannot overwrite `buf_[head_]` without either spinning on slot state, stealing `head_+1`, or adding an extra indirection layer. | **Yes, natively and atomically.** Inside the O(1) critical section, producer checks `size == capacity`, moves out `buf_[head_]`, advances `head_`, increments `dropped`, moves new item into `buf_[tail_]`, and releases lock before invoking eviction cleanup. |
| **Producer blocking risk** | Zero (wait-free). | Near-zero (bounded CAS retries), except when consumer is mid-read of the target slot. | Producer **never waits on `cv_`** (never waits for downstream capacity). Producer only acquires `mu_` for an O(1) critical section (~20–50 ns: index math + move + counter bump, zero I/O, zero heap allocations, zero nested locks). |
| **Idle consumer CPU usage** | 100% busy-spin unless paired with a futex/`cv_` sleep fallback. | 100% busy-spin unless paired with a futex/`cv_` sleep fallback (which reintroduces kernel synchronization on the wake path). | **0% idle CPU.** Consumer sleeps on `cv_.wait()` between 30 fps frames (33.3 ms period) and wakes instantaneously on `push` or `close()` during `SIGINT`. |
| **Evicted handle reclamation safety** | N/A (cannot drop-oldest). | High bug surface: stale-slot ABA, premature handle return while consumer is reading, subtle `memory_order` fences. | **Provably safe.** Ownership transfers strictly inside `mu_`; evicted `std::optional<T>` is returned to caller and released to `FrameBufferPool` *outside* `mu_` (eliminating lock ordering / deadlock risk). |
| **TSan verification** | Clean when properly fenced. | Prone to subtle fence bugs and TSan edge cases on custom atomic state machines. | **100% clean** under TSan out of the box with standard C++17 primitives. |
| **Latency overhead at 30 fps (33.3 ms budget)** | ~10–20 ns. | ~20–60 ns. | ~30–80 ns (6 orders of magnitude below 33.3 ms frame period). |

### Trade-Off Analysis for Principle I (Hot-Path Discipline)

Constitution Principle I prohibits *"unbounded lock waits"*, not bounded O(1) mutual exclusion:
- An **unbounded** lock wait occurs when a thread waits for another thread to finish inference, disk I/O, network I/O, or queue space (e.g., blocking push on a full queue).
- In **Option C**, neither producer nor consumer ever performs I/O, memory allocation, inference, or nested locking while holding `mu_`. The critical section is strictly O(1) (~30–50 ns), bounded by a fixed handful of machine instructions.
- On a multi-core host where T1, T2, and T3 are pinned to **distinct CPU cores** via `pthread_setaffinity_np`, OS preemption inside a 30 ns critical section is vanishingly rare; even worst-case kernel scheduling latency is orders of magnitude smaller than a 33.3 ms frame interval.
- Meanwhile, avoiding busy-spinning preserves thermal and power headroom on Raspberry Pi 5 (where spinning two cores wastes 50% of the 4-core CPU budget) and guarantees instant, deterministic wakeup on `SIGINT`.

### Decision

- **Decision**: Implement `BoundedSpscQueue<T>` using a **preallocated circular buffer (`std::vector<std::optional<T>>` allocated once at construction) guarded by a short-critical-section `std::mutex` and `std::condition_variable`**.
- **Key Contract**:
  - `push_drop_oldest(T&& item)` returns `std::optional<T>` (the evicted item, if the queue was full) and **never blocks** on downstream capacity. The caller releases any evicted `FrameBufferHandle` (and recycled `DetectionResult`) *outside* the queue lock.
  - `pop_wait()` blocks the consumer on `cv_` until an item arrives or `close()` is invoked, returning `std::nullopt` once closed and empty.
  - `drain_evict(Fn&& on_evict)` cleanly evicts any remaining items during shutdown, incrementing drop counters and returning handles to the pool.
  - Exposes `QueueCounters` (`enqueued`, `dequeued`, `dropped`) plus `current_depth` and `peak_depth`.
- **Reversibility**: Because the `BoundedSpscQueue<T>` API hides its internal synchronization, if future `perf` benchmarks at >1,000 fps ever demonstrate lock contention, internals can be swapped to an atomic slot-index ring without changing any pipeline stage.

---

## R2. Zero-Allocation Hot Path with Contract C `DetectionResult` & JSONL Output

### Problem Statement

Contract C (`../contracts/pipeline-messages/messages.hpp`) defines `DetectionResult` with three `std::vector` members (`boxes`, `track_ids`, `ocr_results`) and `OcrResult::text` as `std::string`. Constructing a fresh `DetectionResult` and calling `push_back()` per frame in Stage 2 would trigger dynamic heap allocations on every frame, violating Principle I. Similarly, constructing temporary `nlohmann::json` objects per frame in Stage 3 would allocate on the hot path.

### Decision

- **Pre-reserved `DetectionResult` Pool (`ResultPool`)**:
  - Allocate a fixed pool of `DetectionResult` instances at startup (capacity matching `FrameBufferPool`), pre-reserving `kMaxDetectionsPerFrame` (e.g., 32) on `boxes`, `track_ids`, and `ocr_results` once at startup.
  - Stage 2 acquires a pre-reserved `DetectionResult` from `ResultPool` (already `.clear()`ed with capacity intact), populates canned detections (plate strings <= 15 bytes fit inside `std::string` SSO with zero heap allocations), and moves it into `q2` (O(1) pointer move, zero allocations).
  - Stage 3 (or `q2` drop-oldest/shutdown eviction) clears the `DetectionResult` (preserving `.capacity()`) and returns it to `ResultPool` alongside returning `FrameBufferHandle` to `FrameBufferPool`.
- **Zero-Allocation Hot-Path JSONL Formatter**:
  - Use `nlohmann/json` strictly for **startup** configuration parsing and validation (where allocations are permitted).
  - In Stage 3 (`JsonlWriter`), format each `LogRecord` directly into a preallocated `std::string` / fixed `char` line buffer using bounded `std::snprintf` with JSON string escaping for `plate_text` / `model_package_version` / `backend_name`, and write directly via `::fwrite` / `::write`. This eliminates all per-frame heap allocations on Stage 3 while producing 100% valid compact JSONL conforming to `../contracts/external-outputs/log_record.schema.json`.
- **Zero-Allocation `FakeBackend`**:
  - `FakeBackend::load()` preallocates all canned output float/byte buffers and `TensorViewSet` descriptors once.
  - `FakeBackend::infer()` performs zero heap allocations, validates input shapes/dtypes/null pointers returning SSO-sized error messages (or pre-stored fault `Status` instances), and returns `Result<TensorViewSet>::Ok(...)` referencing backend-owned buffers valid until the next `infer()` call (`CONF-12`, `CONF-13`).

### Alternatives Considered

- *Using `nlohmann::json` serialization per frame in Stage 3*: Rejected because `nlohmann::json` allocates heap nodes for every JSON object/field on every frame, failing hot-path allocation traps.
- *Modifying Contract C `messages.hpp` to replace `std::vector` with `std::array`*: Rejected because Constitution Principle VII mandates exact fidelity to `pipeline-messages` `0.1.0` headers in `../contracts/`. Recycling pre-reserved `DetectionResult` instances achieves zero hot-path allocations while keeping the contract header untouched.

---

## R3. `sigaction`-Based Graceful Shutdown & Exact Frame Accounting

### Problem Statement

The engine must catch `SIGINT`, stop all three threads cleanly within 5 seconds with zero thread leaks, avoid async-signal-safety UB and TSan races, handle repeated `SIGINT` safely, and guarantee `frames_produced == frames_processed + frames_dropped` with 100% of frame buffers returned to the pool.

### Decision

- **Async-Signal-Safe Self-Pipe Pattern with `sigaction`**:
  - Create a non-blocking pipe (`pipe2(fds, O_NONBLOCK | O_CLOEXEC)`).
  - Install a `SIGINT` handler via `sigaction` (no `SA_RESTART`) that performs a single POSIX async-signal-safe `::write(g_signal_pipe_write_fd, &byte, 1)` (ignoring `EAGAIN` on repeated signals).
  - The main thread blocks in `::poll(&pfd, 1, timeout_ms)` (supporting both indefinite run until `SIGINT` and optional `--duration-sec` for automated tests).
- **Deterministic Ordered Shutdown Sequence (Executed on Main Thread)**:
  1. Signal Stage 1 to stop (`stop_capture_.store(true)` + notify Stage 1's pacing `condition_variable` so T1 wakes immediately from its inter-frame sleep).
  2. `t1.join()` — T1 has completely exited; `frames_produced` is now immutable.
  3. Request Stage 2 stop (`stop_infer_.store(true)`), call `q1.close()`, and wait for `t2.join()`. Before exiting, T2 finishes at most its currently executing frame (if any) and evicts any unstarted frames remaining in `q1` (returning handles to `FrameBufferPool` and incrementing `dropped_shutdown`).
  4. Call `q2.close()` and wait for `t3.join()`. Stage 3 drains remaining `DetectionResult` items in `q2` (writing JSONL in microseconds and returning all handles to `FrameBufferPool` and `ResultPool`), or if a sink error occurs counts them under `dropped_output_error` while still returning handles.
  5. Defensive post-join check: verify `q1` and `q2` are empty, `pool.in_use_count() == 0`, and `frames_produced == frames_processed + frames_dropped`.
  6. Emit shutdown metrics report to `stderr`.

### Alternatives Considered

- *Calling `cv.notify_all()` directly inside the signal handler*: Rejected — `std::condition_variable::notify_all()` is NOT async-signal-safe and causes undefined behavior / deadlocks.
- *Polling a `volatile sig_atomic_t` flag in a sleep loop on the main thread*: Rejected — adds unnecessary polling latency and TSan treats non-atomic signal writes carefully; self-pipe + `poll()` is both POSIX-standard, 0% CPU, instant-wakeup, and 100% TSan-clean.

---

## R4. CPU Core Pinning (`pthread_setaffinity_np`) & Fail-Loud Startup Validation

### Problem Statement

Threads T1, T2, and T3 must pin to the Linux CPU cores specified in the JSON runtime config, and invalid core IDs must fail loudly before pipeline execution begins.

### Decision

- **Pre-Launch Affinity Validation**:
  - At startup, query the process's permitted CPU set via `sched_getaffinity(0, sizeof(cpu_set_t), &allowed)`.
  - Require `thread_cpu_pinning` entries for Stage 1 (`"capture"`), Stage 2 (`"detector"`, accepting `"inference"` as fallback alias if `"detector"` is absent), and Stage 3 (`"logger"`).
  - Reject any core ID `< 0`, `>= CPU_SETSIZE`, or where `!CPU_ISSET(core_id, &allowed)` with a clear diagnostic and non-zero exit code before spawning threads.
- **In-Thread Pinning with Startup Handshake**:
  - Each thread invokes `pthread_setaffinity_np(pthread_self(), sizeof(cpu_set_t), &set)` at the very start of its entry function before entering the hot loop and reports success/failure back to main via a startup barrier/promise. If pinning fails at runtime (e.g., `EINVAL`/`EPERM`), startup aborts cleanly, joins already-started threads, and exits non-zero.
  - Helper `get_thread_affinity_cores()` allows unit tests to assert that each thread's active affinity mask matches its configured core exactly.

### Alternatives Considered

- *Checking only `std::thread::hardware_concurrency()`*: Rejected — fails to detect cgroup/container `taskset` restrictions where a core exists on silicon but is disallowed for the process.

---

## R5. Zero-Allocation Latency Histograms (`std::chrono::steady_clock`)

### Problem Statement

Shutdown metrics must report per-stage latency percentiles (`p50`, `p95`, `p99`), queue depths, and frame counts using a single monotonic clock (`steady_clock`), with zero hot-path heap allocations and zero lock contention.

### Decision

- **Single-Writer Fixed-Bucket Log-Linear Histogram (`LatencyHistogram`)**:
  - Uses `std::array<std::uint64_t, 640>` (~5 KB per histogram, inline fixed storage, zero heap allocations).
  - Bucket mapping covers `0 ns` to `~10 seconds` using 20 power-of-2 coarse ranges with 32 linear sub-buckets per range (exact 1 ns resolution below 32 ns, <= 3.125% relative bucket width across microseconds, milliseconds, and seconds, plus an overflow bucket and exact `min_ns`, `max_ns`, `count`, `sum_ns`).
  - **Single-owner isolation (Principle IV)**:
    - T1 exclusively records into `stage1_latency` (synthetic frame generation time).
    - T2 exclusively records into `stage2_latency` (`FakeBackend::infer` + result assembly time).
    - T3 exclusively records into `stage3_latency` (JSONL formatting + write + handle release time) and `e2e_latency` (`now_monotonic_ns - capture_ts_monotonic_ns`).
  - Zero locks and zero atomics during `record_ns()` (~3 ns overhead per sample).
  - After all threads are `join()`ed at shutdown, main thread computes `p50`, `p95`, `p99` directly from bucket cumulative frequencies (returning `0.0` cleanly when `count == 0`).

### Alternatives Considered

- *Storing all raw latency samples in a `std::vector<int64_t>` and sorting at shutdown*: Rejected — violates Principle I (unbounded memory growth and heap reallocations during long runs).
- *External HDRHistogram library*: Rejected — adds an unnecessary dependency when a 70-line, header-only, zero-allocation C++17 `LatencyHistogram` is trivial to unit-test and verify under ASan/UBSan/TSan.

---

## R6. Build System, Dependencies & Sanitizer/Valgrind Matrix

### Problem Statement

Must build with CMake, C++17, GoogleTest, `nlohmann/json`, `-Wall -Wextra -Werror`, CMake presets for `ASan/UBSan` and `TSan`, plus a non-sanitizer build for Valgrind, and remain cross-compile clean for `aarch64` with optional backends disabled by default.

### Decision

- **CMake 3.20+ & `CMakePresets.json` (version 3)**:
  - `debug`: Debug (`-O0 -g`), `-Wall -Wextra -Werror -Wpedantic`, tests ON.
  - `release`: RelWithDebInfo (`-O2 -g`), `-Wall -Wextra -Werror`, tests ON — **designated target for Valgrind (`memcheck`) and `perf`** (Valgrind is incompatible with ASan/TSan instrumentation).
  - `asan-ubsan`: `-O1 -g -fno-omit-frame-pointer -fsanitize=address,undefined -fno-sanitize-recover=all -Wall -Wextra -Werror`.
  - `tsan`: `-O1 -g -fno-omit-frame-pointer -fsanitize=thread -Wall -Wextra -Werror`.
- **Dependency Resolution (`nlohmann/json` & GoogleTest)**:
  - Prefer `find_package(nlohmann_json QUIET)` and `find_package(GTest QUIET)` so offline/system-packaged builds work instantly; fall back cleanly to `FetchContent` when not preinstalled on the host (configurable via `EDGEALPR_ALLOW_FETCHCONTENT`, default `ON`).
- **Contract Header Consumption**:
  - Expose `../contracts/pipeline-messages` and `../contracts/inference-backend` through an `INTERFACE` target `edgealpr_contracts` so source files include canonical `0.1.0` contract headers directly with zero duplication.
- **Optional Backends (Principle IX & X)**:
  - Define CMake options `EDGEALPR_ENABLE_ONNXRUNTIME=OFF`, `EDGEALPR_ENABLE_TENSORRT=OFF`, `EDGEALPR_ENABLE_RTSP=OFF` from day one so the skeleton builds cleanly without CUDA, TensorRT, ONNX Runtime, or GStreamer.

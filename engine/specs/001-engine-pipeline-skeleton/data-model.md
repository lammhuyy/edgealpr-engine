# Phase 1 Data Model: Engine Pipeline Skeleton

**Feature**: `001-engine-pipeline-skeleton`  
**Date**: 2026-11-29  
**Spec**: [spec.md](spec.md) | **Research**: [research.md](research.md)

All wire/inter-stage message types directly use the canonical `0.1.0` headers in `../contracts/pipeline-messages/messages.hpp` and `../contracts/inference-backend/inference_backend.hpp` without modification. Engine-internal structs extend them for pool management, configuration, fake backend configuration, and metrics.

---

## 1. Contract Entities (Canonical `0.1.0` Headers)

### 1.1 Pipeline Messages (`../contracts/pipeline-messages/messages.hpp`)

| Entity | Namespace | Key Fields | Ownership & Rules |
| --- | --- | --- | --- |
| `FrameBufferHandle` | `edgealpr::pipeline` | `pool_slot` (`uint32_t`, sentinel `kInvalidPoolSlot`), `generation` (`uint32_t`), `data` (`uint8_t*`), `capacity_bytes` (`uint32_t`), `stride_bytes` (`uint32_t`) | Non-owning view into a single `FrameBufferPool` slot. Moves exclusively between owners; stale `generation` or double-release is detected and rejected. |
| `Frame` | `edgealpr::pipeline` | `buffer` (`FrameBufferHandle`), `seq_no` (`uint64_t`), `capture_ts_monotonic_ns` (`int64_t`), `width` (`uint32_t`), `height` (`uint32_t`), `pixel_format` (`PixelFormat`) | Produced by T1; `seq_no` starts at `0` and increments by `1` per produced frame; `capture_ts_monotonic_ns` comes strictly from `std::chrono::steady_clock`. |
| `BoundingBox` / `DetectionBox` | `edgealpr::pipeline` | `bbox {x1, y1, x2, y2}` (`float`), `confidence` (`float` in `[0.0, 1.0]`) | Source-frame pixel coordinates (`xyxy`). |
| `OcrResult` | `edgealpr::pipeline` | `text` (`std::string`), `confidence` (`float`) | In skeleton, populated from `FakeBackend` canned detections (plate string <= 15 bytes uses SSO -> 0 heap allocs). |
| `DetectionResult` | `edgealpr::pipeline` | `frame` (`FrameBufferHandle`), `seq_no`, `capture_ts_monotonic_ns`, `boxes[]`, `track_ids[]`, `ocr_results[]` | Parallel arrays of identical length `N`. Acquired from `ResultPool` (pre-reserved at startup) so moving into `q2` performs 0 heap allocations. |
| `LogRecord` | `edgealpr::pipeline` | `wall_ts_utc`, `track_id`, `plate_text`, `confidence`, `bbox`, `model_package_version`, `backend_name` | Matches `../contracts/external-outputs/log_record.schema.json`. `wall_ts_utc` sampled only at Stage 3 emission time (RFC 3339 UTC). |
| `QueueCounters` | `edgealpr::pipeline` | `enqueued`, `dequeued`, `dropped` (`uint64_t`) | Monotonic per-queue observability counters. |

### 1.2 Inference Backend (`../contracts/inference-backend/inference_backend.hpp`)

| Entity | Namespace | Key Fields | Rules |
| --- | --- | --- | --- |
| `Status` / `StatusCode` | `edgealpr::inference` | `code` (`kOk`, `kInvalidArgument`, `kNotLoaded`, `kFileNotFound`, `kChecksumMismatch`, `kShapeMismatch`, `kDTypeMismatch`, `kUnsupported`, `kBackendError`), `message` | Returned instead of throwing exceptions on hot path. |
| `Result<T>` | `edgealpr::inference` | `status`, `std::optional<T> value` | `ok()` iff `status.ok() && value.has_value()`. |
| `Shape` | `edgealpr::inference` | `dims` (`std::array<int64_t, 8>`), `rank` (`size_t`) | Fixed-capacity tensor shape (`-1` denotes dynamic dim). |
| `TensorSpec` | `edgealpr::inference` | `name` (`std::string`), `shape` (`Shape`), `dtype` (`DataType`) | Expected input/output tensor metadata validated in `load()`. |
| `ModelSpec` | `edgealpr::inference` | `model_path` (`std::string`), `expected_sha256` (`std::string`), `precision` (`Precision`), `input` (`TensorSpec`), `outputs` (`std::vector<TensorSpec>`), `cache_dir` (`std::string`) | Validated in `load()`; `FakeBackend` accepts synthetic `ModelSpec` without requiring an on-disk ONNX file or SHA-256 verification. |
| `TensorView` / `TensorViewSet` | `edgealpr::inference` | Non-owning `data`, `byte_size`, `shape`, `dtype`, `name`; fixed `std::array<TensorView, 8>` + `count` | Returned by `infer()`; memory owned by backend and valid until next `infer()` or destruction. |
| `BackendInfo` | `edgealpr::inference` | `backend_name` (`"fake"`), `precision`, `device` (`"cpu"`) | Reported via `info()` and copied to `LogRecord::backend_name`. |

---

## 2. Engine Skeleton Entities (`edgealpr::core`, `edgealpr::backends`, `edgealpr::io`)

### 2.1 `RuntimeConfig` (`engine/include/edgealpr/io/config.hpp`)

Parsed once at startup via `nlohmann/json` and strictly validated against `../contracts/external-outputs/runtime_config.schema.json` (`0.1.0`):

- `contract_version` (`std::string`): SemVer string; startup rejects any `MAJOR != 0`.
- `camera`:
  - `source` (`std::string`): Must be `"synthetic"` in skeleton mode (non-synthetic sources rejected loudly as unsupported in skeleton).
  - `width`, `height` (`uint32_t >= 1`)
  - `fps` (`double > 0.0`)
  - `pixel_format` (`PixelFormat`: `RGB8`, `BGR8`, `NV12`, `YUV420`, `Gray8`)
  - `buffer_pool_size` (`uint32_t`, `[2, 256]`)
- `backend`:
  - `type` (`std::string`): Must be `"fake"` in skeleton mode.
  - `precision` (`Precision`: `fp32` | `int8`)
  - Optional `device_id`, `tensorrt_cache_dir` (validated if present).
- `thread_cpu_pinning`:
  - `capture_core` (`int >= 0`, from `"capture"`)
  - `inference_core` (`int >= 0`, from `"detector"`, falling back to `"inference"` if `"detector"` absent)
  - `output_core` (`int >= 0`, from `"logger"`)
  - All three cores validated against `sched_getaffinity(0, ...)`.
- `thresholds`:
  - `detector_conf`, `detector_nms_iou`, `ocr_conf` (`double` in `[0.0, 1.0]`), optional `min_confirm_frames` (`>= 1`).
- `model_package_path` (`std::string`, non-empty; used for metadata/version placeholder in skeleton, no file loading required for `fake`).
- `logging`:
  - `path` (`std::string`, non-empty; `"stdout"` or `"-"` routes to `stdout`, otherwise filesystem path)
  - `max_file_size_mb` (`uint32_t >= 1`)
  - `max_rotated_files` (`uint32_t >= 1`)
  - `queue_capacity` (`uint32_t >= 1`) — used for Stage 2 -> Stage 3 bounded queue (`q2`).
- `rtsp`:
  - `enabled` (`bool`): Must be `false` in skeleton (fails loudly if `true`, since RTSP is a non-goal).
- **Derived Queue & Pool Invariant**:
  - `q1_capacity` (Stage 1 -> Stage 2): fixed skeleton default `4` (or configurable override for tests, minimum `1`).
  - `q2_capacity` (Stage 2 -> Stage 3): `logging.queue_capacity`.
  - Startup MUST verify `camera.buffer_pool_size >= q1_capacity + q2_capacity + 3` (covering `q1` + `q2` + 1 active slot per thread across T1/T2/T3). Fails loudly with descriptive error if undersized.

### 2.2 `FrameBufferPool` (`engine/include/edgealpr/core/frame_buffer_pool.hpp`)

- **Startup Allocation**:
  - Computes `frame_bytes` from `(width, height, pixel_format)` and aligns each slot stride/size up to 64-byte cache-line boundary (`slot_bytes_aligned`).
  - Allocates one contiguous `std::vector<std::uint8_t>` of size `pool_size * slot_bytes_aligned` (zero naked `new`/`delete`).
  - Allocates `slots_` metadata (`generation`, `in_use`) and `free_slots_` index stack once at startup.
- **Operations**:
  - `std::optional<FrameBufferHandle> acquire() noexcept`: Non-blocking O(1); pops a free slot, increments `generation`, marks `in_use = true`, returns handle (or `std::nullopt` if empty).
  - `bool release(FrameBufferHandle& handle) noexcept`: Validates `pool_slot < pool_size`, `in_use == true`, and `handle.generation == slots_[slot].generation`; resets `handle.pool_slot = kInvalidPoolSlot` and `handle.data = nullptr`, marks `in_use = false`, pushes slot back to `free_slots_`. Returns `false` (and triggers debug assertion) on invalid/double/stale return.
  - `std::size_t in_use_count() const noexcept`, `std::size_t capacity() const noexcept`.

#### State Transitions: Frame Buffer Slot Lifecycle

```text
  [FREE (in_use=false, gen=G)]
         │
         │ T1: pool.acquire() -> gen = G+1, in_use = true
         ▼
  [OWNED BY T1 (filling synthetic pixels)]
         │
         │ T1: q1.push_drop_oldest(Frame)
         ▼
  [QUEUED IN Q1] ────(Q1 full: evicted OR shutdown drain)────┐
         │                                                  │
         │ T2: q1.pop_wait()                                │
         ▼                                                  │
  [OWNED BY T2 (FakeBackend::infer)] ──(infer error)────────┤
         │                                                  │
         │ T2: q2.push_drop_oldest(DetectionResult)         │
         ▼                                                  │
  [QUEUED IN Q2] ────(Q2 full: evicted OR shutdown drain)───┤
         │                                                  │
         │ T3: q2.pop_wait()                                │
         ▼                                                  │
  [OWNED BY T3 (JSONL format & write)]                      │
         │                                                  │
         │ T3: pool.release(handle)                         │
         └──────────────────────┬───────────────────────────┘
                                ▼
  [FREE (in_use=false, gen=G+1)]   <-- handle invalidated (kInvalidPoolSlot)
```

### 2.3 `ResultPool` (`engine/include/edgealpr/core/result_pool.hpp`)

- Companion fixed pool of `DetectionResult` shells allocated once at startup (`size = buffer_pool_size`, each `boxes`/`track_ids`/`ocr_results` pre-reserved to `kMaxDetectionsPerFrame = 32`).
- `acquire()` pops a pre-reserved empty `DetectionResult`; `release(DetectionResult&&)` calls `.clear()` on all three vectors (preserving capacity), resets `frame = {}`, and pushes it back onto the free stack. Guarantees 0 heap allocations on Stage 2/3 hot paths.

### 2.4 `BoundedSpscQueue<T>` (`engine/include/edgealpr/core/bounded_spsc_queue.hpp`)

- **Fields**:
  - `std::vector<std::optional<T>> ring_` (fixed capacity, allocated once at construction)
  - `std::size_t head_`, `tail_`, `size_`, `capacity_`
  - `QueueCounters counters_` (`enqueued`, `dequeued`, `dropped`)
  - `std::size_t peak_depth_`
  - `bool closed_`
  - `mutable std::mutex mu_` + `std::condition_variable cv_`
- **Operations**:
  - `std::optional<T> push_drop_oldest(T&& item)`: Non-blocking O(1); if `closed_` returns `item` unchanged; if `size_ == capacity_` moves out `ring_[head_]`, advances `head_`, increments `counters_.dropped`; inserts `item` at `tail_`, increments `counters_.enqueued`, updates `peak_depth_`, unlocks, notifies `cv_`, and returns any evicted item to caller for outside-lock pool release.
  - `std::optional<T> pop_wait()`: Waits on `cv_` until `size_ > 0 || closed_`; pops oldest item, increments `counters_.dequeued`, or returns `std::nullopt` when closed and empty.
  - `void close()`: Sets `closed_ = true`, notifies `cv_.notify_all()`.
  - `std::size_t drain_evict(Fn&& on_evict)`: Pops all remaining items, invokes `on_evict(std::move(item))` outside the lock, returns evicted count.
  - `QueueSnapshot snapshot() const`: Returns `{counters, current_depth, peak_depth, capacity}`.

### 2.5 `FakeBackend` & `FakeBackendConfig` (`engine/include/edgealpr/backends/fake_backend.hpp`)

- Implements `edgealpr::inference::IInferenceBackend` (`backend_name = "fake"`, `device = "cpu"`).
- **Canned Detection Configuration** (strictly through `IInferenceBackend::infer()` `TensorViewSet` so `edgealpr_core` NEVER includes `fake_backend.hpp`):
  - Supports either raw output tensor sequences matching `ModelSpec` (for conformance tests `CONF-11`–`CONF-16`) OR high-level canned detection frames (`CannedDetection` with `bbox`, `confidence`, `track_id`, `plate_text` <= 15 ASCII bytes) packed at `load()` into two preallocated standard output tensors in `TensorViewSet`:
    - Output 0 (`"boxes"`): `kFloat32`, shape `[1, N, 6]` (`x1, y1, x2, y2, confidence, track_id_as_float`).
    - Output 1 (`"plate_texts"`): `kUInt8`, shape `[1, N, 16]` (null-padded 16-byte ASCII slots per detection; decoded directly into `OcrResult::text` within SSO with 0 heap allocations).
  - Supports repeating call-indexed sequences (wraps via `call_index % sequence.size()`).
  - Supports fault injection (`std::vector<FaultRule>` where each `FaultRule` has `call_index` and `Status`) and configurable artificial latency (`FakeBackendConfig.simulated_latency`, `std::chrono::microseconds`) for saturation/backpressure tests.

### 2.6 `LatencyHistogram` & `PipelineMetrics` (`engine/include/edgealpr/core/metrics.hpp`)

- `LatencyHistogram`:
  - Fixed `std::array<std::uint64_t, 640> buckets_{}` (20 coarse log2 bands × 32 linear sub-buckets, covering 0 ns to ~10 s) + `overflow_count`, `count`, `min_ns`, `max_ns`, `sum_ns`.
  - `void record_ns(std::int64_t ns) noexcept` (O(1), 0 allocations).
  - `PercentileSummary summarize() const noexcept` -> `{count, min_us, p50_us, p95_us, p99_us, max_us}`.
- `PipelineMetrics`:
  - Single-writer histograms: `stage1_capture`, `stage2_inference`, `stage3_output`, `end_to_end`.
  - Atomic/stage-owned monotonic frame counters:
    - `frames_produced` (written only by T1)
    - `frames_processed` (written only by T3)
    - `dropped_pool_exhausted` (T1)
    - `dropped_q1_overflow` (from `q1.snapshot().counters.dropped`)
    - `dropped_infer_error` (T2)
    - `dropped_q2_overflow` (from `q2.snapshot().counters.dropped`)
    - `dropped_output_error` (T3)
    - `dropped_shutdown` (main/stage drain on `SIGINT`)
  - **Accounting Invariant**:
    - `total_dropped = dropped_pool_exhausted + dropped_q1_overflow + dropped_infer_error + dropped_q2_overflow + dropped_output_error + dropped_shutdown`
    - `frames_produced == frames_processed + total_dropped` (verified by unit tests, integration tests, and shutdown report).

### 2.7 `PipelineOptions` (`engine/include/edgealpr/core/pipeline.hpp`)

- Lightweight core-only configuration struct (zero `nlohmann/json` dependency) passed to `Pipeline` so US1 tests instantiate the pipeline programmatically before `ConfigLoader` is wired in US3:
  - `width`, `height` (`uint32_t >= 1`), `fps` (`double > 0.0`), `pixel_format` (`PixelFormat`)
  - `buffer_pool_size` (`uint32_t >= q1_capacity + q2_capacity + 3`), `q1_capacity` (`uint32_t >= 1`), `q2_capacity` (`uint32_t >= 1`)
  - `pin_threads` (`bool`, default `false` for standalone unit/US1 tests, `true` when constructed from `RuntimeConfig`), `capture_core`, `inference_core`, `output_core` (`int >= 0`)
  - `model_package_version` (`std::string`, default `"0.1.0"`), `backend_name` (`std::string`, default `"fake"`)

---

## 3. Pipeline Lifecycle State Machine

```text
  [STARTUP]
     │  1. Parse CLI args & load/validate JSON RuntimeConfig (fail loud on error)
     │  2. Validate CPU core pinning against sched_getaffinity (fail loud on error)
     │  3. Allocate FrameBufferPool, ResultPool, BoundedSpscQueues, FakeBackend::load()
     │  4. Install sigaction(SIGINT) self-pipe
     │  5. Spawn T3 -> T2 -> T1; wait for all 3 threads to confirm pthread_setaffinity_np
     ▼
  [RUNNING]  <-- Main thread sleeps in poll(signal_pipe_read_fd, duration_timeout)
     │
     │  SIGINT received (or optional --duration-sec elapsed)
     ▼
  [SHUTTING_DOWN]
     │  1. Stop T1 capture loop & wake pacing cv -> t1.join()
     │  2. Stop T2 inference loop, close q1 -> t2.join() (evict unstarted q1 frames -> dropped_shutdown)
     │  3. Close q2 -> t3.join() (drain remaining q2 frames -> processed or dropped_output_error)
     │  4. Defensive empty-queue & pool.in_use_count() == 0 verification
     │  5. Verify frames_produced == frames_processed + total_dropped
     ▼
  [REPORTED & EXITED (code 0)]  <-- Shutdown metrics printed to stderr; stdout has pure JSONL
```

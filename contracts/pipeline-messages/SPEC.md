# Contract C: Pipeline Messages (`pipeline-messages`)

- **Version**: `0.1.0` (semver)
- **Owner**: `engine/`
- **Artifacts**: [messages.hpp](messages.hpp)

## 1. Purpose

Defines the plain data structures passed between stages of the EdgeALPR C++17 real-time pipeline (`capture -> detector -> tracker/OCR -> logger & optional RTSP`). All types in [messages.hpp](messages.hpp) are plain structs with **no behavior**.

## 2. Message Types

| Struct | Key Fields | Notes |
| --- | --- | --- |
| `Frame` | `buffer` (`FrameBufferHandle`), `seq_no` (`uint64_t`), `capture_ts_monotonic_ns` (`int64_t`), `width`, `height`, `pixel_format` | Produced by capture stage; owns one slot in the fixed frame pool. |
| `DetectionResult` | `frame` (`FrameBufferHandle`), `seq_no`, `capture_ts_monotonic_ns`, `boxes[]`, `track_ids[]`, `ocr_results[]` | Parallel arrays of equal length `N` (one entry per detected/tracked plate); `ocr_results[i]` is `std::optional<OcrResult>` and is populated **only when OCR ran** on track `i` in this frame. |
| `LogRecord` | `wall_ts_utc`, `track_id`, `plate_text`, `confidence`, `bbox`, `model_package_version`, `backend_name` | Emitted once per confirmed plate per track; matches Contract D `log_record.schema.json`. |

## 3. Core Rules

### 3.1 Single Monotonic Clock
- Exactly **one clock** (`CLOCK_MONOTONIC` / `std::chrono::steady_clock`, expressed in nanoseconds) is stamped once at frame capture into `Frame::capture_ts_monotonic_ns` and carried forward into `DetectionResult::capture_ts_monotonic_ns`.
- All per-stage and end-to-end latency measurements derive exclusively from `now_monotonic_ns - capture_ts_monotonic_ns`.
- Wall-clock UTC (`LogRecord::wall_ts_utc`, RFC 3339) is sampled only when formatting an external `LogRecord` and is never used for latency calculations.

### 3.2 Fixed Buffer Pool & Zero-Copy Ownership
- The frame buffer pool is **allocated once at startup** with a fixed slot count and fixed byte capacity per slot.
- `Frame` pixel payloads are **never deep-copied** between pipeline stages. Stages transfer ownership exclusively by move (`FrameBufferHandle` carries `pool_slot`, `generation`, and non-owning pixel pointer/stride).
- Exactly one owner holds a valid `FrameBufferHandle` at any instant. The **final consumer** (or a bounded queue evicting a frame) **must** return the slot to the pool. Returning an invalid or stale-generation handle is a bug and must be detected in debug builds.

### 3.3 Bounded Queue Contract
- Every inter-stage queue has a **fixed capacity** configured at startup (no unbounded growth).
- **Live Video Path Policy**: Queues carrying `Frame` or `DetectionResult` use **drop-oldest** semantics when full and **never block the capture thread**. Evicted items must immediately release their `FrameBufferHandle` back to the pool.
- **Observable Drop Counters**: Every queue exposes monotonic counters (`QueueCounters`: `enqueued`, `dequeued`, `dropped`) for metrics and diagnostics.
- **Gap Detection**: `Frame::seq_no` starts at `0` and increments by `1` per captured frame. Downstream stages detect dropped frames whenever `current.seq_no != previous.seq_no + 1` (gap size = `current.seq_no - previous.seq_no - 1`).

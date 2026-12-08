# Data Model: ALPR Plate Tracking, OCR Gating & JSONL Persistence

**Feature**: `004-alpr-tracking-ocr-logging` | **Date**: 2026-12-08

## 1. Tracker Entities (`edgealpr::tracker`)

### 1.1 `TrackerConfig`

Startup configuration for fixed-capacity multi-frame plate tracking.

| Field | Type | Default | Constraints |
| --- | --- | --- | --- |
| `max_tracks` | `std::size_t` | `64` | `>= 1` and `<= 1024` |
| `min_confirm_frames` | `std::uint32_t` | `3` | `>= 1` |
| `max_missed_frames` | `std::uint32_t` | `15` | `>= 1` |
| `iou_threshold` | `float` | `0.3f` | Finite, `0.0f <= iou_threshold <= 1.0f` |

### 1.2 `Track` (Fixed-Size Value Entry)

Preallocated in a fixed-capacity array (`std::vector<Track>` sized once in `Tracker::configure()`). Contains zero heap-allocated members so steady-state updates perform zero allocations.

| Field | Type | Description |
| --- | --- | --- |
| `active` | `bool` | Slot occupancy flag (`false` when free) |
| `track_id` | `std::uint64_t` | Monotonically increasing unique ID (`>= 1`) assigned at birth |
| `bbox` | `pipeline::BoundingBox` | Most recently matched detection bounding box (`xyxy`) |
| `detector_confidence` | `float` | Detector confidence from the most recent matched frame |
| `confirmed` | `bool` | `true` once `consecutive_hits >= min_confirm_frames` |
| `consecutive_hits` | `std::uint32_t` | Consecutive matched frames (resets to `0` on miss while tentative) |
| `missed_frames` | `std::uint32_t` | Consecutive unmatched frames (resets to `0` on match; expires at `M`) |
| `ocr_attempts` | `std::uint32_t` | Total OCR invocations executed for this track (`0..1 + max_retries`) |
| `ocr_finalized` | `bool` | `true` once threshold met, retries exhausted, or track finalized |
| `emitted` | `bool` | `true` once a `FinalizedTrackRecord` has been emitted for this track |
| `has_best_ocr` | `bool` | `true` if at least one non-empty OCR decode succeeded |
| `best_ocr_text` | `std::array<char, 64>` | Best decoded UTF-8 plate text buffer (fixed capacity) |
| `best_ocr_text_len` | `std::uint8_t` | Byte length of `best_ocr_text` (`0..64`) |
| `best_ocr_conf` | `float` | Highest OCR confidence observed across attempts (`[0.0, 1.0]`) |
| `best_bbox` | `pipeline::BoundingBox` | Bounding box from the frame producing `best_ocr_text` |

### 1.3 Track Lifecycle State Machine

```text
  [Free Slot (active=false)]
          |
          |  Unmatched detection & free slot available
          v
  [Tentative (confirmed=false, hits=1, missed=0)] <----+
          |                                            |
          |--- Matched: hits += 1, missed = 0          |
          |      if hits >= N --> confirmed = true     |
          |                                            |
          |--- Unmatched: hits = 0, missed += 1 -------+ (missed < M)
          |      if missed >= M --> [Expired -> Free Slot]
          v
  [Confirmed (confirmed=true, missed=0)]
          |
          |--- Matched: missed = 0, update bbox
          |--- Unmatched: missed += 1
                 if missed < M  --> remain Confirmed (occluded)
                 if missed >= M --> finalize pending OCR -> emit once -> [Expired -> Free Slot]
```

### 1.4 `TrackerStats` & `TrackerUpdateResult`

- **`TrackerStats`**:
  - `tracks_created` (`std::uint64_t`)
  - `tracks_confirmed` (`std::uint64_t`)
  - `tracks_expired` (`std::uint64_t`)
  - `tracks_dropped_capacity` (`std::uint64_t`) — incremented for each unmatched detection ignored while all `max_tracks` slots are active.
- **`TrackerUpdateResult`** (preallocated views sized to `max_detections_per_frame` and `max_tracks`):
  - `det_to_track_slot`: maps detection index `i` to active slot index (`kNoTrackSlot` if table was full and detection was ignored).
  - `expired_tracks`: snapshots of tracks that reached `missed_frames >= M` on this frame before their slots are cleared for reuse.

---

## 2. OCR Gating Entities (`edgealpr::vision`)

### 2.1 `OcrGateConfig` & `OcrGateStats`

| Field | Type | Default | Constraints |
| --- | --- | --- | --- |
| `gating_enabled` | `bool` | `true` (in runtime config; `false` in legacy 3-arg C++ aggregate) | `"on"` or `"off"` in config |
| `conf_threshold` | `float` | `0.6f` | `0.0f <= conf_threshold <= 1.0f` |
| `max_retries` | `std::uint32_t` | `3` | `>= 0` (upper bound `32`) |

**`OcrGateStats`**:
- `ocr_calls` (`std::uint64_t`): total OCR backend invocations (counted in both `"on"` and `"off"` modes).
- `ocr_skipped_tentative` (`std::uint64_t`): detections skipped because track is unconfirmed.
- `ocr_skipped_finalized` (`std::uint64_t`): detections skipped because track OCR is already finalized.
- `ocr_retries` (`std::uint64_t`): OCR calls after a track's initial confirmation read (`attempts >= 2`).
- `tracks_finalized_threshold` (`std::uint64_t`): tracks finalized upon reaching `conf >= conf_threshold`.
- `tracks_finalized_retries_exhausted` (`std::uint64_t`): tracks finalized when `ocr_attempts == 1 + max_retries`.
- `tracks_finalized_expired` (`std::uint64_t`): retrying tracks finalized on expiry (`missed_frames == M`).
- `tracks_finalized_shutdown` (`std::uint64_t`): active retrying tracks finalized during EOS/stop drain.

### 2.2 Per-Track OCR Gating State Machine

```text
  [Tentative Track] --(confirmed == false)--> should_run = false (skip OCR)
          |
          | (confirmed == true on frame K)
          v
  [Needs Initial Read (ocr_attempts == 0)] --> should_run = true
          |
          +--> decoded non-empty && conf >= conf_threshold
          |      --> update best, ocr_finalized = true, emitted = true, emit FinalizedTrackRecord
          |
          +--> empty decode OR conf < conf_threshold
                 --> if non-empty && (!has_best_ocr || conf > best_ocr_conf): update best
                 --> if max_retries == 0:
                       ocr_finalized = true; if has_best_ocr: emitted = true, emit FinalizedTrackRecord
                     else:
                       enter [Retrying]
                       |
                       +--> later matched frame (ocr_attempts < 1 + max_retries): should_run = true
                       |      repeat threshold / best-update / attempts == 1 + max_retries check
                       |
                       +--> Track Expired (missed == M) or Pipeline Flush/Stop:
                              ocr_finalized = true
                              if has_best_ocr && !emitted: emitted = true, emit FinalizedTrackRecord
```

---

## 3. Pipeline Internal Handoff & Metrics (`edgealpr::core`)

### 3.1 `FinalizedTrackRecord` & `Stage2Packet`

Keep Contract C `../contracts/pipeline-messages/messages.hpp` (`0.1.0`) unmodified. Pool `Stage2Packet` inside `ResultPool`:

- **`FinalizedTrackRecord`** (POD, zero allocations):
  - `track_id` (`std::uint64_t`)
  - `plate_text` (`std::array<char, 64>`)
  - `plate_text_len` (`std::uint8_t`)
  - `confidence` (`float`)
  - `bbox` (`pipeline::BoundingBox`)
- **`Stage2Packet`**:
  - `detection` (`pipeline::DetectionResult`, pre-reserved up to `64` detections per frame)
  - `finalized_tracks` (`std::vector<FinalizedTrackRecord>`, pre-reserved to `64` entries per packet)
  - `is_flush_only` (`bool`, `false` for normal frames; `true` for end-of-run track flush packet)

### 3.2 `PipelineMetrics` Additions

- `ocr_calls` (`std::uint64_t`)
- `tracks_created` (`std::uint64_t`)
- `tracks_confirmed` (`std::uint64_t`)
- `tracks_expired` (`std::uint64_t`)
- `tracks_dropped_capacity` (`std::uint64_t`)
- `log_queue` (`QueueSnapshot` from `LogRecordQueue`: `enqueued`, `dequeued`, `dropped`, `current_depth`, `peak_depth`, `capacity`)
- `log_records_written` (`std::uint64_t`)
- `log_write_errors` (`std::uint64_t`)
- `cpu_time_sec` (`double`)
- `wall_time_sec` (`double`)

---

## 4. Async Log Writer Entities (`edgealpr::io::log_writer`)

### 4.1 `FixedLogRecord`

Zero-allocation POD entry transferred across `LogRecordQueue` from `T3` to `T3_helper`:

| Field | Type | Description |
| --- | --- | --- |
| `wall_ts_epoch_us` | `std::int64_t` | UTC wall-clock timestamp in microseconds since Unix epoch |
| `track_id` | `std::uint64_t` | Track identifier (`>= 0`) |
| `plate_text` | `std::array<char, 64>` | Decoded UTF-8 plate text (validated non-empty, clamped `<= 32` chars for Contract D) |
| `plate_text_len` | `std::uint8_t` | Byte length of `plate_text` |
| `confidence` | `float` | Clamped to `[0.0f, 1.0f]` |
| `bbox` | `pipeline::BoundingBox` | `{x1, y1, x2, y2}` |

### 4.2 `LogRecordQueue` (`BoundedDropNewestSpscQueue<FixedLogRecord>`)

- Preallocates ring vector of size `capacity` (`logging.queue_capacity`) at construction.
- `try_push_drop_newest(const FixedLogRecord&)`:
  - If closed or `size_ == capacity_`: increments `counters_.dropped`, returns `false` immediately without blocking or evicting existing queued records.
  - Otherwise copies POD record into `ring_[tail_]`, advances `tail_`, increments `size_` and `counters_.enqueued`, updates `peak_depth_`, notifies `T3_helper`, returns `true`.
- `pop_wait()`: blocks on `std::condition_variable` until `size_ > 0 || closed_`.

### 4.3 `RotatingFileConfig` & `AsyncLogWriterConfig`

- `RotatingFileConfig`:
  - `path` (`std::string`, `"stdout"`, `"-"`, or filesystem path)
  - `max_file_size_bytes` (`std::uint64_t`, default `10ULL * 1024ULL * 1024ULL`)
  - `max_rotated_files` (`std::uint32_t`, default `3`, `>= 1`)
- `AsyncLogWriterConfig`:
  - `file` (`RotatingFileConfig`)
  - `queue_capacity` (`std::size_t`, `>= 1`)
  - `gated_mode` (`bool`)
  - `pin_thread` (`bool`)
  - `log_writer_core` (`int`)
  - `model_package_version` (`std::string`)
  - `backend_name` (`std::string`)

---

## 5. Runtime Config & Benchmark Output Entities

### 5.1 `RuntimeConfig` Additions (`edgealpr::io`)

- `OcrConfig`: `bool gating_enabled = true`, `std::uint32_t max_retries = 3`
- `TrackerRuntimeConfig`: `std::uint32_t max_tracks = 64`, `std::uint32_t min_confirm_frames = 3`, `std::uint32_t max_missed_frames = 15`, `double iou_threshold = 0.3`
- `ThreadCpuPinningConfig`: adds `int log_writer_core = -1` (initialized to `output_core` when `thread_cpu_pinning.log_writer` is omitted)

### 5.2 Per-Mode Benchmark Output JSON (`--benchmark-out`)

```json
{
  "mode": "on",
  "video_path": "/path/to/clip.mp4",
  "ocr_calls": 6,
  "frames_produced": 150,
  "frames_processed": 150,
  "ocr_calls_per_frame": 0.04,
  "cpu_time_sec": 1.24,
  "wall_time_sec": 5.01,
  "cpu_utilization_pct": 24.75,
  "accuracy": {
    "matched": 2,
    "total": 2,
    "rate": 1.0
  },
  "tracks_confirmed": 2,
  "tracks_dropped_capacity": 0,
  "log_records_written": 2,
  "log_records_dropped": 0,
  "stage2_latency_us": {
    "p50": 4200.0,
    "p95": 6800.0,
    "p99": 7900.0
  },
  "rss_kb": {
    "start": 48200,
    "end": 48640
  }
}
```
(`accuracy` is `null` when generated standalone by `edgealpr_engine --benchmark-out` without ground truth, and populated by `scripts/benchmark_alpr.py`.)

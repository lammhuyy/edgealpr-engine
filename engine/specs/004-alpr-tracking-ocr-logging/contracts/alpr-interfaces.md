# Interface Contracts: ALPR Plate Tracking, OCR Gating & JSONL Persistence

**Feature**: `004-alpr-tracking-ocr-logging` | **Date**: 2026-12-08

## 1. Runtime Configuration Contract (`external-outputs` `0.3.0`)

Extends `../contracts/external-outputs/runtime_config.schema.json` backward-compatibly. All existing `0.1.0` and `0.2.0` configs remain valid with defaults applied.

### 1.1 Extended Schema Sections

```json
{
  "contract_version": "0.3.0",
  "capture": { "...": "unchanged" },
  "backend": { "...": "unchanged" },
  "thread_cpu_pinning": {
    "capture": 0,
    "detector": 1,
    "logger": 2,
    "log_writer": 3
  },
  "thresholds": {
    "detector_conf": 0.35,
    "detector_nms_iou": 0.45,
    "ocr_conf": 0.6,
    "min_confirm_frames": 3
  },
  "ocr": {
    "gating": "on",
    "max_retries": 3
  },
  "tracker": {
    "max_tracks": 64,
    "min_confirm_frames": 3,
    "max_missed_frames": 15,
    "iou_threshold": 0.3
  },
  "model_package_path": "/path/to/pkg",
  "logging": {
    "path": "/tmp/plates.jsonl",
    "max_file_size_mb": 10,
    "max_rotated_files": 3,
    "queue_capacity": 64
  },
  "rtsp": { "enabled": false }
}
```

### 1.2 Compatibility & Startup Validation Rules

| Field | Default when omitted | Rejection condition (non-zero startup exit) |
| --- | --- | --- |
| `ocr.gating` | `"on"` | Not a string or value other than `"on"` / `"off"` |
| `ocr.max_retries` | `3` | Non-integer, `< 0`, or `> 32` |
| `tracker.max_tracks` | `64` | Non-integer, `< 1`, or `> 1024` |
| `tracker.min_confirm_frames` | `thresholds.min_confirm_frames` if present, else `3` | Non-integer or `< 1` |
| `tracker.max_missed_frames` | `15` | Non-integer or `< 1` |
| `tracker.iou_threshold` | `0.3` | Non-number, non-finite, `< 0.0`, or `> 1.0` |
| `thread_cpu_pinning.log_writer` | `thread_cpu_pinning.logger` | Negative integer, non-integer, or core outside OS CPU affinity mask |
| Unknown fields inside `ocr` / `tracker` | — | Rejected (`additionalProperties: false`) |

---

## 2. C++17 Module Interfaces

### 2.1 `edgealpr_tracker` (`include/edgealpr/tracker/tracker.hpp`)

Zero dependencies on JSON, backends, vision, or logging. Header-clean against `edgealpr_contracts` (`messages.hpp`) only.

```cpp
namespace edgealpr::tracker {

inline constexpr std::size_t kNoTrackSlot = std::numeric_limits<std::size_t>::max();

[[nodiscard]] float compute_iou(const pipeline::BoundingBox& a,
                                const pipeline::BoundingBox& b) noexcept;

class Tracker {
 public:
  bool configure(const TrackerConfig& cfg,
                 std::size_t max_detections_per_frame = 64,
                 std::string* error_out = nullptr);

  // Associates detections[0..det_count) one-to-one using greedy IoU matching,
  // births tentative tracks up to max_tracks (counting overflow when full),
  // promotes tracks after N consecutive hits, and expires tracks at M misses.
  // Performs zero heap allocations after configure().
  void update(const pipeline::DetectionBox* detections,
              std::size_t det_count,
              TrackerUpdateResult& out) noexcept;

  // Snapshots all active confirmed tracks for clean shutdown / EOS flushing.
  void flush_active(std::vector<Track>& flushed_out) noexcept;

  [[nodiscard]] Track* mutable_track_at(std::size_t slot) noexcept;
  [[nodiscard]] const Track* track_at(std::size_t slot) const noexcept;
  [[nodiscard]] const TrackerStats& stats() const noexcept;
  [[nodiscard]] const TrackerConfig& config() const noexcept;
};

}  // namespace edgealpr::tracker
```

### 2.2 `edgealpr_vision` (`include/edgealpr/vision/ocr_gate.hpp` & `alpr_inference_stage.hpp`)

- **`OcrGate`** (`include/edgealpr/vision/ocr_gate.hpp`, `src/vision/ocr_gate/ocr_gate.cpp`):
  - `bool configure(const OcrGateConfig& cfg, std::string* error_out = nullptr);`
  - `[[nodiscard]] bool should_run(const tracker::Track& track) noexcept;`
  - `bool record_attempt(tracker::Track& track, const char* text, std::size_t text_len, float confidence, const pipeline::BoundingBox& bbox, core::FinalizedTrackRecord& finalized_out) noexcept;`
    - Returns `true` and populates `finalized_out` iff the track transitioned to finalized + emitted with valid non-empty best plate text on this attempt.
  - `bool finalize_on_expiry(tracker::Track& track, core::FinalizedTrackRecord& finalized_out) noexcept;`
  - `bool finalize_on_shutdown(tracker::Track& track, core::FinalizedTrackRecord& finalized_out) noexcept;`
  - `[[nodiscard]] const OcrGateStats& stats() const noexcept;`
  - `void note_ocr_call() noexcept;` (used in `"off"` baseline mode so `ocr_calls` is tracked uniformly).
- **`AlprInferenceStage`** (`include/edgealpr/vision/alpr_inference_stage.hpp`, `src/vision/alpr_inference_stage.cpp`):
  - `AlprInferenceStageConfig` retains `max_src_width`, `max_src_height`, `ocr_conf_threshold` first (preserving 3-arg aggregate init), followed by `ocr_gating_enabled = false`, `ocr_max_retries = 3`, `tracker::TrackerConfig tracker{}`.
  - `process(const pipeline::Frame& frame, pipeline::DetectionResult& out, std::vector<core::FinalizedTrackRecord>* finalized_out) noexcept`:
    1. `run_detect(...)`
    2. If `!cfg_.ocr_gating_enabled`: `run_ungated_ocr(...)` (exact pre-change behavior)
    3. If `cfg_.ocr_gating_enabled`: `tracker_.update(...)` → finalize expired tracks → per-detection `ocr_gate_.should_run` → `run_crop_and_ocr(...)` → `ocr_gate_.record_attempt(...)` → populate `out.boxes`, `out.track_ids`, and sparse `out.ocr_results`.
  - `flush_finalized(std::vector<core::FinalizedTrackRecord>& finalized_out) noexcept`
  - `stage_stats() const noexcept -> core::InferenceStageStats`

### 2.3 `edgealpr_io` Log Writer (`include/edgealpr/io/log_writer/`)

- **`LogRecordQueue`** (`log_record_queue.hpp`): bounded SPSC queue with `try_push_drop_newest()`, `pop_wait()`, `close()`, and `snapshot()`.
- **`RotatingFile`** (`rotating_file.hpp`, `src/io/log_writer/rotating_file.cpp`): size-based rotation (`<path>.1` .. `<path>.N`), line-atomic boundary check, `stdout`/`-` pass-through, test delay/error injection hooks.
- **`AsyncLogWriter`** (`async_log_writer.hpp`, `src/io/log_writer/async_log_writer.cpp`):
  - Implements `core::IResultSink`.
  - `void start();` — launches `T3_helper`, enforces CPU pinning handshake (`PinningError` on failure).
  - `void stop() noexcept;` — closes `q_log_`, joins `T3_helper` cleanly.
  - `write_result(...)` (gating `"off"` per-frame records) & `write_finalized_records(...)` (gating `"on"` per-track records): zero-allocation push of `FixedLogRecord` to `q_log_`. Returns `true` even when queue drops overflow records (so `Pipeline` does not miscount queue backpressure drops as `dropped_output_error`; queue drops are tracked in `LogWriterStats::queue.counters.dropped`).
  - `flush() noexcept;` — signals drain and joins/flushes writer safely without throwing.

### 2.4 `edgealpr_core` Backward-Compatible Hooks

- `IFrameProcessor`: adds default `process(frame, out, finalized_out)` delegating to 2-arg `process`, `flush_finalized(finalized_out)`, and `stage_stats()`.
- `IResultSink`: adds default `start()`, `stop()`, `write_finalized_records(...)`, `log_writer_stats()`.
- `Pipeline`: uses `Stage2Packet` in `ResultPool` and `q2_`; calls `processor_->flush_finalized(...)` once on EOS/stop before closing `q2_`; calls `sink_->start()` on startup (or lets `T3` own/start the sink) and `sink_->stop()` during `Pipeline::stop()`.

---

## 3. JSONL Schema & Test-Only Validation Contract

- **Schema Reference**: `../contracts/external-outputs/log_record.schema.json` (`0.1.0`, unchanged).
- **Required fields (exact 7, `additionalProperties: false`)**:
  - `wall_ts_utc`: string matching `^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?Z$`
  - `track_id`: integer `>= 0`
  - `plate_text`: string, length `[1, 32]` (UTF-8 character count / clamped bytes)
  - `confidence`: number in `[0.0, 1.0]`
  - `bbox`: object with exact 4 numeric keys `x1`, `y1`, `x2`, `y2`
  - `model_package_version`: SemVer string matching schema regex
  - `backend_name`: `"onnxruntime" | "tensorrt" | "fake"`
- **Test-Only Validator**: `tests/unit/log_record_schema_validator.hpp` loads `../contracts/external-outputs/log_record.schema.json` at test runtime and verifies every record in unit, integration, rotation, and benchmark tests. Production targets do not link or run schema validation.

---

## 4. CLI & Per-Mode Benchmark Contract

- CLI flag: `--benchmark-out <path.json>`
- Emits one JSON file per invocation containing `mode`, `ocr_calls`, `frames_produced`, `frames_processed`, `ocr_calls_per_frame`, `cpu_time_sec`, `wall_time_sec`, `cpu_utilization_pct`, `accuracy`, `tracks_confirmed`, `tracks_dropped_capacity`, `log_records_written`, `log_records_dropped`, `stage2_latency_us`, `rss_kb`.
- `scripts/benchmark_alpr.py --config-base <cfg.json> --ground-truth <gt.json> --out-dir <dir>` runs both `"on"` and `"off"` modes, validates emitted JSONL lines against `../contracts/external-outputs/log_record.schema.json`, computes plate accuracy, and writes `bench_gating_on.json` and `bench_gating_off.json`.

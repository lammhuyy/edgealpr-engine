# Research: ALPR Plate Tracking, OCR Gating & JSONL Persistence

**Feature**: `004-alpr-tracking-ocr-logging` | **Date**: 2026-12-08

## R1: Greedy IoU Association vs. Hungarian Algorithm

- **Decision**: Compute the pairwise Intersection-over-Union (IoU) matrix into a preallocated fixed-capacity scratch array (`max_tracks * max_detections_per_frame`, default `64 * 64 = 4096` candidate pairs, ~48 KB) inside `Tracker::configure()`, sort valid candidate pairs (`iou >= iou_threshold`, default `0.3f`) in descending order of IoU with deterministic tie-breaking (lower `track_id`, then lower detection index), and perform greedy one-to-one assignment guarded by two fixed-capacity boolean match flags (`det_matched`, `track_matched`). Zero heap allocations occur during `Tracker::update()`.
- **Rationale**: With `max_tracks = 64` and bounded per-frame detections (`<= 64`), greedy IoU runs in well under `20 µs` on Raspberry Pi 5, uses deterministic static-capacity scratch storage, and directly satisfies the architectural constraint of using greedy matching unless a measured multi-plate crossing failure justifies Hungarian assignment.
- **Alternatives considered**:
  - *Hungarian / Munkres `O(N^3)` assignment*: Deferred until a recorded benchmark clip shows measurable ID-swap failures under greedy matching; easily swappable inside `Tracker::update()` behind the same interface if ever needed.
  - *Kalman filter / SORT velocity state*: Adds motion-model tuning complexity without requirement; cross-gap re-identification is explicitly out of scope.

## R2: Refactoring `AlprInferenceStage::process` (`detect -> track -> gate -> OCR`) & `ocr.gating: "off"` Parity

- **Decision**: Refactor `AlprInferenceStage::process` (`src/vision/alpr_inference_stage.cpp`) into four explicit `noexcept`, zero-allocation steps reusing existing `Preprocessor` (`det_pre_`, `ocr_pre_`), `ocr_pre_.process_crop()`, `IInferenceBackend` (`OnnxRuntimeBackend` / `FakeBackend`), `DetectorPostprocessor`, and `OcrPostprocessor` (CTC decode) completely unchanged:
  1. **Detect (`run_detect`)**: `det_pre_.process` → `det_backend_->infer` → `det_post_.decode` into preallocated `det_boxes_scratch_`.
  2. **Bypass when `ocr.gating: "off"` (`ocr_gating_enabled == false`)**: Execute the exact pre-change per-detection loop (synthetic `track_id = i + 1`, crop into preallocated `ocr_input_buf_`, `ocr_backend_->infer`, `ocr_post_.decode`, filter by `ocr_conf_threshold`, increment `ocr_calls_`). This preserves identical outputs and serves as the benchmark baseline and regression check.
  3. **Track + Gate + OCR when `ocr.gating: "on"` (`ocr_gating_enabled == true`)**:
     - **Track**: `tracker_.update(det_boxes_scratch_, box_count, tracker_out_)` associates boxes one-to-one, births tentative tracks up to capacity (`64`), increments `tracks_dropped_capacity` when full, and yields any tracks expiring at `missed_frames == M`. Expired confirmed unemitted tracks holding a valid non-empty best OCR read emit a `FinalizedTrackRecord`.
     - **Gate & OCR**: For each detection `i`, push `det_box` into `out.boxes`. If the track table was full (`det_to_track_slot[i] == kNoTrackSlot`), push `track_id = 0` and `ocr_results = std::nullopt` (or omit unmatched overflow from tracking—keeping `boxes.size() == track_ids.size() == ocr_results.size()`). For valid tracks, push `track.track_id` and query `ocr_gate_.should_run(track)`. If `false` (tentative or already finalized), push `std::nullopt` into `out.ocr_results`. If `true` (newly confirmed or retrying `< conf_threshold` within `max_retries`), crop plate into preallocated `ocr_input_buf_`, invoke `ocr_backend_->infer`, decode via `ocr_post_.decode`, increment `ocr_calls_`, pass decoded `(text, conf, det_box)` to `ocr_gate_.record_attempt(...)` (which updates best read, finalizes immediately on `conf >= conf_threshold` or `attempts == 1 + max_retries`, and emits one `FinalizedTrackRecord`), and populate `out.ocr_results[i]` exclusively with the OCR result decoded on this frame (or `std::nullopt` if decode was empty/failed).
  4. **Aggregate Init Compatibility**: Keep `AlprInferenceStageConfig{max_src_width, max_src_height, ocr_conf_threshold}` backward-compatible as a 3-arg aggregate in C++ tests (`ocr_gating_enabled = false` default in C++ struct), while `RuntimeConfig` defaults `ocr.gating` to `"on"` and `main.cpp` explicitly sets `stage_cfg.ocr_gating_enabled = cfg.ocr.gating_enabled`.
- **Rationale**: Zero modifications to proven preprocessing, backend execution, or CTC decoding; guarantees byte-for-byte parity when `ocr.gating` is `"off"` and prevents breaking existing Feature 002/003 unit and integration tests that construct `AlprInferenceStageConfig` with 3 fields.
- **Alternatives considered**:
  - *Placing tracker logic inside `Pipeline::run_inference()`*: Rejected because `edgealpr_core` must remain independent of vision/tracker logic and `AlprInferenceStage` already owns detector/OCR buffers and postprocessors.
  - *Defaulting `AlprInferenceStageConfig::ocr_gating_enabled` to `true`*: Rejected because existing Feature 002 tests assert OCR runs on every frame in a 20-frame single-box alloc-trap loop.

## R3: Transporting Finalized Per-Track Log Records from T2 to T3 Without Modifying Contract C `messages.hpp`

- **Decision**: Keep `../contracts/pipeline-messages/messages.hpp` (`0.1.0`) completely unchanged. Introduce an internal pooled `core::Stage2Packet` carried in `ResultPool` and `q2_`:
  - `pipeline::DetectionResult detection{}` (untouched Contract C struct; pre-reserved to `max_detections_per_frame = 64` so capacity matches `max_tracks`)
  - `std::vector<core::FinalizedTrackRecord> finalized_tracks{}` (pre-reserved to `64` in `ResultPool`, cleared on release preserving heap capacity → 0 hot-path allocations)
  - `bool is_flush_only = false` (enables T2 to send a final flush packet upon EOS or clean shutdown after calling `processor_->flush_finalized(...)`, without holding a `FrameBufferHandle`)
  Extend `core::IFrameProcessor` and `core::IResultSink` with backward-compatible virtual methods that have default implementations delegating to the existing methods.
- **Rationale**: Cleanly handles all finalization events—including track expiry on frames with zero detections, EOS/shutdown drain of active tracks with pending below-threshold best reads, and retry exhaustion where the winning read came from an earlier frame rather than the current frame's `DetectionResult::ocr_results`—without breaking Contract C `0.1.0` or existing sink/processor tests.
- **Alternatives considered**:
  - *Editing `contracts/pipeline-messages/messages.hpp`*: Rejected to uphold Contract C `0.1.0` fidelity.
  - *Pushing directly from T2 into `AsyncLogWriter`'s queue*: Rejected because Constitution IV requires T3 to own sinks and T2→T3 communication to flow exclusively via bounded `q2_`.

## R4: T3 Asynchronous Log-Writer Helper Thread, Drop-Newest Queue, `nlohmann/json` Serialization & Rotation

- **Decision**: Implement `src/io/log_writer/` (`edgealpr_io`) with three focused components:
  1. `LogRecordQueue` (`include/edgealpr/io/log_writer/log_record_queue.hpp`): preallocated fixed-capacity SPSC ring buffer (`capacity = logging.queue_capacity`) holding POD `FixedLogRecord` structs (`wall_ts_epoch_us`, `track_id`, fixed `char plate_text[64]`, `plate_text_len`, `confidence`, `BoundingBox bbox`). `try_push_drop_newest()` never blocks, never allocates, and increments `counters_.dropped` when full.
  2. `RotatingFile` (`src/io/log_writer/rotating_file.cpp`): RAII POSIX fd manager (`O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC` with `O_TRUNC` on fresh run if desired or clean rotation tracking) tracking `bytes_written_`. Before writing a complete JSONL line of length `L`, if `bytes_written_ + L > max_file_size_bytes` (default `10 * 1024 * 1024`), closes active fd, rotates `<path>.(N-1) -> <path>.N`, ..., `<path> -> <path>.1` up to `max_rotated_files`, opens a fresh `<path>`, and resets `bytes_written_ = 0`. Never splits a JSON line across files. Passes `stdout` / `-` through without rotation. Counts write/rotation errors cleanly without throwing. Includes test hooks (`set_simulated_delay`, `set_inject_write_error`) for throttled-sink latency isolation tests.
  3. `AsyncLogWriter` (`src/io/log_writer/async_log_writer.cpp`, implementing `core::IResultSink`): owned exclusively by T3, spawns one internal helper thread (`T3_helper`) pinned to `thread_cpu_pinning.log_writer` (defaulting to `thread_cpu_pinning.logger` when omitted) with a startup `std::promise<int>` pinning handshake. T3 converts finalized records (when `gated_mode == true`) or per-frame `DetectionResult` entries (when `gated_mode == false`) into POD `FixedLogRecord`s with zero allocations and enqueues them via `try_push_drop_newest()`. `T3_helper` pops records, formats RFC 3339 UTC timestamps, serializes compact single-line JSON with `nlohmann::json` (`j.dump() + '\n'`), and writes through `RotatingFile`. On `flush()` / destructor, `q_log_.close()` wakes `T3_helper` to drain queued records and join cleanly.
- **Rationale**: Satisfies amended Constitution Principle IV (v1.0.1), uses `nlohmann/json` for serialization strictly inside `T3_helper` off the hot path, guarantees throttled or full disks never stall T1/T2/T3 frame processing, and leaves existing `JsonlWriter` intact for backward-compatible unit tests.
- **Alternatives considered**:
  - *Constructing `nlohmann/json` objects on T3*: Rejected because it causes dynamic heap allocations on T3's hot path.
  - *Drop-oldest on `q_log_`*: Rejected because Constitution IV mandates drop-newest with exact drop counting for `q_log_`.

## R5: Test-Only JSON Schema Validation Against `../contracts/external-outputs/log_record.schema.json`

- **Decision**: Implement a header-only test validator (`tests/unit/log_record_schema_validator.hpp`) using `nlohmann::json` and `<regex>` that loads `../contracts/external-outputs/log_record.schema.json` at test execution time and validates every structural and value rule (`type`, `additionalProperties: false`, `required`, `pattern`, `minLength`, `maxLength`, `minimum`, `maximum`, `enum`, nested `bbox` object). Also include schema checking in `scripts/benchmark_alpr.py` using Python stdlib (`json`, `re`) with automatic `jsonschema` upgrade if available.
- **Rationale**: System Python (`3.14.4`) does not include the third-party `jsonschema` package, and production engine targets must not embed schema-validation overhead. Loading the real contract file directly inside C++ GoogleTest ensures `scripts/test.sh` enforces schema conformance offline across all presets with zero production binary bloat.
- **Alternatives considered**:
  - *Requiring `pip install jsonschema`*: Rejected because offline/sandboxed `./scripts/test.sh` runs cannot rely on external Python package installation.
  - *Adding a C++ Draft 2020-12 schema library dependency*: Rejected as unnecessary build overhead for a compact 56-line contract schema.

## R6: Runtime Configuration Evolution (`0.3.0`) & Per-Mode Benchmark JSON Output

- **Decision**:
  1. Backward-compatibly extend `contracts/external-outputs/runtime_config.schema.json` and `src/io/config.cpp` (`0.3.0`, keeping all `0.1.0` and `0.2.0` configs valid) with optional sections:
     - `ocr`: `{"gating": "on" | "off" (default "on"), "max_retries": integer >= 0 (default 3)}`
     - `tracker`: `{"max_tracks": integer [1..1024] (default 64), "min_confirm_frames": integer >= 1 (default 3, falling back to thresholds.min_confirm_frames if set), "max_missed_frames": integer >= 1 (default 15), "iou_threshold": number [0.0..1.0] (default 0.3)}`
     - `thread_cpu_pinning.log_writer`: optional `integer >= 0` (defaults to `thread_cpu_pinning.logger` when omitted).
  2. Add optional `--benchmark-out <path.json>` CLI flag to `edgealpr_engine` (`src/main.cpp`) that samples `CLOCK_PROCESS_CPUTIME_ID` and `steady_clock` around the pipeline run and writes a compact JSON metrics file at shutdown (`mode`, `ocr_calls`, `frames_produced`, `frames_processed`, `ocr_calls_per_frame`, `cpu_time_sec`, `wall_time_sec`, `cpu_utilization_pct`, `accuracy`, `tracks_confirmed`, `tracks_dropped_capacity`, `log_records_written`, `log_records_dropped`, `stage2_latency_us`, `rss_kb`).
  3. Add `scripts/benchmark_alpr.py` to run both `"on"` and `"off"` modes on a recorded test clip + ground-truth plate manifest, validate emitted JSONL against `../contracts/external-outputs/log_record.schema.json`, compute plate read accuracy, and emit `bench_gating_on.json` and `bench_gating_off.json` for the downstream report feature.
- **Rationale**: Measures exact engine process CPU time and OCR call counters directly inside `edgealpr_engine`, while keeping ground-truth accuracy comparison and schema verification cleanly decoupled in a repeatable script.
- **Alternatives considered**:
  - *Hardcoding ground-truth label matching inside `edgealpr_engine`*: Rejected to keep production CLI clean and decoupled from benchmark ground-truth formats.

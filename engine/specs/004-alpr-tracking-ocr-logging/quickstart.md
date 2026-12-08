# Quickstart & Validation Guide: ALPR Plate Tracking, OCR Gating & JSONL Persistence

**Feature**: `004-alpr-tracking-ocr-logging` | **Date**: 2026-12-08

## 1. Build & Automated Test Suites (`scripts/test.sh`)

Run all existing and new unit, conformance, and integration tests from `/home/fablabnnlh/edgealpr-engine/engine`:

```bash
# Default CPU / FakeBackend unit & integration suite
./scripts/test.sh debug

# With ONNX Runtime golden package tests
./scripts/test.sh debug-ort

# With ONNX Runtime + GStreamer file-source tests
./scripts/test.sh debug-ort-gst

# Sanitizers (memory, UB, and data-race verification)
./scripts/test.sh asan-ubsan
./scripts/test.sh tsan

# ARM64 cross-compilation check for Raspberry Pi 5
cmake --preset aarch64-cross-ort && cmake --build --preset aarch64-cross-ort -j
```

**Expected outcome**: All presets configure, compile with `-Wall -Wextra -Werror -Wpedantic`, and pass 100% of CTest targets with zero sanitizer findings and zero hot-path allocation trap hits (`EDGEALPR_ENABLE_ALLOC_TRAP`).

---

## 2. Validation Scenario 1 — Tracker Unit Tests (`test_tracker`)

Covers P1 requirements in isolation (no OCR or file I/O required):
- **Birth & confirmation (`N = 3`)**: Tentative track receives a monotonic `track_id` on frame 1, resets streak if missed before frame 3, and transitions to confirmed on the 3rd consecutive matched frame.
- **Association**: One-to-one greedy IoU matching (`>= 0.3`) across multi-plate frames; zero duplicate or split matches.
- **Occlusion (`< M`)**: Track missing for `1..14` frames survives with its original `track_id` and resets `missed_frames = 0` upon reappearance.
- **Expiry (`M = 15`)**: Track missing for `15` consecutive frames expires, releases its slot for reuse, and a later appearance receives a new `track_id`.
- **Fixed capacity (`64`)**: At `64` active tracks, extra unmatched detections are ignored without eviction or heap allocation (`g_hot_allocs == 0`) and `tracks_dropped_capacity` increments accurately.

Run directly via CTest after building:
```bash
ctest --preset debug -R "TrackerTest|OcrGateTest" --output-on-failure
```

---

## 3. Validation Scenario 2 — OCR Gating & Baseline Regression (`ocr.gating: "on"` vs `"off"`)

Covers P2 requirements:
- **`ocr.gating: "on"`**:
  - Zero OCR calls while tentative (`frames 1..2`).
  - Exactly `1` OCR call on confirmation (`frame 3`) when confidence `>= 0.6`, and `0` OCR calls on remaining frames of that track.
  - When confidence `< 0.6`, executes up to `3` retries on subsequent matched frames, keeps the highest-confidence non-empty decode, and stops early if any retry reaches `>= 0.6`.
  - `DetectionResult::ocr_results[i]` is populated **only** on frames where OCR ran for track `i`, and `std::nullopt` on all skipped frames.
- **`ocr.gating: "off"`**:
  - Runs OCR on every detection of every frame and produces outputs matching pre-change behavior.

Run directly:
```bash
ctest --preset debug-ort -R "OcrGateTest|AlprInferenceStage|OnnxRuntime" --output-on-failure
```

---

## 4. Validation Scenario 3 — Async Log Writer, Throttled Sink, Rotation & Schema Validation

Covers P3 requirements:
- **Throttled / Full-Disk Isolation**: With simulated sink write delay (e.g., `25 ms`/record) or injected write/disk-full errors saturating `logging.queue_capacity`:
  - Stage 2 inference latency percentiles (`p50`/`p95`/`p99`) remain statistically unchanged vs. unthrottled run.
  - Pipeline completes cleanly without crashes or hung threads (`accounting_ok() == true`, `pool_in_use_at_shutdown == 0`).
  - `log_queue.counters.dropped` equals the exact count of dropped records.
- **Size-Based Rotation**: Emitting records past `max_file_size_mb` (and unit-tested small byte limit) rotates `<path>.1 .. <path>.N` without splitting any JSON line.
- **Schema Validation**: Every emitted line across active and rotated files passes validation against [log_record.schema.json](../../../contracts/external-outputs/log_record.schema.json) via `tests/unit/log_record_schema_validator.hpp`.
- **CPU Pinning & Race Freedom**: `T3_helper` pins to `thread_cpu_pinning.log_writer` (or `logger` fallback) and passes `./scripts/test.sh tsan` with zero data races.

Run directly:
```bash
ctest --preset tsan -R "AsyncLogWriter|Pipeline" --output-on-failure
```

---

## 5. Validation Scenario 4 — Recorded Video Benchmark (`on` vs `off` JSON Reports)

Run both modes on a recorded test video with known ground-truth plates using `scripts/benchmark_alpr.py`:

```bash
python3 scripts/benchmark_alpr.py \
  --engine-bin ./build/release-ort-gst/edgealpr_engine \
  --config-base ./configs/file_source_example.json \
  --ground-truth /path/to/known_plates_gt.json \
  --out-dir /tmp/edgealpr-bench
```

**Expected outputs**:
- `/tmp/edgealpr-bench/bench_gating_on.json`
- `/tmp/edgealpr-bench/bench_gating_off.json`
- Verify in the summary output:
  - `ocr_calls_per_frame < 0.1` for `ocr.gating: "on"` in the common case.
  - Lower `cpu_time_sec` and `cpu_utilization_pct` with gating `"on"` vs `"off"`.
  - Plate read `accuracy.rate` preserved across both modes.
  - `100%` of emitted JSONL records pass validation against `../contracts/external-outputs/log_record.schema.json`.

---

## 6. Validation Scenario 5 — 10-Minute Endurance Run & Negative Startup Checks

```bash
# 10-minute continuous run (e.g., looped file clip or camera)
./build/release-ort-gst/edgealpr_engine \
  --config /path/to/endurance_10min.json \
  --duration-sec 600 \
  --benchmark-out /tmp/edgealpr_10min_bench.json

# Validate every JSONL line across active + rotated files against log_record.schema.json
python3 scripts/benchmark_alpr.py --validate-only /path/to/plates.jsonl*

# Negative startup validation (expect non-zero exit + clear stderr diagnostic)
./build/debug/edgealpr_engine --config /tmp/bad_ocr_gating.json
```

See [data-model.md](data-model.md) and [contracts/alpr-interfaces.md](contracts/alpr-interfaces.md) for field definitions, state transitions, and validation bounds.

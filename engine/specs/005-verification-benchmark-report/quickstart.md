# Quickstart & Validation Guide: Verification Layer & Benchmark Report

**Feature**: `005-verification-benchmark-report` | **Date**: 2026-12-09

## 1. Prerequisites (x86_64 & Raspberry Pi 5)

### Raspberry Pi 5 (`aarch64`) Prerequisites

On Raspberry Pi OS / Debian ARM64, install the verification and GStreamer packages before running `scripts/verify.sh` or `scripts/bench.sh`:

```bash
sudo apt-get update
sudo apt-get install -y \
  cmake g++ pkg-config python3 \
  valgrind linux-perf \
  libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
  gstreamer1.0-tools gstreamer1.0-plugins-base \
  gstreamer1.0-plugins-good gstreamer1.0-libav
```

Enable unprivileged `perf stat` counters on Pi 5 (kernel default `perf_event_paranoid` is often `4`, which blocks hardware/task counters):

```bash
# Immediate session
sudo sysctl -w kernel.perf_event_paranoid=1

# Persistent across reboots (recommended for unattended verification)
echo 'kernel.perf_event_paranoid = 1' | sudo tee /etc/sysctl.d/99-edgealpr-perf.conf
sudo sysctl --system
```

Verify ONNX Runtime SDK and golden package are present (downloaded once via `./scripts/setup-ort-sdk.sh`):
- `.sdk/onnxruntime-aarch64` (on Raspberry Pi 5) or `.sdk/onnxruntime-x64` (on `x86_64`)
- `.sdk/golden-pkg`

*(Note: On `x86_64` workstations, install `valgrind` and `linux-tools-common linux-tools-$(uname -r)` if `perf` is missing.)*

---

## 2. Build Release Engine Binary

From `/home/fablabnnlh/edgealpr-engine`:

```bash
./engine/scripts/test.sh release-ort-gst
```

*(Or `release-ort` when GStreamer is disabled in a headless core environment.)*

---

## 3. Validation Scenario 1 — Engine `--metrics-json` Output

Verify the machine-readable shutdown metrics flag serializes `PipelineMetrics` cleanly without altering engine behavior:

```bash
LD_LIBRARY_PATH=$PWD/.sdk/onnxruntime-x64/lib \
  ./engine/build/release-ort-gst/edgealpr_engine \
  --config ./engine/bench/bench_config.json \
  --duration-sec 2 \
  --metrics-json /tmp/edgealpr_metrics_test.json

python3 -m json.tool /tmp/edgealpr_metrics_test.json | head -n 40
```

**Expected**: Exit `0`, JSON contains `frames`, `buffer_pool` (`in_use_at_shutdown == 0`), `memory_rss_kb`, `queues`, `alpr`, `log_writer`, `process_timing`, and `latency_us.{stage1_capture,stage2_inference,stage3_output,end_to_end}`.

---

## 4. Validation Scenario 2 — Dual-Mode Benchmark (`scripts/bench.sh`)

Run the full demo pipeline unattended for both `ocr.gating: "on"` and `"off"`, excluding the warm-up period:

```bash
./scripts/bench.sh \
  --config ./engine/bench/bench_config.json \
  --video ./engine/tests/fixtures/tiny_test_clip.mkv \
  --warmup-sec 5 \
  --out-dir ./engine/bench/results
```

*(On Pi 5, pass `--video /path/to/full_plates_clip.mp4 --ground-truth /path/to/ground_truth.json`.)*

**Expected**:
- Two JSON files emitted in `engine/bench/results/`:
  - `bench_<host>_onnxruntime_gating-on.json`
  - `bench_<host>_onnxruntime_gating-off.json`
- Both files validate against `contracts/benchmark-result.schema.json`, include non-empty `cpu_per_core_pct` from `/proc/stat`, `peak_rss_kb` from `/proc/<pid>/status` (`VmHWM`), end-to-end (`p50`/`p95`/`p99`) and per-stage latency, sustained FPS, drop counts, OCR call ratio, and accuracy.
- Running with `--warmup-sec` exceeding clip duration fails non-zero with a clear diagnostic rather than writing empty/`NaN` metrics.

---

## 5. Validation Scenario 3 — Sanitizer, Valgrind, and `perf stat` Verification (`scripts/verify.sh`)

### A. Sanitizers (reusing `engine/scripts/test.sh`)

```bash
./scripts/verify.sh sanitizers --out-dir ./engine/bench/results
```

**Expected**: Invokes `engine/scripts/test.sh` on `asan-ubsan-ort`, `asan-ubsan-gst` (when GStreamer is installed), and `tsan`, exits `0` with `project_findings_count == 0`, and writes `verify_<host>_sanitizers.json`.

### B. Valgrind `memcheck`

```bash
./scripts/verify.sh valgrind --duration-sec 3 --out-dir ./engine/bench/results
```

**Expected**: Runs `valgrind --tool=memcheck --leak-check=full --suppressions=engine/tests/suppressions/valgrind.supp` on a short clip, exits `0` with `unsuppressed_errors == 0` and `definite_leaks_bytes == 0`, lists applied third-party suppressions, and writes `verify_<host>_valgrind.json`.

### C. `perf stat` Hot Path

```bash
./scripts/verify.sh perf --duration-sec 5 --out-dir ./engine/bench/results
```

**Expected**: Captures hardware/OS counters (`cycles`, `instructions`, `cache-misses`, `branch-misses`, `task-clock`, `context-switches`) and writes `verify_<host>_perf.json`. Exits non-zero with `sysctl` instructions if `perf_event_paranoid` blocks counter access.

---

## 6. Validation Scenario 4 — Report Regeneration & Multi-Host Drop-In (`scripts/render_report.py`)

```bash
python3 ./scripts/render_report.py \
  --results-dir ./engine/bench/results \
  --suppressions-dir ./engine/tests/suppressions \
  --output ./docs/benchmark-report.md

sha256sum ./docs/benchmark-report.md
python3 ./scripts/render_report.py \
  --results-dir ./engine/bench/results \
  --suppressions-dir ./engine/tests/suppressions \
  --output ./docs/benchmark-report.md
sha256sum ./docs/benchmark-report.md
```

**Expected**:
- Completes in `< 5s` with zero engine rebuilds.
- Repeated runs produce identical `sha256sum` hashes.
- `docs/benchmark-report.md` displays side-by-side `on` vs `off` tables per `(host_name, backend)`, hardware/software versions, sanitizer/Valgrind/`perf` outcomes, every third-party suppression with its one-line justification, and exact reproduction commands.
- Dropping a synthetic second host/backend JSON pair (e.g., `bench_rtx5000_tensorrt_gating-on.json`) into a copy of `results/` and re-running `scripts/render_report.py` adds a new section automatically with zero code modifications.

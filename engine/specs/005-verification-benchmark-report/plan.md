# Implementation Plan: Verification Layer and Reproducible Benchmark Report

**Branch**: `005-verification-benchmark-report` | **Date**: 2026-12-09 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/005-verification-benchmark-report/spec.md`

## Summary

Add the end-to-end verification and reproducible benchmarking layer on top of `edgealpr-engine` without adding any C++ or Python third-party dependencies:
- **Machine-Readable Engine Metrics (`--metrics-json <path>`)**: Extend `engine/src/main.cpp` to serialize the complete `PipelineMetrics` shutdown snapshot (`stage1_capture`, `stage2_inference`, `stage3_output`, `end_to_end` from capture timestamp, drops, queues, OCR calls, and process timing) using the existing `nlohmann/json` dependency, with zero other engine behavior changes.
- **Dual-Mode Unattended Benchmark (`scripts/bench.sh`)**: Bash orchestrator running the full demo pipeline (file source, fixed clip, fixed config, ONNX Runtime backend) in both `ocr.gating: "on"` and `"off"` modes, excluding a configurable warm-up pass, sampling per-core CPU utilization via `/proc/stat` and peak RSS via `/proc/<pid>/status` (`VmHWM`), validating emitted JSONL records, and writing one tagged JSON result file per run under `engine/bench/results/`.
- **Single-Runner Verification (`scripts/verify.sh` + `engine/tests/suppressions/`)**: Bash orchestrator providing `sanitizers` (delegating strictly to `engine/scripts/test.sh <preset>` with existing ASan/UBSan and TSan presets — no second test runner), `valgrind` (`memcheck` on a short clip with committed suppression files), and `perf` (`perf stat` on the pipeline hot path, optional `--record`). Every suppression rule targets third-party libraries (ONNX Runtime, GStreamer) with a one-line `# Justification:` comment; project-code findings must be fixed, never suppressed.
- **Zero-Rebuild Markdown Report (`scripts/render_report.py`)**: Stdlib-only Python 3 renderer scanning `engine/bench/results/*.json` and `engine/tests/suppressions/*.supp` to deterministically produce `docs/benchmark-report.md` with per-`(host_name, backend)` sections, side-by-side `on` vs `off` tables, hardware/software versions, sanitizer/Valgrind/`perf` outcomes, listed third-party suppressions, and reproduction commands.

## Technical Context

**Language/Version**: C++17 (existing `edgealpr_engine` CLI extension only), Bash (`set -euo pipefail` + POSIX `awk`), Python 3 (stdlib-only)

**Primary Dependencies**:
- Existing `nlohmann/json` (`3.11.3`, already linked to `edgealpr_engine` via `edgealpr_io`) — **zero new C++ dependencies**
- Existing `engine/scripts/test.sh` and `engine/CMakePresets.json` (`asan-ubsan-ort`, `asan-ubsan-gst`, `tsan`, `release-ort-gst`, `release-ort`)
- Linux `/proc/stat` and `/proc/<pid>/status` (`VmHWM`) for per-core CPU and peak RSS
- Host verification tools: `valgrind` (`memcheck`), `perf` (`linux-perf`), `python3` stdlib (`json`, `pathlib`, `xml.etree.ElementTree`, `argparse`, `re`) — **zero third-party Python packages**

**Storage**: Stored JSON benchmark and verification summaries in `engine/bench/results/`; committed third-party suppression files in `engine/tests/suppressions/`; rendered report in `docs/benchmark-report.md`.

**Testing**:
- Existing GoogleTest suites via `engine/scripts/test.sh <preset>` (`asan-ubsan-ort`, `asan-ubsan-gst`, `tsan`)
- CLI unit/integration check covering `--metrics-json <path>` completeness and invariants (`accounting_ok == true`, `in_use_at_shutdown == 0`)
- End-to-end validation of `scripts/bench.sh`, `scripts/verify.sh`, and `scripts/render_report.py` (including multi-host drop-in and byte-identity checks)

**Target Platform**: Linux `aarch64` (Raspberry Pi 5) and Linux `x86_64`

**Project Type**: CLI extension (`engine/src/main.cpp`) + Bash/Python verification, benchmark, and reporting layer (`scripts/`, `engine/bench/`, `engine/tests/suppressions/`, `docs/`)

**Performance Goals**: Zero runtime overhead in steady-state hot paths (`--metrics-json` serializes strictly after `pipeline->stop()`); unattended dual-mode Pi 5 execution; `< 5s` deterministic report regeneration with zero engine rebuilds.

**Constraints**: Do not create a second test runner (reuse `engine/scripts/test.sh`); do not modify hot-path engine behavior; no new C++ or Python dependencies; suppress third-party findings only with one-line justifications; exclude non-goals (cloud CI, GPU benchmark numbers, flame-graph tooling, RTSP).

**Scale/Scope**: One CLI flag (`--metrics-json`) + unit/integration verification; 3 top-level scripts (`bench.sh`, `verify.sh`, `render_report.py`) + portable `engine/scripts/test.sh` path resolution; suppression files; benchmark config + results directory; generated Markdown report in `docs/`.

## Constitution Check

*Violations only (all 10 principles pass pre-design and post-design without violation):*

None.

## Architecture & Data Flow

```text
+------------------------------------------------------------------------------+
| 1. Benchmark Run (./scripts/bench.sh)                                        |
|    For mode in [on, off]:                                                    |
|      - Warm-up pass (WARMUP_SEC, output discarded)                           |
|      - Measured pass: edgealpr_engine --config <tmp_cfg> --metrics-json ...  |
|          + /proc/stat snapshots (before/after) -> per-core CPU %             |
|          + /proc/<pid>/status polling (100ms)  -> peak RSS (VmHWM)           |
|          + JSONL schema check + ground-truth accuracy                        |
|      -> engine/bench/results/bench_<host>_<backend>_gating-<mode>.json       |
+------------------------------------------------------------------------------+

+------------------------------------------------------------------------------+
| 2. Verification Runs (./scripts/verify.sh <sanitizers|valgrind|perf|all>)    |
|    - sanitizers : delegates ONLY to engine/scripts/test.sh <preset>          |
|                   (asan-ubsan-ort, asan-ubsan-gst, tsan [+ optional tsan-ort])|
|    - valgrind   : memcheck on short clip + tests/suppressions/valgrind.supp  |
|    - perf       : perf stat hot-path counters (+ optional --record)          |
|      -> engine/bench/results/verify_<host>_<tool>.json                       |
+------------------------------------------------------------------------------+

+------------------------------------------------------------------------------+
| 3. Report Generation (python3 ./scripts/render_report.py)                    |
|    - Reads engine/bench/results/*.json + engine/tests/suppressions/*.supp    |
|    - Validates schemas, identity tags, and justification-only suppressions   |
|    - Groups deterministically by (host_name, backend), pairs gating on/off   |
|      -> docs/benchmark-report.md (zero rebuilds, byte-identical on rerun)    |
+------------------------------------------------------------------------------+
```

## Raspberry Pi 5 Prerequisites

Before running `scripts/bench.sh` or `scripts/verify.sh` on Raspberry Pi 5 (`aarch64`):
1. **Packages**:
   ```bash
   sudo apt-get update && sudo apt-get install -y \
     cmake g++ pkg-config python3 valgrind linux-perf \
     libgstreamer1.0-dev libgstreamer-plugins-base1.0-dev \
     gstreamer1.0-tools gstreamer1.0-plugins-base \
     gstreamer1.0-plugins-good gstreamer1.0-libav
   ```
2. **Kernel `perf_event_paranoid`**: Pi OS / Linux kernels commonly default `kernel.perf_event_paranoid` to `4`, blocking `perf stat` for unprivileged users. Configure `<= 1`:
   ```bash
   sudo sysctl -w kernel.perf_event_paranoid=1
   # Persistent across reboots:
   echo 'kernel.perf_event_paranoid = 1' | sudo tee /etc/sysctl.d/99-edgealpr-perf.conf
   sudo sysctl --system
   ```
3. **ONNX Runtime `aarch64` SDK & Golden Package**: Run `./scripts/setup-ort-sdk.sh` (or mount `.sdk/onnxruntime-aarch64` and `.sdk/golden-pkg`). `engine/scripts/test.sh` auto-selects `.sdk/onnxruntime-aarch64` on `aarch64`.

## Project Structure

### Documentation (this feature)

```text
engine/specs/005-verification-benchmark-report/
├── plan.md                                  # This file (/speckit-plan output)
├── research.md                              # Phase 0 decisions (R1–R8)
├── data-model.md                            # Phase 1 JSON & suppression schemas/models
├── quickstart.md                            # Phase 1 Pi 5 prerequisites & validation guide
└── contracts/
    ├── cli-interfaces.md                    # CLI flags, exit codes, and script contracts
    ├── benchmark-result.schema.json         # Draft 2020-12 schema for bench_*.json
    └── verification-result.schema.json      # Draft 2020-12 schema for verify_*.json
```

### Source Code (repository root)

```text
scripts/
├── setup-ort-sdk.sh                         # Existing SDK setup script
├── bench.sh                                 # Unattended dual-mode (on/off) benchmark runner
├── verify.sh                                # Sanitizers (via engine/scripts/test.sh), Valgrind, perf stat
└── render_report.py                         # Stdlib-only JSON -> docs/benchmark-report.md renderer

docs/
└── benchmark-report.md                      # Rendered multi-host Markdown benchmark & verification report

engine/
├── CMakePresets.json                        # Existing presets (+ optional tsan-ort preset)
├── scripts/
│   └── test.sh                              # Single test runner (portable arch-aware SDK defaults)
├── src/
│   └── main.cpp                             # Add --metrics-json <path> shutdown serialization
├── bench/
│   ├── bench_config.json                    # Fixed benchmark runtime config (file source, ORT)
│   └── results/                             # Stored bench_*.json and verify_*.json artifacts
└── tests/
    ├── integration/
    │   └── test_onnxruntime_startup_and_pipeline.cpp  # Verify --metrics-json schema & fields
    └── suppressions/
        ├── valgrind.supp                    # Third-party Valgrind suppressions (1-line justification each)
        ├── lsan.supp                        # Third-party LeakSanitizer suppressions (1-line justification)
        └── tsan.supp                        # Optional third-party TSan suppressions (1-line justification)
```

**Structure Decision**: Place the three top-level orchestration scripts in repo-root `scripts/` alongside `setup-ort-sdk.sh`, store fixed benchmark inputs and collected JSON results under `engine/bench/`, commit third-party suppressions under `engine/tests/suppressions/`, render the single Markdown report at `docs/benchmark-report.md`, and delegate all sanitizer builds/tests strictly to `engine/scripts/test.sh`.

## Complexity Tracking

No constitutional violations exist; table omitted.

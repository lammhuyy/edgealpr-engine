# EdgeALPR

Two-project monorepo for real-time edge Automatic License Plate Recognition (ALPR): ONNX export/INT8 quantization on the host and C++17 inference on Raspberry Pi 5 (ONNX Runtime) and NVIDIA RTX 5000 (TensorRT).

## Repository Layout

- `contracts/` — Versioned, machine-checkable interfaces shared across the monorepo (see [contracts/CHANGELOG.md](contracts/CHANGELOG.md)):
  - `contracts/model-package/` — Model package manifest schema, validator, and golden test format (owner: `toolkit/`).
  - `contracts/inference-backend/` — Runtime-agnostic C++17 inference backend header and conformance suite (owner: `engine/`).
  - `contracts/pipeline-messages/` — Plain C++17 pipeline message structs and clock/pool/queue rules (owner: `engine/`).
  - `contracts/external-outputs/` — NVMe JSONL log schema, runtime config schema, and optional RTSP spec (owner: `engine/`).
- `toolkit/` — Python host tooling for training/exporting ONNX models, INT8 calibration/quantization, accuracy gating, and building model packages.
- `engine/` — C++17 real-time ALPR pipeline (capture, detection, tracking, OCR, JSONL logging, optional RTSP) targeting ONNX Runtime and TensorRT.
- `docs/` — Architecture notes, benchmarks, and operational documentation.
- `scripts/` — Helper scripts for environment setup, benchmarking, verification, and report generation.

## Verification & Benchmarking

- **Unattended Dual-Mode Benchmark (`ocr.gating: on` vs `off`)**:
  ```bash
  ./scripts/bench.sh --config engine/bench/bench_config.json --video engine/bench/bench_clip.mkv --ground-truth engine/bench/ground_truth.json --warmup-sec 5 --out-dir engine/bench/results
  ```
- **Sanitizers, Valgrind `memcheck`, and `perf stat` Verification** (reusing `engine/scripts/test.sh` for sanitizers):
  ```bash
  ./scripts/verify.sh sanitizers --out-dir engine/bench/results
  ./scripts/verify.sh valgrind --duration-sec 3 --out-dir engine/bench/results
  ./scripts/verify.sh perf --duration-sec 5 --out-dir engine/bench/results
  ```
- **Zero-Rebuild Markdown Report** (`stdlib`-only Python 3):
  ```bash
  python3 ./scripts/render_report.py --results-dir engine/bench/results --suppressions-dir engine/tests/suppressions --output docs/benchmark-report.md
  ```
- **Latest Benchmark & Verification Report**: [docs/benchmark-report.md](docs/benchmark-report.md).
- **Raspberry Pi 5 Prerequisites**: install `valgrind` and `linux-perf` (`sudo apt-get install -y valgrind linux-perf`) and allow unprivileged performance counters (`sudo sysctl -w kernel.perf_event_paranoid=1`).

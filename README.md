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
- `scripts/` — Helper scripts for environment setup, validation, and CI tasks.

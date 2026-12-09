# Contracts Changelog

All EdgeALPR contracts follow [Semantic Versioning](https://semver.org/):
- `MAJOR`: breaking schema, ABI, or behavioral change.
- `MINOR`: backward-compatible addition.
- `PATCH`: clarification or non-functional fix.

## 0.4.0 / 0.2.0 — 2026-12-09

Backward-compatible minor updates for the optional TensorRT GPU backend (`006-tensorrt-gpu-backend`):
- `external-outputs` (`runtime_config.schema.json` `0.4.0`):
  - Added optional `"gpu_index"` (integer `>= 0`, default `0`) under `"backend"` to select the single CUDA device.
  - Added `"fp16"` to `"backend"."precision"` enum (`["fp32", "fp16", "int8"]`).
- `inference-backend` (`inference_backend.hpp` `0.2.0`):
  - Added `Precision::kFp16` enumerator for TensorRT Turing FP16 tensor-core execution.

## 0.3.0 — 2026-12-08

Backward-compatible minor update to `external-outputs` (`runtime_config.schema.json`):
- Added optional `"ocr"` block (`gating`: `"on" | "off"` default `"on"`, `max_retries`: integer `[0, 32]` default `3`).
- Added optional `"tracker"` block (`max_tracks`: integer `[1, 1024]` default `64`, `min_confirm_frames`: integer `>= 1` default `3`, `max_missed_frames`: integer `>= 1` default `15`, `iou_threshold`: number `[0.0, 1.0]` default `0.3`).
- Added optional `"log_writer"` CPU core pinning field under `"thread_cpu_pinning"`.

## 0.2.0 — 2026-11-30

Backward-compatible minor update to `external-outputs` (`runtime_config.schema.json`):
- Added `"capture"` block supporting `source: "synthetic" | "file" | "camera"`, file playback fields (`file_path`, `playback_mode`, `loop`), live camera defaults (`1280x720` @ `30 fps`, `BGR8`, `camera_name`), and configurable bounded exponential backoff (`backoff_initial_ms`, `backoff_max_ms`, `backoff_multiplier`).
- Retained legacy `"camera"` key as a mutually exclusive alias for `0.1.0` compatibility.

## 0.1.0 — 2026-11-28

Initial shared contracts across the EdgeALPR monorepo:

| Contract | Path | Version | Owner | Summary |
| --- | --- | --- | --- | --- |
| `model-package` | `contracts/model-package/` | `0.1.0` | `toolkit/` (produces), `engine/` (consumes) | Manifest schema, example, standalone validator, ONNX-only rule, and golden test package format. |
| `inference-backend` | `contracts/inference-backend/` | `0.1.0` | `engine/` | Minimal runtime-agnostic C++17 backend interface, behavioral guarantees, `FakeBackend`, and conformance test suite. |
| `pipeline-messages` | `contracts/pipeline-messages/` | `0.1.0` | `engine/` | Plain C++17 pipeline structs (`Frame`, `DetectionResult`, `LogRecord`), single monotonic clock, zero-copy pool, and drop-oldest queue contract. |
| `external-outputs` | `contracts/external-outputs/` | `0.1.0` | `engine/` | NVMe JSONL log record schema, runtime configuration schema, and optional H.264 RTSP stream contract. |

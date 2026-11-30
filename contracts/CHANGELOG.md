# Contracts Changelog

All EdgeALPR contracts follow [Semantic Versioning](https://semver.org/):
- `MAJOR`: breaking schema, ABI, or behavioral change.
- `MINOR`: backward-compatible addition.
- `PATCH`: clarification or non-functional fix.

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

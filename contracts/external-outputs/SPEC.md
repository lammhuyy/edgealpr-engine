# Contract D: External Outputs & Runtime Config (`external-outputs`)

- **Version**: `0.1.0` (semver)
- **Owner**: `engine/`
- **Artifacts**: [log_record.schema.json](log_record.schema.json), [runtime_config.schema.json](runtime_config.schema.json)

## 1. JSONL Plate Detection Log

- **Location**: NVMe path configured via `logging.path` (e.g., `/mnt/nvme/edgealpr/plates.jsonl`).
- **Format**: UTF-8 newline-delimited JSON (JSONL) — one compact JSON object per line terminated by `\n`. Every line must validate against [log_record.schema.json](log_record.schema.json) and matches Contract C `LogRecord`.
- **Emission Policy**: Exactly **one record per confirmed plate per track** (`track_id`). Unconfirmed detections are not written.
- **Rotation**: Rotated by file size once the active file reaches `logging.max_file_size_mb`, keeping at most `logging.max_rotated_files` rotated archives (`plates.jsonl.1` .. `plates.jsonl.N`).
- **Backpressure Isolation**: Log writes run on a dedicated async logger thread fed by a bounded queue (`logging.queue_capacity`). If disk I/O is slow or the queue is full, new log records are **dropped and counted** (`QueueCounters::dropped`); logging **never** blocks capture or inference.

## 2. RTSP Video Stream (Optional / Stretch Goal)

> **Status**: Optional stretch goal. The engine must run fully without RTSP when `rtsp.enabled` is `false`.

- **Endpoint**: `rtsp://<host>:<port>/alpr` (default path `/alpr`).
- **Encoding**: H.264.
- **Target Profile**: 720p (`1280x720`) at **15 fps minimum**.
- **Overlay**: Renders each tracked detection's bounding box, `track_id`, and decoded `plate_text` (when available).
- **Backpressure Isolation**: Fed by a bounded drop-oldest queue; encoder stalls or disconnected clients must drop frames cleanly and never backpressure inference or capture.

## 3. Runtime Configuration

- Engine startup loads a JSON config file validated against [runtime_config.schema.json](runtime_config.schema.json).
- Configures camera capture, backend selection (`"onnxruntime"` | `"tensorrt"` | `"fake"`), thread-to-CPU-core pinning map, detector/OCR thresholds, model package directory path, NVMe JSONL logging settings, and RTSP enablement/parameters.
- Startup rejects unknown `MAJOR` `contract_version` or schema violations with a clear error message before initializing hardware or inference backends.

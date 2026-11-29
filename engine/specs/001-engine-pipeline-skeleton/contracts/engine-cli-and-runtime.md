# Phase 1 Contracts: Engine Skeleton CLI, Runtime & Module Interfaces

**Feature**: `001-engine-pipeline-skeleton`  
**Date**: 2026-11-29  
**Monorepo Contracts**:
- Contract B (`inference-backend` `0.1.0`): [inference_backend.hpp](../../../../contracts/inference-backend/inference_backend.hpp), [SPEC.md](../../../../contracts/inference-backend/SPEC.md)
- Contract C (`pipeline-messages` `0.1.0`): [messages.hpp](../../../../contracts/pipeline-messages/messages.hpp), [SPEC.md](../../../../contracts/pipeline-messages/SPEC.md)
- Contract D (`external-outputs` `0.1.0`): [runtime_config.schema.json](../../../../contracts/external-outputs/runtime_config.schema.json), [log_record.schema.json](../../../../contracts/external-outputs/log_record.schema.json)

---

## 1. CLI Contract (`edgealpr_engine`)

```text
edgealpr_engine --config <path/to/config.json> [--duration-sec <seconds>] [--fake-latency-ms <ms>]
```

| Flag | Required | Default | Description |
| --- | --- | --- | --- |
| `--config <path>` | Yes | — | Path to JSON runtime configuration file conforming to Contract D `runtime_config.schema.json` (`0.1.0`). |
| `--duration-sec <N>` | No | `0` (run until `SIGINT`) | Optional wall-time bound in seconds (`> 0`) for automated soak tests; triggers the exact same graceful shutdown path as `SIGINT`. |
| `--fake-latency-ms <ms>` | No | `0` | Optional simulated inference delay injected into `FakeBackend` for manual backpressure testing. |
| `--help` | No | — | Prints usage to `stderr` and exits `0`. |

### Exit Codes

| Exit Code | Meaning |
| --- | --- |
| `0` | Clean startup, run, graceful shutdown (on `SIGINT` or `--duration-sec`), metrics emitted, zero accounting discrepancy. |
| `1` | Startup configuration/schema error (missing file, malformed JSON, schema violation, unsupported contract major version, negative/non-integer CPU core ID, undersized buffer pool, unsupported non-skeleton backend/camera/RTSP option). |
| `2` | Startup OS/runtime initialization error (non-negative CPU core ID disallowed by `sched_getaffinity`, `pthread_setaffinity_np` failure, output file open failure, signal pipe failure). |

---

## 2. Runtime Configuration Contract (`0.1.0`)

Conforms strictly to `../contracts/external-outputs/runtime_config.schema.json` (`additionalProperties: false` on root and nested objects):

### Example Valid Skeleton Config

```json
{
  "contract_version": "0.1.0",
  "camera": {
    "source": "synthetic",
    "width": 640,
    "height": 480,
    "fps": 30.0,
    "pixel_format": "BGR8",
    "buffer_pool_size": 16
  },
  "backend": {
    "type": "fake",
    "precision": "fp32"
  },
  "thread_cpu_pinning": {
    "capture": 0,
    "detector": 1,
    "logger": 2
  },
  "thresholds": {
    "detector_conf": 0.5,
    "detector_nms_iou": 0.45,
    "ocr_conf": 0.6,
    "min_confirm_frames": 1
  },
  "model_package_path": "fake://0.1.0",
  "logging": {
    "path": "stdout",
    "max_file_size_mb": 10,
    "max_rotated_files": 3,
    "queue_capacity": 4
  },
  "rtsp": {
    "enabled": false
  }
}
```

### Startup Validation Rules (Fail-Loud)

1. `contract_version`: Must match SemVer regex and have `MAJOR == 0` (rejects `1.0.0`, `2.0.0`, malformed strings).
2. Strict schema check: All required root and nested fields present, correct JSON types, numeric bounds respected, and unknown fields rejected (`additionalProperties: false`).
3. Skeleton scope guards: `camera.source == "synthetic"`, `backend.type == "fake"`, `rtsp.enabled == false`.
4. Pinning validation: `"capture"`, `"detector"` (or `"inference"`), and `"logger"` present in `thread_cpu_pinning`; every core ID validated via `CPU_ISSET(core, &allowed_affinity_set)`.
5. Pool sizing guard: `camera.buffer_pool_size >= q1_capacity + logging.queue_capacity + 3`.

---

## 3. JSONL Output Stream Contract (`stdout` or File)

When `logging.path` is `"stdout"` or `"-"`, Stage 3 writes compact UTF-8 JSONL to `stdout`; otherwise it writes to the configured file path. Every line conforms to `../contracts/external-outputs/log_record.schema.json`:

```json
{"wall_ts_utc":"2026-11-29T09:35:00.123456Z","track_id":1,"plate_text":"51A-12345","confidence":0.9500,"bbox":{"x1":120.0,"y1":200.0,"x2":280.0,"y2":250.0},"model_package_version":"0.1.0","backend_name":"fake"}
```

- One compact JSON object per canned detection terminated by `\n`.
- Zero diagnostic or metrics text is ever mixed into `stdout`.

---

## 4. Shutdown Metrics Report Contract (`stderr`)

Emitted once on `stderr` immediately after all worker threads join cleanly:

```text
=== EdgeALPR Pipeline Shutdown Metrics ===
Frames:
  produced:              1800
  processed:             1800
  dropped_total:         0
    pool_exhausted:      0
    q1_cap_to_infer:     0
    infer_error:         0
    q2_infer_to_out:     0
    output_error:        0
    shutdown_evicted:    0
  accounting_ok:         true (produced == processed + dropped_total)
Buffer Pool:
  capacity:              16
  in_use_at_shutdown:    0
Queues:
  q1_cap_to_infer:       enqueued=1800 dequeued=1800 dropped=0 depth_final=0 depth_peak=1 capacity=4
  q2_infer_to_out:       enqueued=1800 dequeued=1800 dropped=0 depth_final=0 depth_peak=1 capacity=4
Latency (us, steady_clock):
  stage1_capture:        count=1800 p50=12.0 p95=24.0 p99=40.0 min=8.0 max=85.0
  stage2_inference:      count=1800 p50=6.0  p95=14.0 p99=28.0 min=4.0 max=64.0
  stage3_output:         count=1800 p50=18.0 p95=36.0 p99=62.0 min=10.0 max=120.0
  end_to_end:            count=1800 p50=52.0 p95=98.0 p99=160.0 min=30.0 max=310.0
==========================================
```

- When `count == 0` (e.g., immediate `SIGINT`), latency percentiles report `0.0` cleanly without NaN or division by zero.

---

## 5. C++ Module Boundary Contracts

| CMake Target | Public Headers (`engine/include/edgealpr/...`) | Allowed Dependencies | Forbidden Dependencies |
| --- | --- | --- | --- |
| `edgealpr_contracts` (INTERFACE) | `../contracts/pipeline-messages/messages.hpp`, `../contracts/inference-backend/inference_backend.hpp` | C++17 STL only | Any third-party / vendor headers |
| `edgealpr_core` | `core/frame_buffer_pool.hpp`, `core/result_pool.hpp`, `core/bounded_spsc_queue.hpp`, `core/metrics.hpp`, `core/thread_pinning.hpp`, `core/pipeline.hpp` | `edgealpr_contracts`, `Threads::Threads` (pthread) | `nlohmann/json`, ONNX Runtime, TensorRT, GStreamer |
| `edgealpr_backends` | `backends/fake_backend.hpp` | `edgealpr_contracts` | ONNX Runtime, TensorRT (until optional backend milestones) |
| `edgealpr_io` | `io/config.hpp`, `io/synthetic_source.hpp`, `io/jsonl_writer.hpp`, `io/signal_handler.hpp` | `edgealpr_contracts`, `edgealpr_core`, `nlohmann_json::nlohmann_json` | ONNX Runtime, TensorRT, GStreamer |
| `edgealpr_engine` (BIN) | `src/main.cpp` | `edgealpr_core`, `edgealpr_backends`, `edgealpr_io` | — |

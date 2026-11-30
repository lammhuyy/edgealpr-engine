# Data Model: Real Video Capture (File & Live Camera)

**Feature Branch**: `003-real-video-capture`  
**Date**: 2026-11-30  
**Spec**: [spec.md](spec.md)

---

## 1. Configuration Entities (`edgealpr::io`)

### 1.1 `CaptureSourceType` & `PlaybackMode`

- `CaptureSourceType`: `kSynthetic`, `kFile`, `kCamera`
- `PlaybackMode`: `kNative` (paced via `appsink sync=true`), `kMaxSpeed` (unpaced via `appsink sync=false`)

### 1.2 `BackoffConfig`

| Field | Type | Default | Constraint | Purpose |
| --- | --- | --- | --- | --- |
| `initial_ms` | `uint32_t` | `250` | `>= 1` | Initial sleep before first camera retry |
| `max_ms` | `uint32_t` | `10000` | `>= initial_ms` | Upper bound cap for exponential backoff |
| `multiplier` | `double` | `2.0` | `>= 1.0`, finite | Growth factor applied after consecutive errors |

### 1.3 `CaptureConfig`

Replaces `CameraConfig` semantics while maintaining `RuntimeConfig::camera` mirrored for backward compatibility in existing tests/callers:

| Field | Type | Default | Validation Rule |
| --- | --- | --- | --- |
| `source_type` | `CaptureSourceType` | derived | `"synthetic"`, `"file"`, or `"camera"` |
| `source` | `string` | `""` | Canonical string (`"synthetic"`, `"file"`, or `"camera"`) |
| `file_path` | `string` | `""` | Required non-empty existing readable regular file iff `source == "file"` |
| `playback_mode` | `PlaybackMode` | `kNative` | `"native"` or `"max_speed"` (valid only for `source == "file"`) |
| `loop` | `bool` | `false` | Valid only for `source == "file"` |
| `camera_name` | `optional<string>` | `nullopt` | Optional non-empty `libcamerasrc` camera-name (valid only for `source == "camera"`) |
| `width` | `uint32_t` | `1280` (camera only) | `>= 1`; required for `synthetic`/`file`, optional default for `camera` |
| `height` | `uint32_t` | `720` (camera only) | `>= 1`; required for `synthetic`/`file`, optional default for `camera` |
| `fps` | `double` | `30.0` (camera only) | `> 0.0`, finite; required for `synthetic`/`file`, optional default for `camera` |
| `pixel_format` | `PixelFormat` | `kBGR8` (camera only) | One of `RGB8`, `BGR8`, `NV12`, `YUV420`, `Gray8`; required for `synthetic`/`file` |
| `buffer_pool_size` | `uint32_t` | `16` (camera default if omitted) | In `[2, 256]` and `>= q1_capacity + q2_capacity + 3` |
| `backoff` | `BackoffConfig` | `{250, 10000, 2.0}` | Valid only for `source == "camera"` (validated if provided) |

### 1.4 Startup Fail-Loud Validation Rules

1. JSON root MUST contain either `"capture"` or legacy `"camera"`, never both and never neither.
2. Unknown `capture.source` (or legacy `camera.source`) fails loudly before thread creation.
3. Selecting `"file"` or `"camera"` when `EDGEALPR_ENABLE_GSTREAMER=OFF` fails cleanly at source construction in `main()` before launching pipeline threads.
4. For `"file"`, `file_path` MUST exist on disk, be a regular file (not a directory), and be readable (`std::ifstream` open check) at startup.
5. File-only keys (`file_path`, `playback_mode`, `loop`) on `"synthetic"` or `"camera"` fail validation; camera-only keys (`camera_name`, `backoff_*`) on `"synthetic"` or `"file"` fail validation.
6. `backoff_initial_ms >= 1`, `backoff_max_ms >= backoff_initial_ms`, and `backoff_multiplier >= 1.0`.
7. `buffer_pool_size >= q1_capacity + q2_capacity + 3` always holds.

---

## 2. Capture & Pipeline Entities (`edgealpr::core`, `edgealpr::capture`)

### 2.1 `FrameProduceStatus` & `CaptureSourceStats`

- `FrameProduceStatus`:
  - `kProduced`: `out_frame` populated with pool handle, `seq_no`, `capture_ts_monotonic_ns`, `width`, `height`, `pixel_format`.
  - `kPoolExhausted`: fixed pool had zero free slots; incoming sample was immediately released; `dropped_pool_exhausted_` increments.
  - `kEndOfStream`: non-looping file reached EOF cleanly; T1 closes source and `q1_` without discarding already-queued frames.
  - `kStopped`: stop requested (`SIGINT` / `stop()`).
- `CaptureSourceStats`:
  - `errors` (`uint64_t`): total capture session open failures, bus errors, or stream stalls.
  - `retries` (`uint64_t`): total reconnection attempts initiated after a failure.

### 2.2 `ICaptureSession` & `RetryingFrameSource`

- `SessionPullStatus`: `kFrame`, `kPoolExhausted`, `kEndOfStream`, `kStopped`, `kError`.
- `ICaptureSession`:
  - `open(const std::atomic<bool>& stop_requested) noexcept -> bool`
  - `pull_frame(FrameBufferPool& pool, const std::atomic<bool>& stop_requested, uint64_t seq_no, pipeline::Frame& out_frame) noexcept -> SessionPullStatus`
  - `notify_stop() noexcept -> void`
  - `close() noexcept -> void`
- `RetryingFrameSource` (implements `core::IFrameSource`):
  - Owns `BackoffConfig`, `SessionFactory`, active `std::unique_ptr<ICaptureSession>`, monotonic `next_seq_no_`, `current_delay_ms_`, `errors_`, `retries_`, and an interruptible `std::mutex` + `std::condition_variable` wait for backoff sleeps.
  - Guarantees sequence numbers strictly increment across reconnects (`0, 1, 2, ...`) and only advance on `kFrame` (`kProduced`).

### 2.3 `GStreamerFileSource` & `GStreamerCameraSession`

- `GStreamerFileSource` (implements `core::IFrameSource`):
  - Pimpl owns GStreamer `filesrc -> decodebin -> videoconvert -> videoscale -> capsfilter -> appsink` pipeline.
  - Copies decoded `GstVideoFrame` planes into `FrameBufferPool` via `copy_video_planes_to_pool()`, stamping `seq_no` and `steady_clock::now()` immediately upon sample arrival.
  - Supports `PlaybackMode::kNative` (`appsink sync=true`) and `PlaybackMode::kMaxSpeed` (`appsink sync=false`), plus `loop` (flushing seek to `0` or `READY->PLAYING` reset on EOS).
- `GStreamerCameraSession` (implements `capture::ICaptureSession`):
  - Pimpl owns GStreamer `libcamerasrc -> videoconvert -> videoscale -> capsfilter -> appsink` pipeline configured to target `(width, height, fps, pixel_format)`.
  - Detects bus `GST_MESSAGE_ERROR`, unexpected `GST_MESSAGE_EOS`, or sample-stall timeouts (`> max(2000 ms, 10 * frame_period_ms)`) and returns `SessionPullStatus::kError`.

### 2.4 `PipelineMetrics` Additions

| Field | Type | Source |
| --- | --- | --- |
| `capture_errors` | `uint64_t` | `IFrameSource::capture_stats().errors` collected after T1 joins |
| `capture_retries` | `uint64_t` | `IFrameSource::capture_stats().retries` collected after T1 joins |
| `rss_start_bytes` | `uint64_t` | `/proc/self/statm` sampled right after `Pipeline::start()` completes |
| `rss_end_bytes` | `uint64_t` | `/proc/self/statm` sampled right after `Pipeline::stop()` joins |

Invariants preserved without change:
- `frames_produced == frames_processed + total_dropped()`
- `pool_in_use_at_shutdown == 0`
- `capture-to-queue latency`: recorded in `stage1_hist_` as `steady_now_ns() - frame.capture_ts_monotonic_ns` immediately after `q1_.push_drop_oldest(frame)`.

---

## 3. State Transitions

### 3.1 `GStreamerFileSource` State Machine

```text
[Uninitialized] --(start/first produce)--> [Playing]
   [Playing] --(try_pull_sample ok, pool slot ok)--> copy 1x -> stamp seq/ts -> [Playing] (kProduced)
   [Playing] --(try_pull_sample ok, pool empty)---> unref sample --------------> [Playing] (kPoolExhausted)
   [Playing] --(EOS & loop=true)-------------------> seek(0) / READY->PLAYING --> [Playing]
   [Playing] --(EOS & loop=false)------------------> close pipeline ------------> [Ended] (kEndOfStream)
   [Playing] --(bus error)-------------------------> errors++, close -----------> [Ended] (kEndOfStream)
   [Any]     --(stop_requested / notify_stop)------> close pipeline ------------> [Stopped] (kStopped)
```

### 3.2 `RetryingFrameSource` State Machine (Live Camera)

```text
[Closed] --(produce: session_ == nullptr)--> open()
   |--(open ok)-----------------------------> [Streaming] (delay_ms unchanged until first frame)
   '--(open fail)---------------------------> errors++, retries++, close() -> [BackoffWait]

[Streaming] --(pull_frame)-->
   |--(kFrame)------------------------------> reset delay_ms = initial_ms -> kProduced
   |--(kPoolExhausted)----------------------> reset delay_ms = initial_ms -> kPoolExhausted
   |--(kError or kEndOfStream)--------------> errors++, retries++, close() -> [BackoffWait]
   '--(kStopped)----------------------------> close() -> [Stopped] (kStopped)

[BackoffWait] --(cv.wait_for(delay_ms, stop_requested))-->
   |--(stop_requested == true)--------------> [Stopped] (kStopped immediately, no sleep remainder)
   '--((timeout))---------------------------> delay_ms = min(max_ms, delay_ms * multiplier) -> [Closed] (retry)
```

### 3.3 `Pipeline` Shutdown Paths (Natural File EOF vs. `SIGINT`)

```text
Path A (Non-looping File EOF):
  T1 sees kEndOfStream -> source_->close() -> q1_.close() -> invokes on_capture_eos() -> T1 exits
  T2 finishes remaining items in q1_ -> pushes to q2_ -> q1_.pop_wait() returns nullopt -> T2 exits
  main() wakes from SignalHandler::wait_for_sigint() -> calls pipeline->stop()
  stop() joins T1/T2 (already finished), closes q2_, joins T3 (drains q2_), flushes sink, samples rss_end

Path B (SIGINT / --duration-sec / Early Stop):
  main() calls pipeline->stop()
  stop_capture_ = true -> source_->notify_stop() -> T1 exits & source_->close() -> join T1
  stop_infer_ = true -> q1_.close() -> join T2 -> drain_evict(q1_) -> dropped_shutdown_ += evicted
  q2_.close() -> join T3 -> drain_evict(q2_) -> sink_->flush() -> sample rss_end
```

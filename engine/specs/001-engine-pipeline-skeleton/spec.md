# Feature Specification: Engine Pipeline Skeleton

**Feature Branch**: `001-engine-pipeline-skeleton`

**Created**: 2026-11-29

**Status**: Draft

**Input**: User description: "Build the engine skeleton: a three-thread producer-consumer pipeline that runs end to end with a FakeBackend and a synthetic frame source, no camera and no real models. Requirements: - Thread 1 produces frames (synthetic source), Thread 2 consumes frames and produces DetectionResults (using the FakeBackend's canned detections), Thread 3 consumes results and writes them out (log to stdout/JSONL for now). - Frames come from a fixed pool allocated at startup; frames move between threads by handle, not copies; the final stage returns them to the pool. - Each frame has a sequence number and a monotonic capture timestamp. - Queues are bounded; when full, the oldest item is dropped and a counter increments; the producer never blocks. - Threads are pinned to CPU cores given in a runtime config (JSON). - A metrics report at shutdown shows per-stage latency (p50/p95/p99), queue depths, frames produced/processed/dropped. - Graceful shutdown on SIGINT with no thread leaks. - Success criteria: a 60-second run at 30 fps synthetic input shows zero crashes, correct sequence accounting (produced = processed + dropped), passes under ASan, UBSan and TSan, and Valgrind reports no leaks. - Non-goals: real inference, camera, tracker, RTSP."

## User Scenarios & Testing *(mandatory)*

### User Story 1 - End-to-End Synthetic Pipeline Execution (Priority: P1)

As an engine developer or QA operator, I want to run the complete three-stage producer-consumer pipeline end to end using a synthetic frame source and a canned-detection fake backend so that I can verify frame flow, zero-copy buffer ownership, and output emission without needing a camera or trained ML models.

**Why this priority**: This is the core architectural backbone of the engine. Proving that all three isolated stages run concurrently, pass frames by handle from a fixed startup pool, produce canned detection results, emit JSONL records, and return every buffer handle back to the pool establishes the working MVP skeleton on which real cameras, models, and trackers will later be built.

**Independent Test**: Start the engine with a valid JSON runtime configuration specifying a synthetic frame source and the fake backend, allow it to run at 30 frames per second, stop it cleanly, and verify that compact JSONL output lines are emitted for canned detections, sequence numbers increment strictly from 0, frame pixels are never copied between stages, and every acquired buffer slot is returned to the pool.

**Acceptance Scenarios**:

1. **Given** a valid runtime configuration with synthetic input at 30 fps and the fake backend configured with canned detections, **When** the engine runs, **Then** Stage 1 produces synthetic frames stamped with sequential frame numbers starting at 0 and monotonic capture timestamps, Stage 2 consumes those frames by handle and invokes the fake backend to produce detection results carrying the original frame metadata, and Stage 3 writes one compact JSONL record per canned detection and returns each frame buffer handle to the pool.
2. **Given** a fixed-capacity frame buffer pool allocated at startup, **When** frames move from Stage 1 to Stage 2 and from Stage 2 to Stage 3, **Then** pixel payload memory is never copied between stages, exactly one owner holds each handle at any instant, and no additional frame buffers are allocated after startup.
3. **Given** a fake backend configured to return zero detections for a frame, **When** that frame completes Stage 2 and Stage 3, **Then** Stage 3 still counts the frame as processed and returns its buffer handle to the pool without emitting spurious detection lines.

---

### User Story 2 - Non-Blocking Bounded Backpressure & Drop Accounting (Priority: P2)

As an engine developer or systems engineer, I want inter-stage queues to be strictly bounded with drop-oldest eviction and a non-blocking producer so that live video freshness is preserved under downstream slowdowns without stalling capture or leaking frame buffers.

**Why this priority**: Real-time edge video pipelines must never stall capture or accumulate unbounded latency when inference or disk output slows down. Verifying drop-oldest semantics, immediate handle reclamation on eviction, and exact drop accounting early prevents subtle concurrency and memory-exhaustion defects later.

**Independent Test**: Configure the fake backend with simulated per-frame processing delay exceeding the 30 fps frame interval (for example, 80 ms per frame), run the pipeline, stop it, and verify that Stage 1 continues producing at 30 fps without blocking, queue depths never exceed their fixed capacities, oldest frames are evicted with their buffer handles immediately returned to the pool, sequence gaps correspond to recorded drops, and `produced = processed + dropped` holds exactly.

**Acceptance Scenarios**:

1. **Given** a bounded inter-stage queue at full capacity, **When** the upstream stage pushes a new item, **Then** the oldest queued item is evicted immediately, its frame buffer handle is returned to the pool, the queue's drop counter increments by 1, and the new item is enqueued without blocking the producer.
2. **Given** Stage 2 processing latency is artificially slower than Stage 1's production cadence, **When** the pipeline runs under sustained saturation, **Then** Stage 1 never blocks waiting for Stage 2 or Stage 3, downstream consumers receive the freshest available frames, and the buffer pool does not leak or exhaust permanently.
3. **Given** a slow or stalled Stage 3 output sink that fills the Stage 2-to-Stage 3 queue, **When** Stage 2 pushes new detection results, **Then** the oldest queued detection result is evicted, its frame handle is returned to the pool, the drop counter increments, and Stage 1 and Stage 2 continue running without blocking.

---

### User Story 3 - Runtime JSON Configuration, CPU Core Pinning & Fail-Loud Startup (Priority: P3)

As an operator or benchmark engineer, I want the engine to load its pipeline parameters and per-thread CPU core assignments from a JSON runtime configuration file and validate them strictly at startup so that experiments are reproducible and misconfigurations fail immediately with actionable diagnostics.

**Why this priority**: Deterministic CPU affinity is critical for predictable tail latency on edge hardware, and fail-loud startup prevents wasted benchmark runs or silent misconfiguration.

**Independent Test**: Launch the engine with a valid JSON configuration mapping each stage to an available CPU core and verify each stage thread executes on its assigned core; then launch with invalid JSON, an unsupported contract major version, an out-of-range CPU core ID, and an undersized buffer pool, verifying each case exits non-zero with a clear diagnostic message before starting pipeline execution.

**Acceptance Scenarios**:

1. **Given** a valid JSON runtime configuration specifying CPU core assignments for Stage 1 (capture), Stage 2 (inference), and Stage 3 (output), **When** the engine starts, **Then** each stage thread is pinned to its configured CPU core before entering its main processing loop.
2. **Given** a runtime configuration with malformed JSON, missing required fields, unknown fields, or an unsupported contract major version, **When** the engine starts, **Then** startup fails immediately with a non-zero exit code and a clear diagnostic message identifying the configuration error, without launching worker threads.
3. **Given** a runtime configuration specifying a CPU core ID that does not exist on the host or is outside the allowed CPU affinity set, **When** the engine starts, **Then** startup fails loudly with a non-zero exit code and a diagnostic explaining the invalid core assignment.

---

### User Story 4 - Graceful Shutdown on SIGINT & Shutdown Metrics Report (Priority: P4)

As an operator or QA engineer, I want to stop a running pipeline cleanly via `SIGINT` and receive a complete shutdown metrics report so that I can verify zero thread/resource leaks, inspect per-stage latency percentiles and queue depths, and confirm exact frame accounting across sustained runs.

**Why this priority**: Clean signal-driven termination and day-one observability are mandatory for running 60-second soak tests, validating exact sequence accounting, and verifying memory and concurrency safety.

**Independent Test**: Run the engine at 30 fps synthetic input for 60 seconds, send `SIGINT`, and verify that the process shuts down cleanly within a bounded time window with exit code 0, all worker threads have joined with no leaks, all frame pool slots are returned, and the shutdown metrics report prints per-stage `p50`/`p95`/`p99` latencies, queue depths, and frame counts satisfying `produced = processed + dropped`.

**Acceptance Scenarios**:

1. **Given** the pipeline is actively running at 30 fps synthetic input, **When** `SIGINT` is received, **Then** Stage 1 stops producing new frames, all queued and in-flight frames are cleanly drained or explicitly accounted as dropped with their buffer handles returned to the pool, all three worker threads join completely, and the process exits cleanly with status 0.
2. **Given** a graceful shutdown has completed, **When** the shutdown metrics report is emitted, **Then** it reports per-stage latency percentiles (`p50`, `p95`, `p99`), queue depth observations (current and peak) for each inter-stage queue, and total frames produced, processed, and dropped such that `produced = processed + dropped`.
3. **Given** JSONL output is directed to standard output, **When** the shutdown metrics report is emitted, **Then** the metrics report is written to standard error so that standard output remains clean, valid newline-delimited JSON.

---

### Edge Cases

- **Immediate `SIGINT` before any frame is produced**: The engine shuts down cleanly, joins all threads without hanging, handles empty latency sample sets gracefully (reporting zero/N/A without division-by-zero or crashes), reports `produced = 0, processed = 0, dropped = 0`, and exits with status 0.
- **Repeated `SIGINT` signals during shutdown**: Additional interrupt signals arriving while shutdown is already in progress are handled safely without deadlocking, corrupting metrics, or causing double cleanup.
- **In-flight and queued frames at the moment of `SIGINT`**: Every frame already produced before `SIGINT` is either processed through Stage 3 or explicitly evicted during shutdown and added to the drop counter (with its buffer handle returned to the pool), guaranteeing `produced = processed + dropped` with zero lost frames or leaked buffers.
- **Temporary buffer pool exhaustion**: Startup validation enforces a minimum buffer pool size relative to queue capacities and in-flight slots; if a buffer acquisition still fails at runtime, Stage 1 does not block, increments the drop counter, and continues on schedule.
- **Fake backend inference error on specific frames**: When the fake backend returns a non-OK error status for a frame, Stage 2 does not crash or throw uncaught exceptions; it returns the frame buffer handle to the pool immediately, counts the frame as dropped so sequence accounting stays exact, and continues processing subsequent frames.
- **Output sink write failure (e.g., slow or broken output destination)**: Stage 3 degrades gracefully, counts the error/drop without blocking Stage 1 or Stage 2, returns the frame buffer handle to the pool, and avoids crashing the pipeline.
- **Zero-detection frames**: A frame for which the fake backend returns zero detections still flows through Stage 3, increments the processed frame count by 1, and returns its buffer handle to the pool.
- **Invalid or missing configuration file path**: Missing file, unreadable path, invalid JSON, or invalid field values fail loudly at startup with a clear diagnostic and non-zero exit code before allocating pool memory or spawning threads.

## Requirements *(mandatory)*

### Functional Requirements

- **FR-001**: System MUST execute as a three-thread producer-consumer pipeline with strict single-owner stage isolation: Stage 1 (synthetic frame producer), Stage 2 (inference consumer/producer using the fake backend), and Stage 3 (output consumer and buffer reclaimer).
- **FR-002**: Stage 1 MUST generate synthetic frames according to the configured frame rate, image dimensions, and pixel format without requiring any camera hardware, video device, or media capture subsystem.
- **FR-003**: System MUST stamp each produced frame once at creation with a strictly increasing sequence number starting at `0` (incrementing by `1` per produced frame) and a single monotonic capture timestamp, carrying both values unchanged into the corresponding detection result.
- **FR-004**: System MUST allocate a fixed-size pool of frame buffers once during startup based on the runtime configuration and MUST NOT dynamically allocate frame buffers during steady-state pipeline execution.
- **FR-005**: System MUST transfer frames between stages exclusively by handle without copying pixel payloads. Every frame handle MUST have a single owner at any instant and MUST be returned to the pool by Stage 3 upon completion, or immediately upon queue eviction, error handling, or shutdown drain.
- **FR-006**: Stage 2 MUST execute through the hardware-agnostic inference backend boundary using the fake backend configured with canned detections, producing detection results that carry the frame handle, sequence number, capture timestamp, and canned detection data without requiring real ML models or inference runtimes.
- **FR-007**: Stage 3 MUST consume detection results, emit newline-delimited JSON (JSONL) records (one compact JSON object per line) to standard output or a configured file destination, and return every consumed frame buffer handle to the pool.
- **FR-008**: Every inter-stage queue (Stage 1 to Stage 2, and Stage 2 to Stage 3) MUST enforce a fixed maximum capacity configured at startup. When a queue is full, pushing a new item MUST evict the oldest queued item, immediately return the evicted item's frame buffer handle to the pool, increment the queue's drop counter by 1, and enqueue the new item.
- **FR-009**: Stage 1 MUST never block waiting on downstream queues, Stage 2, or Stage 3. If a frame cannot be acquired from the pool or queued, Stage 1 MUST record it as dropped and continue producing on its configured cadence.
- **FR-010**: System MUST load a JSON runtime configuration at startup, validate it against the runtime configuration contract (including contract major version compatibility, required fields, value constraints, and buffer pool sizing sufficiency), and exit with a non-zero status and clear diagnostic on any violation before spawning pipeline threads.
- **FR-011**: System MUST pin each of the three pipeline threads to the CPU core specified for its stage in the JSON runtime configuration and MUST fail loudly at startup with a non-zero exit status and clear diagnostic if a configured core ID is invalid or cannot be pinned.
- **FR-012**: System MUST record latency measurements derived exclusively from the single monotonic clock—covering per-stage execution latency (Stage 1, Stage 2, and Stage 3) and end-to-end capture-to-completion latency—track inter-stage queue depths (current and peak observed depth per queue), and maintain monotonic counters for frames produced, processed, and dropped (broken down by drop source as well as totals).
- **FR-013**: System MUST handle `SIGINT` gracefully by stopping frame production, cleanly draining or accounting for all queued and in-flight frames, returning 100% of buffer pool handles, joining all worker threads with zero thread leaks, and exiting with status 0 within a bounded shutdown window (under 5 seconds).
- **FR-014**: Across all operating conditions (normal runs, backpressure saturation, injected backend errors, and early or delayed `SIGINT`), total frame accounting MUST satisfy `frames_produced == frames_processed + frames_dropped` exactly, with every allocated pool slot returned to the pool before process exit.
- **FR-015**: At graceful shutdown, the system MUST print a metrics report to standard error showing per-stage latency percentiles (`p50`, `p95`, `p99`), queue depths for each inter-stage queue, and total frames produced, processed, and dropped.
- **FR-016**: Runtime faults (such as an error status returned by the fake backend or an output sink write failure) MUST be handled gracefully without crashing or terminating the pipeline: affected frames MUST be counted as dropped/errored and their buffer handles returned to the pool immediately.
- **FR-017**: Scope exclusions — the system skeleton MUST NOT include or depend on real ML inference runtimes/models, physical camera capture, object tracking, OCR decoding models, or RTSP video streaming.

### Key Entities *(include if feature involves data)*

- **Runtime Configuration**: Startup JSON document defining contract version, synthetic source parameters (dimensions, frame rate, pixel format, buffer pool size), backend selection (`fake`) and canned/fault settings, per-stage CPU core pinning map, thresholds, and JSONL output settings.
- **Frame Buffer Pool & Handle**: Startup-allocated fixed collection of pixel buffers; a handle identifies a single owned buffer slot (including slot identity and generation tracking to detect invalid or duplicate returns) and moves exclusively between owners without copying pixel bytes.
- **Frame**: Data message produced by Stage 1 containing a frame buffer handle, a monotonic sequence number (`seq_no`), a monotonic capture timestamp, width, height, and pixel format.
- **Detection Result**: Data message produced by Stage 2 containing ownership of the frame buffer handle, the originating `seq_no` and monotonic capture timestamp, and zero or more canned detections (bounding boxes, confidence scores, and canned plate text / placeholder track identifiers).
- **Bounded Queue**: Fixed-capacity FIFO channel between adjacent stages supporting non-blocking push with drop-oldest eviction, automatic handle reclamation for evicted entries, and monotonic enqueue, dequeue, and drop counters plus depth observations.
- **Output Log Record (JSONL)**: Compact single-line JSON record emitted by Stage 3 containing the UTC wall-clock timestamp at emission, detection fields (bounding box, confidence, canned plate text, placeholder track ID), backend identifier (`fake`), and synthetic/configured model package version.
- **Shutdown Metrics Report**: Summary emitted upon graceful shutdown reporting per-stage latency percentiles (`p50`, `p95`, `p99`), per-queue depth statistics (current and peak), and exact frame accounting totals (`produced`, `processed`, `dropped`).

## Success Criteria *(mandatory)*

### Measurable Outcomes

- **SC-001**: A continuous 60-second run at 30 frames per second synthetic input completes with zero crashes, zero hangs, and clean exit (status 0) within 5 seconds of receiving `SIGINT`.
- **SC-002**: On 100% of completed runs (nominal 60-second run, saturated backpressure run, fault-injection run, and immediate-`SIGINT` run), exact sequence accounting holds (`frames_produced == frames_processed + frames_dropped` with 0 discrepancy) and 100% of frame buffer pool slots are returned to the pool prior to exit.
- **SC-003**: Automated dynamic verification across the sustained run and test suite reports 0 memory-safety errors, 0 undefined-behavior violations, 0 concurrency data races, 0 memory leaks, and 0 leaked threads.
- **SC-004**: Under downstream saturation (when Stage 2 latency exceeds the 30 fps frame interval by at least 2x), Stage 1 maintains its target production rate without blocking, bounded queues never exceed their configured capacities, oldest items are dropped cleanly, and recorded drop counts match observed sequence gaps exactly.
- **SC-005**: Frame pixel payloads are copied 0 times across inter-stage transfers, and 0 dynamic frame buffer allocations occur during steady-state execution after startup.
- **SC-006**: 100% of pipeline threads run on their configured CPU cores when started with valid configuration, and 100% of invalid startup configurations fail before thread launch with a non-zero exit code and diagnostic message.
- **SC-007**: Every graceful shutdown emits a complete metrics report containing per-stage `p50`, `p95`, and `p99` latencies, queue depths for each inter-stage queue, and total produced, processed, and dropped counts, while every line emitted to the JSONL output stream is valid compact JSON.

## Assumptions

- **Contract Alignment**: Data structures, fake backend behavior, JSON runtime configuration schema, and JSONL output record format follow the existing version `0.1.0` monorepo contracts (`pipeline-messages`, `inference-backend`, and `external-outputs`).
- **Role Mapping for CPU Core Pinning**: In the runtime configuration's `thread_cpu_pinning` map, Stage 1 maps to `"capture"`, Stage 2 maps to `"detector"` (or `"inference"` if specified), and Stage 3 maps to `"logger"`, matching the existing runtime configuration schema while keeping all three skeleton threads pinned.
- **Inter-Stage Queue Capacities**: Stage 2-to-Stage 3 queue capacity uses `logging.queue_capacity` from the runtime configuration; Stage 1-to-Stage 2 queue capacity uses a small fixed bounded default (e.g., 2–4 slots) sized strictly below the configured `camera.buffer_pool_size` so that `buffer_pool_size` always covers both queues plus active in-flight frames across the three stages.
- **JSONL Destination ("stdout/JSONL")**: Configuring `logging.path` to `"stdout"` or `"-"` writes compact JSONL lines to standard output; configuring a filesystem path writes compact JSONL lines to that file. Because tracking is out of scope for this skeleton, canned detections use deterministic placeholder track identifiers (e.g., `0` or canned IDs) and a synthetic model package version string (`"0.1.0"`, derived from `model_package_path` when formatted as `fake://<semver>`, otherwise defaulting to `"0.1.0"`) with `backend_name` set to `"fake"` so every JSONL line conforms to the output log record schema.
- **Metrics Stream Separation**: The shutdown metrics report is printed to standard error (`stderr`) so that piping or capturing JSONL output from standard output (`stdout`) is never corrupted by human-readable metrics text.
- **Bounded Run Verification**: The engine runs continuously until `SIGINT` is received; automated 60-second verification harnesses (or an optional CLI duration flag if provided for test convenience) trigger graceful shutdown cleanly via `SIGINT` after 60 seconds at 30 fps.
- **Target Environment**: CPU core pinning and `SIGINT` handling target Linux host environments (both workstation and edge devices).
- **Explicit Non-Goals**: Real hardware inference backends and trained models, model package checksum loading, physical camera or video-device capture subsystems, multi-frame object tracking, OCR gating/decoding models, log file rotation policies beyond simple JSONL writing, and RTSP streaming are explicitly out of scope for this skeleton feature.

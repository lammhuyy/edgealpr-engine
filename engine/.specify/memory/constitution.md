<!--
Sync Impact Report
- Version change: unversioned template -> 1.0.0 (initial ratification)
- Modified principles:
  - Template Principle 1 -> I. Hot-Path Discipline
  - Template Principle 2 -> II. RAII and Explicit Ownership
  - Template Principle 3 -> III. Backend-Agnostic Core
  - Template Principle 4 -> IV. Three-Thread Model with Owned Resources
  - Template Principle 5 -> V. Bounded Queues and Backpressure
  - Added VI. Fail-Loud Startup, Graceful Runtime Errors
  - Added VII. Contract Fidelity
  - Added VIII. Measured, Not Assumed
  - Added IX. Build Discipline
  - Added X. Scope Control
- Added sections:
  - Target Architecture & Contracts (filled template section 2)
  - Quality Gates (filled template section 3)
- Removed sections: None
- Follow-up TODOs: None
-->

# edgealpr-engine Constitution

`edgealpr-engine` is a C++17 real-time license-plate recognition engine for Linux targeting
Raspberry Pi 5 (ARM64, ONNX Runtime) and x86 workstations with NVIDIA RTX 5000 GPUs (TensorRT)
behind a hardware-agnostic Strategy Pattern interface.

## Core Principles

### I. Hot-Path Discipline
After startup, the `capture -> inference -> sink` path MUST perform zero heap allocations, zero
blocking I/O, and zero unbounded lock waits. All frame buffers MUST be allocated once at startup
from a fixed-size pool. *Test*: runtime allocation traps and Valgrind/perf profiling confirm zero
hot-path allocations.

### II. RAII and Explicit Ownership
Code MUST NOT use naked `new`/`delete` or raw owning pointers. Ownership MUST be explicit via
`std::unique_ptr`, value types, or fixed-pool handles. *Test*: `clang-tidy` ownership checks and
ASan/Valgrind leak checks pass with zero findings.

### III. Backend-Agnostic Core
Pipeline, tracker, and OCR-gating code MUST include only the `InferenceBackend` interface header.
ONNX Runtime and TensorRT headers MUST appear exclusively inside their own backend translation
units. `FakeBackend` MUST be maintained as a first-class implementation for tests. *Test*: include
checks verify zero vendor headers in core targets, and core tests run solely on `FakeBackend`.

### IV. Three-Thread Model with Owned Resources
Execution MUST use three dedicated threads with strict single-owner isolation: (T1) capture thread
owns the camera/GStreamer source; (T2) inference thread owns the model backend, detector, tracker,
and OCR; (T3) output thread owns the RTSP sink and async log writer. Threads MUST communicate only
via bounded queues with no other shared mutable state, and MUST pin to configurable CPU cores from
runtime config. *Test*: TSan passes with zero races; startup tests verify configured core pinning.

### V. Bounded Queues and Backpressure
Every inter-thread queue MUST have a fixed capacity and a documented drop policy (drop-oldest for
live video). The capture thread MUST never block on downstream queues, and every dropped frame MUST
increment a drop counter. *Test*: saturation unit tests assert non-blocking push, drop-oldest
semantics, and exact drop counts.

### VI. Fail-Loud Startup, Graceful Runtime Errors
Configuration and model-package defects MUST fail loudly at startup with a clear diagnostic:
reject unknown contract major versions, verify package checksums, and validate I/O tensor shapes
against the manifest. Runtime faults (dropped frames, slow disk) MUST degrade gracefully, increment
counters, and MUST NOT crash the pipeline. The hot path MUST NOT throw exceptions. *Test*: negative
startup tests assert non-zero exit and diagnostics; fault-injection tests confirm uninterrupted
operation.

### VII. Contract Fidelity
The engine MUST implement `model-package` `0.1.0`, `inference-backend` `0.1.0`,
`pipeline-messages` `0.1.0`, and `external-outputs` `0.1.0`. Every backend MUST pass the identical
conformance test suite against the golden package. *Test*: parameterized GoogleTest conformance
suite passes for `FakeBackend` and every enabled hardware backend.

### VIII. Measured, Not Assumed
Per-stage latency, queue depth, and drop counters MUST exist from day one, and every performance
claim MUST cite a recorded benchmark number. Code MUST build warning-free (`-Wall -Wextra -Werror`)
and pass `clang-tidy`, ASan/UBSan, and TSan builds; Valgrind (`memcheck`) and `perf` MUST be run
for the final benchmark report. *Test*: CI enforces warning-free, `clang-tidy`, and sanitizer
gates; benchmark reports archive metrics and profiler outputs.

### IX. Build Discipline
The engine MUST build with CMake, C++17, and GoogleTest, and cross-compile cleanly for `aarch64`.
Optional backends MUST be CMake options so the project builds and tests without CUDA or TensorRT
installed. *Test*: CI verifies native x86 (with optional backends disabled) and `aarch64` builds.

### X. Scope Control
The minimum viable demo MUST be Raspberry Pi 5 + ONNX Runtime backend +
`capture -> detect -> track -> OCR -> JSONL log`. RTSP streaming and the TensorRT backend are
stretch goals and MUST NOT block or regress the minimum demo. *Test*: MVP end-to-end tests pass
with RTSP and TensorRT CMake options disabled.

## Target Architecture & Contracts

- **Targets**: Linux `aarch64` (Raspberry Pi 5, ONNX Runtime — MVP) and Linux `x86_64` (NVIDIA RTX
  5000, TensorRT — stretch), unified behind `InferenceBackend`.
- **Contracts (`0.1.0`)**: `model-package`, `inference-backend`, `pipeline-messages`, and
  `external-outputs`, verified against the golden package.

## Quality Gates

- **Pre-merge**: `-Wall -Wextra -Werror`, `clang-tidy`, GoogleTest unit and backend conformance
  suites, ASan/UBSan, TSan, and `aarch64` cross-compilation.
- **Final benchmark report**: Recorded per-stage latency, queue depth, and drop metrics alongside
  Valgrind (`memcheck`) and `perf` profiles.

## Governance

- This constitution supersedes conflicting local practices; all plans and PRs MUST verify
  compliance.
- Deviations MUST be recorded in the feature plan's Complexity Tracking section with explicit
  justification before implementation.
- Amendments require updating this file and bumping the semantic version: `MAJOR` for backward-
  incompatible principle removals/redefinitions, `MINOR` for new principles or materially expanded
  rules, and `PATCH` for clarifications or non-semantic edits.

**Version**: 1.0.0 | **Ratified**: 2026-11-28 | **Last Amended**: 2026-11-28

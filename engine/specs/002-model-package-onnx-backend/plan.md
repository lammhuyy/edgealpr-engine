# Implementation Plan: Model Package Loading & ONNX Runtime Backend

**Branch**: `002-model-package-onnx-backend` | **Date**: 2026-11-29 | **Spec**: [spec.md](spec.md)

**Input**: Feature specification from `/specs/002-model-package-onnx-backend/spec.md`

## Summary

Extend `edgealpr-engine` with Contract A (`model-package` `0.1.0`) startup loading/verification, manifest-driven vision preprocessing and detector/OCR postprocessing, and the Contract B (`inference-backend` `0.1.0`) ONNX Runtime CPU backend for `x86_64` and `aarch64` (Raspberry Pi 5). Startup validation parses `manifest.json` using `nlohmann/json`, rejects unknown contract major versions (`major != 0`), verifies the SHA-256 checksum of every model file using a standalone C++17 FIPS 180-4 implementation (chosen over OpenSSL for zero `aarch64` sysroot dependencies and clean Valgrind hygiene; [research.md §R2](research.md#r2-sha-256-implementation-standalone-c17-fips-180-4-vs-openssl-evp)), validates OCR `charset_file` and `blank_token_index`, and inspects every loaded ONNX graph's actual input/output tensor names, shapes, and data types via `Ort::Session` metadata before allowing pipeline startup.

The `OnnxRuntimeBackend` implements `edgealpr::inference::IInferenceBackend` behind a Pimpl header (zero ORT headers outside `src/backends/onnxruntime/`), preallocates 64-byte-aligned I/O buffers and pre-bound `Ort::IoBinding` batch slots (`1..max_dynamic_batch`) during `load()` for zero heap allocations inside `infer()` ([research.md §R1](research.md#r1-onnx-runtime-ortiobinding-vs-plain-ortsessionrun-for-allocation-free-inference)), and exposes configurable CPU `intra_op_threads`. A dependency-free custom bilinear `Preprocessor` (chosen over OpenCV for zero hot-path allocations, no conflicting internal thread pools, and zero `aarch64` sysroot friction; [research.md §R3](research.md#r3-image-resize--preprocessing-custom-zero-allocation-bilinear-preprocessor-vs-opencv)), `DetectorPostprocessor` (host NMS when `!nms_applied`, box/score semantics, inverse coordinate mapping), and `OcrPostprocessor` (`ctc_greedy` decoding with manifest charset/blank index) drive inference strictly from `manifest.json`. The parameterized GoogleTest conformance suite (`CONF-01`–`CONF-16`) validates both `FakeBackend` and `OnnxRuntimeBackend` against the toolkit-generated golden package fixture (`golden/suite.json` + `.npy` tensors).

## Technical Context

**Language/Version**: C++17 (`-std=c++17`, `-Wall -Wextra -Werror -Wpedantic`)

**Primary Dependencies**:
- ONNX Runtime C++ API (`onnxruntime` `1.23.x` / Microsoft `onnxruntime-linux-{x64,aarch64}` SDK via `cmake/FindONNXRuntime.cmake`, gated behind `EDGEALPR_ENABLE_ONNXRUNTIME`)
- `nlohmann/json` (`3.11.3`, startup-only manifest and runtime config parsing; strictly isolated from `core`, `vision`, and hot paths)
- Standalone C++17 FIPS 180-4 SHA-256 (`src/model_package/sha256.cpp`; no OpenSSL dependency)
- Custom zero-allocation fused bilinear preprocessor & detector/OCR postprocessors (`src/vision/`; no OpenCV dependency)
- Canonical monorepo `0.1.0` contracts in `../contracts/model-package/`, `../contracts/inference-backend/inference_backend.hpp`, `../contracts/pipeline-messages/messages.hpp`, and `../contracts/external-outputs/`
- CMake `>= 3.20` with `CMakePresets.json` (`debug`, `release`, `asan-ubsan`, `tsan`, `aarch64-cross`, plus `-ort` presets)

**Storage**: Startup-only reads of model package directory (`manifest.json`, `.onnx` model binaries, `charset.txt`) and runtime JSON configuration; zero runtime disk reads during steady-state inference.

**Testing**: GoogleTest (unit tests for SHA-256, manifest/package validation, preprocessing, detector NMS/inverse transform, OCR CTC greedy decoding; parameterized conformance suite `CONF-01`–`CONF-16` covering `FakeBackend` and `OnnxRuntimeBackend` with toolkit-generated golden `.npy` fixtures and `operator new` hot-path allocation trap; pipeline integration tests) under `debug-ort`, `asan-ubsan-ort`, `tsan`, and Valgrind `memcheck` (`release-ort`).

**Target Platform**: Linux `x86_64` development machines and Linux `aarch64` Raspberry Pi 5 (ARM Cortex-A76 CPU), native and cross-compiled (`aarch64-linux-gnu-g++`).

**Project Type**: Native C++17 libraries (`edgealpr_core`, `edgealpr_model_package`, `edgealpr_vision`, `edgealpr_backends`, `edgealpr_backend_onnxruntime`, `edgealpr_io`) + CLI executable (`edgealpr_engine`).

**Performance Goals**: Zero heap allocations inside `infer()`, `Preprocessor::process()`, `DetectorPostprocessor::decode()`, and `OcrPostprocessor::decode()` after startup `load()`/`configure()`; bit-for-bit deterministic inference outputs across repeated calls; configurable CPU intra-op parallelism (`--intra-op-threads`) on x86 and Raspberry Pi 5.

**Constraints**: Zero allocations on the hot path (`CONF-13` = `0` heap allocs), zero exceptions thrown on the hot path, zero ORT/JSON headers in `edgealpr_core` or public backend/package headers, zero OpenCV/OpenSSL dependencies, strict Contract A/B/D `0.1.0` compliance, TensorRT and physical camera subsystems explicitly excluded.

**Scale/Scope**: Three new engine modules (`src/model_package/`, `src/vision/`, `src/backends/onnxruntime/`), CMake ORT finder & presets, runtime config/pipeline wiring, golden `.npy` conformance harness, and unit/conformance/integration tests.

## Constitution Check

*GATE: Must pass before Phase 0 research. Re-checked after Phase 1 design.*

| # | Principle | Pre-Design Gate | Post-Design Verification & Enforcement Mechanism | Status |
| --- | --- | --- | --- | --- |
| **I** | **Hot-Path Discipline** (zero heap allocs, zero blocking I/O, zero unbounded lock waits; fixed startup buffer pool) | PASS | `OnnxRuntimeBackend::load()` preallocates 64B-aligned `input_storage_`, `output_storages_`, and `BatchBindingSlot`s (`Ort::IoBinding`) up to `max_dynamic_batch`. `Preprocessor`, `DetectorPostprocessor`, `OcrPostprocessor`, and `AlprInferenceStage` preallocate all tables/scratch vectors in `configure()`/`initialize()`. Engine/backend wrapper code performs strictly `0` heap allocs and `0` disk I/O; upstream `libonnxruntime.so.1.23.2` performs bounded constant per-call C++ control-struct allocations inside `Ort::Session::Run()` (recorded and justified as a third-party runtime deviation in Complexity Tracking; [research.md §R1, §R3, §R6](research.md)). Enforced by `CONF-13` `operator new` trap + Valgrind. | **PASS (with justified ORT runtime deviation)** |
| **II** | **RAII and Explicit Ownership** (no naked `new`/`delete` or raw owning pointers) | PASS | `OnnxRuntimeBackend` uses `std::unique_ptr<Impl>` Pimpl owning `Ort::Env`, `Ort::Session`, `Ort::IoBinding` slots, and aligned `std::vector` buffers. Package loader, vision modules, and `.npy` reader use value types (`std::vector`, `std::string`, `std::optional`) and RAII file streams (`std::ifstream`). Verified by ASan/Valgrind and `clang-tidy`. | **PASS** |
| **III** | **Backend-Agnostic Core** (only `inference_backend.hpp` in core; `FakeBackend` first-class) | PASS | `edgealpr_core` and `edgealpr_vision` link only `edgealpr_contracts` (never `nlohmann_json` or `ONNXRuntime`). `<onnxruntime_cxx_api.h>` appears exclusively inside `src/backends/onnxruntime/`. `FakeBackend` remains a first-class member of `edgealpr_backends` and shares `test_inference_backend_conformance`. | **PASS** |
| **IV** | **Three-Thread Model with Owned Resources** (T1 capture, T2 inference, T3 output; single-owner isolation; bounded queues only; CPU core pinning) | PASS | T2 exclusively owns `IInferenceBackend` instances (detector + OCR) and vision `Preprocessor`/`DetectorPostprocessor`/`OcrPostprocessor` instances; zero shared mutable state across threads. Default `intra_op_threads = 1` executes on T2's pinned core; setting `intra_op_threads > 1` on Pi 5 allows explicit operator-configured intra-op CPU parallelism (noted in Complexity Tracking). | **PASS** |
| **V** | **Bounded Queues and Backpressure** (fixed capacity, drop-oldest, capture never blocks, drop counter increments) | PASS | Unchanged from skeleton: `q1` and `q2` remain `BoundedSpscQueue<T>` with drop-oldest eviction and non-blocking T1 capture; inference errors from `OnnxRuntimeBackend::infer()` release handles immediately and increment `dropped_infer_error`. | **PASS** |
| **VI** | **Fail-Loud Startup, Graceful Runtime Errors** (reject unknown major contract versions & bad config at startup; degrade gracefully on runtime faults; no hot-path exceptions) | PASS | `ModelPackageLoader` + `OnnxRuntimeBackend::load()` abort startup before spawning threads with specific diagnostics for unsupported `contract_version` major (`!= 0`), invalid schema, path traversal, missing files, any SHA-256 mismatch, invalid charset/blank index, non-positive `intra_op_threads`, or ONNX graph I/O mismatches (`kFileNotFound`, `kChecksumMismatch`, `kShapeMismatch`, `kDTypeMismatch`). `infer()` catches all `Ort::Exception`s and returns `Status` errors without throwing. | **PASS** |
| **VII** | **Contract Fidelity** (`model-package`, `inference-backend`, `pipeline-messages`, `external-outputs` `0.1.0`; conformance against golden package) | PASS | Implements `model-package` `0.1.0` completely (`manifest.schema.json`, normalization, resize policies, detector/OCR semantics & postprocess) and `inference-backend` `0.1.0` (`OnnxRuntimeBackend` + `FakeBackend`). Parameterized `test_inference_backend_conformance` executes `CONF-01`–`CONF-16` against the toolkit golden package (`golden/suite.json` + `.npy`). | **PASS** |
| **VIII** | **Measured, Not Assumed** (per-stage latency, queue depths, drops from day one; `-Wall -Wextra -Werror`, `clang-tidy`, sanitizers, Valgrind) | PASS | All new targets link `edgealpr_warnings` (`-Wall -Wextra -Werror -Wpedantic`). Existing `LatencyHistogram`, `QueueCounters`, and shutdown accounting metrics cover T2 real-model inference automatically. Verified under `asan-ubsan-ort`, `tsan`, `clang-tidy`, and Valgrind `memcheck`. | **PASS** |
| **IX** | **Build Discipline** (CMake, C++17, GoogleTest, `aarch64` cross-compile ready, optional backends as CMake options) | PASS | `EDGEALPR_ENABLE_ONNXRUNTIME` defaults to `OFF` so builds/tests without ORT installed succeed unchanged. `cmake/FindONNXRuntime.cmake` + `CMakePresets.json` (`aarch64-cross-ort`) enable clean `x86_64` and `aarch64` builds without x86-only intrinsics or external OpenCV/OpenSSL sysroots. | **PASS** |
| **X** | **Scope Control** (MVP-first: Pi 5 + ONNX Runtime; TensorRT & camera excluded) | PASS | Delivers Pi 5 + x86 ONNX Runtime CPU inference + model-package loading + manifest-driven vision pre/postprocessing. `EDGEALPR_ENABLE_TENSORRT` remains `OFF` with zero TensorRT, `.engine` cache, camera, or RTSP implementation. | **PASS** |

**Gate Result**: **ALL 10 PRINCIPLES PASS** (pre-design and post-design). Zero gate failures.

---

## Architecture Diagram: Startup Validation & Hot-Path Isolation

```text
+=======================================================================================================+
|                          STARTUP PHASE (Main Thread — Allocations Allowed)                            |
|                                                                                                       |
|  1. io::load_runtime_config_from_file() -> validates Contract D (allows backend.type="onnxruntime")   |
|  2. model_package::load_model_package(model_package_path):                                            |
|       - Rejects missing/non-dir package, forbidden .engine/.plan files, path traversal ('..')         |
|       - Validates manifest.json schema (strict additionalProperties: false) & contract major == 0     |
|       - Verifies SHA-256 (FIPS 180-4) of EVERY model file in models[]                                 |
|       - Loads OCR charset_file (UTF-8 lines) & validates blank_token_index < charset.size()           |
|  3. backends::OnnxRuntimeBackend::load(to_model_spec(entry)) [for detector & ocr]:                    |
|       - Re-verifies model file SHA-256 (CONF-03) & intra_op_threads >= 1                              |
|       - Creates Ort::Session (CPU EP, ORT_SEQUENTIAL, inter_op=1, intra_op=N, Arena+MemPattern)       |
|       - Inspects graph I/O names, ranks, static/dynamic dims, dtypes vs ModelSpec (CONF-04)           |
|       - Preallocates 64B-aligned I/O buffers + BatchBindingSlots (1..max_dynamic_batch)               |
|  4. vision::{Preprocessor, DetectorPostprocessor, OcrPostprocessor}::configure(...):                   |
|       - Precomputes bilinear lookup tables, normalization constants, & pre-reserves scratch vectors   |
|  [ANY FAILURE ABOVE -> Specific diagnostic to stderr -> exit(1 or 2) BEFORE spawning threads]          |
+=======================================================================================================+
                                                   |
                                                   v (Move owned backends & vision modules to T2)
+=======================================================================================================+
|                        HOT PATH — THREAD 2 (Zero Heap Allocations, No Exceptions)                     |
|                                                                                                       |
|   Q1 Frame (FrameBufferHandle)                                                                        |
|       |                                                                                               |
|       v                                                                                               |
|   [vision::Preprocessor::process()] --(writes preallocated input buffer + PreprocessTransform)        |
|       |                                                                                               |
|       v                                                                                               |
|   [Detector IInferenceBackend::infer()] --(pre-bound Ort::IoBinding / FakeBackend; 0 allocs)          |
|       |                                                                                               |
|       v                                                                                               |
|   [vision::DetectorPostprocessor::decode()] --(score semantics, conf filter, NMS if !nms_applied,     |
|       |                                         inverse PreprocessTransform -> frame pixel boxes)     |
|       v (for each surviving plate box, up to max_dynamic_batch / result capacity)                     |
|   [vision::Preprocessor::process_crop()] -> [OCR IInferenceBackend::infer()]                          |
|       |                                                                                               |
|       v                                                                                               |
|   [vision::OcrPostprocessor::decode()] --(score semantics, CTC greedy w/ manifest charset & blank)    |
|       |                                                                                               |
|       v                                                                                               |
|   ResultPool slot (pre-reserved DetectionResult) -> Q2 -> Thread 3 (JsonlWriter + Pool Release)       |
+=======================================================================================================+
```

---

## CMake Target Dependency Graph

```text
edgealpr_contracts (INTERFACE: ../contracts/pipeline-messages, ../contracts/inference-backend)
  ^
  |--- edgealpr_core (STATIC: pools, SPSC queue, metrics, pinning, pipeline) [ZERO JSON, ZERO ORT]
  |
  |--- edgealpr_model_package (STATIC: sha256, manifest, package_loader)
  |       `-- PRIVATE: nlohmann_json::nlohmann_json, edgealpr_warnings
  |
  |--- edgealpr_vision (STATIC: preprocess, detector_postprocess, ocr_postprocess) [ZERO JSON, ZERO ORT, ZERO OpenCV]
  |       `-- PUBLIC: edgealpr_contracts, edgealpr_model_package
  |
  |--- edgealpr_backends (STATIC: fake_backend)
  |       `-- Optional: edgealpr_backend_onnxruntime (when EDGEALPR_ENABLE_ONNXRUNTIME=ON)
  |               `-- PRIVATE: ONNXRuntime::ONNXRuntime, edgealpr_model_package (sha256 reuse)
  |
  `--- edgealpr_io (STATIC: config, synthetic_source, jsonl_writer, signal_handler)
          `-- PUBLIC: edgealpr_core, nlohmann_json::nlohmann_json

edgealpr_engine (EXECUTABLE: src/main.cpp)
  `-- links edgealpr_core, edgealpr_model_package, edgealpr_vision, edgealpr_backends,
            [edgealpr_backend_onnxruntime], edgealpr_io
```

---

## Project Structure

### Documentation (this feature)

```text
specs/002-model-package-onnx-backend/
├── spec.md                              # Feature specification (validated)
├── plan.md                              # This file (/speckit-plan output)
├── research.md                          # Phase 0 research decisions (R1–R8)
├── data-model.md                        # Phase 1 entities, state machines, invariants
├── quickstart.md                        # Phase 1 build, fixture, and validation guide
├── checklists/
│   └── requirements.md                  # Spec quality checklist
└── contracts/
    └── module-interfaces.md             # Phase 1 C++ module, CLI, CMake, and test contracts
```

### Source Code (repository root `/home/fablabnnlh/edgealpr-engine/engine`)

```text
engine/
├── CMakeLists.txt                       # Add FindONNXRuntime, model_package, vision, optional ORT backend
├── CMakePresets.json                    # Add debug-ort, release-ort, asan-ubsan-ort, aarch64-cross-ort
├── cmake/
│   ├── FindONNXRuntime.cmake            # Resolves ONNXRUNTIME_ROOT (x86_64 & aarch64) or system lib
│   └── toolchains/
│       └── aarch64-linux-gnu.cmake      # Existing Raspberry Pi 5 cross-compile toolchain
├── configs/
│   ├── skeleton_30fps.json              # Existing FakeBackend config
│   └── onnxruntime_golden_example.json  # Example RuntimeConfig selecting backend.type="onnxruntime"
├── include/edgealpr/
│   ├── backends/
│   │   ├── fake_backend.hpp             # Existing FakeBackend
│   │   └── onnxruntime_backend.hpp      # Pimpl OnnxRuntimeBackend (zero ORT headers exposed)
│   ├── model_package/
│   │   ├── manifest.hpp                 # Contract A 0.1.0 typed structs & enums (zero JSON headers)
│   │   ├── package_loader.hpp           # load_model_package(), find_model_entry(), to_model_spec()
│   │   └── sha256.hpp                   # sha256_bytes(), sha256_file()
│   ├── vision/
│   │   ├── preprocess.hpp               # Preprocessor, CropRect, PreprocessTransform
│   │   ├── detector_postprocess.hpp     # DetectorPostprocessor (NMS, box/score semantics, inv transform)
│   │   └── ocr_postprocess.hpp          # OcrPostprocessor (score semantics, CTC greedy decoding)
│   ├── core/                            # Existing core headers (extended only via IInferenceBackend)
│   └── io/                              # Existing io headers (config.hpp extended for ORT option)
├── src/
│   ├── backends/
│   │   ├── fake_backend.cpp             # Existing FakeBackend
│   │   └── onnxruntime/
│   │       └── onnxruntime_backend.cpp  # Ort::Env/Session/IoBinding implementation + graph inspection
│   ├── model_package/
│   │   ├── sha256.cpp                   # Standalone FIPS 180-4 SHA-256 implementation
│   │   ├── manifest_parser.cpp          # Strict nlohmann/json Contract A 0.1.0 parser & validator
│   │   └── package_loader.cpp           # Whole-package validation, SHA-256 check, charset loading
│   ├── vision/
│   │   ├── preprocess.cpp               # Zero-alloc fused bilinear resize/letterbox/color/norm/layout
│   │   ├── detector_postprocess.cpp     # Zero-alloc score decode, threshold, greedy NMS, inv box map
│   │   └── ocr_postprocess.cpp          # Zero-alloc score decode + CTC greedy decode
│   ├── core/                            # Existing T1/T2/T3 pipeline + AlprInferenceStage wiring
│   ├── io/
│   │   └── config.cpp                   # Updated to accept backend.type="onnxruntime"
│   └── main.cpp                         # Updated with --intra-op-threads & model-package/ORT startup
└── tests/
    ├── CMakeLists.txt                   # Registers new unit tests + ORT conformance & fixture path
    ├── unit/
    │   ├── test_sha256.cpp              # NIST FIPS 180-4 vectors + file streaming tests
    │   ├── test_model_package_loader.cpp# Major version, tamper SHA-256, schema, path traversal, charset
    │   ├── test_preprocess.cpp          # Letterbox/stretch, RGB/BGR, NCHW/NHWC, mean-std/scale, 0-alloc
    │   ├── test_detector_postprocess.cpp# xyxy/xywh, normalized/pixel, NMS, score semantics, 0-alloc
    │   └── test_ocr_postprocess.cpp     # softmax/log_softmax/logit, CTC greedy collapse/blanks, 0-alloc
    └── conformance/
        ├── npy_reader.hpp               # Minimal NumPy .npy v1.0/v2.0 reader header
        ├── npy_reader.cpp               # .npy parser (<f4, <f2, |u1, |i1, <i4, <i8)
        └── test_inference_backend_conformance.cpp # Shared FakeBackend + OnnxRuntimeBackend CONF-01..16
```

**Structure Decision**: Extend the existing modular CMake architecture inside `/home/fablabnnlh/edgealpr-engine/engine` by adding `src/model_package/`, `src/vision/`, and `src/backends/onnxruntime/` (with matching public headers under `include/edgealpr/`), preserving strict header boundaries (`core` and `vision` free of JSON and ORT; public headers free of `nlohmann/json` and ORT).

## Complexity Tracking

> **Fill ONLY if Constitution Check has violations that must be justified**

| Deviation | Why Needed | Mitigation & Bounds |
| --- | --- | --- |
| **Principle I (`Hot-Path Discipline`) — Upstream `libonnxruntime.so.1.23.2` internal `ExecutionFrame` allocations** | All engine and backend wrapper code (`OnnxRuntimeBackend::infer()`, `FakeBackend::infer()`, `Preprocessor`, `DetectorPostprocessor`, `OcrPostprocessor`, `AlprInferenceStage`) performs strictly `0` heap allocations after startup. However, ONNX Runtime's `libonnxruntime.so.1.23.2` C++ runtime allocates internal per-call `ExecutionFrame` / session-state `std::vector` control structures inside `Ort::Session::Run()` (~33–46 `operator new` calls per run in empirical testing; see [research.md §R1](research.md#r1-onnx-runtime-ortiobinding-vs-plain-ortsessionrun-for-allocation-free-inference)). No public ONNX Runtime C or C++ API eliminates these ORT-internal `ExecutionFrame` allocations. | All model I/O tensor buffers are preallocated once in `load()` using 64B-aligned `AlignedBuffer`s and pre-bound `Ort::IoBinding` slots with `EnableCpuMemArena()` and `EnableMemPattern()` (measured ~10–13% fewer ORT-internal allocations than `Ort::Session::Run()` with preallocated `Ort::Value`s and `session.use_env_allocators="1"`). `CONF-13` enforces strictly `0` heap allocations across all engine/backend code (`g_hot_allocs == 0`) AND asserts ORT-internal allocations stay bounded (`<= 64` per call) and non-growing across 50 warm runs (`<= single_call_ort_allocs * 50 + 2`). |

*Operational Note on Principle IV (CPU Pinning vs. `intra_op_threads > 1`)*: With the default `--intra-op-threads 1`, ONNX Runtime executes intra-op work synchronously on Thread 2, maintaining strict single-core pinning (`thread_cpu_pinning.detector`). When an operator explicitly sets `--intra-op-threads > 1` (e.g., `4` on Raspberry Pi 5's quad-core Cortex-A76) for higher per-frame CPU throughput, ONNX Runtime spawns its own bounded intra-op worker threads inside Thread 2's `Ort::Session` while keeping Thread 2's single-owner ownership of the backend instance intact.

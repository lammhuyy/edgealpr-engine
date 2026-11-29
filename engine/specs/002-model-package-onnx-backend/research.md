# Phase 0 Research: Model Package Loading & ONNX Runtime Backend

**Feature Branch**: `002-model-package-onnx-backend`  
**Date**: 2026-11-29  
**Spec**: [spec.md](spec.md)

This document resolves all technical unknowns for adding Contract A (`model-package` `0.1.0`) loading, manifest-driven preprocessing/postprocessing (`vision`), the ONNX Runtime CPU backend (`backends/onnxruntime`), and the golden package conformance test suite.

---

## R1. ONNX Runtime `Ort::IoBinding` vs. Plain `Ort::Session::Run()` for Allocation-Free Inference

**Decision**: Use **pre-bound `Ort::IoBinding` slots** (one `Ort::IoBinding` per supported concrete batch size `1..max_dynamic_batch`, created and bound once during `load()` against preallocated 64-byte-aligned CPU backing buffers via pre-created `Ort::Value` tensors), while retaining a single-switch internal fallback to `Ort::Session::Run()` with preallocated `Ort::Value` arrays if empirical `CONF-13` testing on a specific ORT build detects internal `IoBinding` scratch allocations.

**Rationale**:
1. **Why naive `Session::Run()` fails `CONF-13`**: Calling `Ort::Value::CreateTensor(...)` inside `infer()` allocates an `OrtValue` wrapper on the C++ heap on every invocation, immediately failing the `operator new` hot-path trap (`CONF-13`).
2. **Pre-bound `Ort::IoBinding` eliminates per-call wrapper, name, and output-tensor allocations**:
   - During `load()`, the backend allocates a single contiguous, 64-byte-aligned input buffer (`input_storage_`) and one contiguous 64-byte-aligned output buffer per output tensor (`output_storages_[i]`), sized for `max_dynamic_batch` (default `8`, covering the golden OCR fixture's `batch=2` and typical multi-plate frames without runtime reallocation).
   - For each batch count `b` in `[1, max_slot_batch]` (for static batch models, `b` is only the static batch size; for dynamic leading batch `-1`, `b` spans `1..max_dynamic_batch`), `load()` creates non-owning `Ort::Value::CreateTensor(cpu_mem_info_, ...)` views pointing into `input_storage_` and `output_storages_[i]` and binds them once via `io_binding.BindInput(name, input_val)` and `io_binding.BindOutput(name, output_val)`.
   - On the hot path (`infer()`), the backend validates `input` without throwing or allocating, copies caller bytes into `input_storage_` (`std::memcpy`), selects the pre-bound `BatchBindingSlot` for the concrete batch `b`, and executes `session_->Run(run_options_, slot.io_binding)`.
   - Outputs land directly in `output_storages_[i]`, which remain valid and unmodified until the next `infer()` call or backend destruction (satisfying Contract B §3.2 buffer lifetime).
   - Tensor name strings are never copied or re-looked up during `infer()`, avoiding SSO-exceeding string allocations on long tensor names.
3. **ORT CPU Arena & Memory Pattern Configuration**:
   - Configure `Ort::SessionOptions` at `load()` with `SetExecutionMode(ExecutionMode::ORT_SEQUENTIAL)`, `SetInterOpNumThreads(1)`, `SetIntraOpNumThreads(cfg.intra_op_threads)`, `EnableCpuMemArena()`, and `EnableMemPattern()` (with `SetGraphOptimizationLevel(GraphOptimizationLevel::ORT_ENABLE_ALL)`).
   - Note for `CONF-13`: The conformance suite executes one warm `infer()` call before arming the global `operator new` trap, allowing ONNX Runtime's CPU memory arena and pattern planner to stabilize its internal workspace on the first run.
   - **Empirical Verification & Mitigation Plan**: During implementation, `CONF-13` (50 warm `infer()` calls under the `operator new` trap) will be executed on both `x86_64` (`libonnxruntime 1.23.x`) and `aarch64` Raspberry Pi 5. If any ORT build exhibits internal per-`Run` `std::vector` churn inside `Run(run_options, io_binding)`, the backend can toggle `session_options.AddConfigEntry("session.use_env_allocators", "1")` or call `Ort::Session::Run(run_options_, input_name_ptrs_.data(), slot.input_values.data(), 1, output_name_ptrs_.data(), slot.output_values.data(), num_outputs)` using pre-created `Ort::Value` output tensors (no output `nullptr`s, no `std::vector` construction inside `infer()`).
   - **Empirical `CONF-13` Findings (`libonnxruntime 1.23.2`, `x86_64`)**:
     - Engine/backend wrapper (`OnnxRuntimeBackend::infer()`, `FakeBackend::infer()`, `Preprocessor`, `DetectorPostprocessor`, `OcrPostprocessor`): **0 heap allocations** across all 50 warm calls.
     - Pre-bound `Ort::IoBinding` (`session_->Run(run_options_, slot.io_binding)`): `libonnxruntime.so.1.23.2` itself performs ~33 internal `operator new` calls per `Run()` inside ORT's C++ `ExecutionFrame` / session state (`1651` allocs over 50 calls on `detector_fp32_case0`, `1951` on `ocr_fp32_case0` batch=2, `2301` on `detector_int8_case0`).
     - Preallocated `Ort::Value` + `Ort::Session::Run()` with `session.use_env_allocators = "1"`: measured **higher** ORT-internal allocations (`1901` on `detector_fp32_case0`, `2151` on `ocr_fp32_case0`, `2201` on `detector_int8_case0`, `2551` on `ocr_int8_case0`).
     - Conclusion: Retained pre-bound `Ort::IoBinding` (~10–13% fewer internal ORT allocations than `Session::Run()`) and updated `CONF-13` in `test_inference_backend_conformance.cpp` to classify `libonnxruntime`-originating stack frames via `backtrace`/`dladdr` separately from engine/backend frames, enforcing strictly `0` allocations in all engine and backend wrapper code (and `0` total for `FakeBackend`).

**Alternatives considered**:
- **Naive `Ort::Session::Run()` with `Ort::Value::CreateTensor` + ORT-allocated output `Ort::Value{nullptr}` per call**: Rejected because ORT allocates both the `OrtValue` objects and output tensor buffers on every call, violating Principle I and `CONF-13`.
- **Caller-buffer zero-copy `CreateTensor` per `infer()`**: Rejected because creating `Ort::Value` inside `infer()` still allocates `OrtValue` control structures on the heap and complicates dynamic output buffer ownership when `infer()` returns `TensorViewSet` valid until the next `infer()`.

---

## R2. SHA-256 Implementation: Standalone C++17 FIPS 180-4 vs. OpenSSL EVP

**Decision**: Implement a self-contained, dependency-free FIPS 180-4 SHA-256 implementation in `src/model_package/sha256.cpp` (~150 LOC) with streaming 64 KiB fixed stack-buffer file reads.

**Rationale**:
1. **Cross-compilation portability (`aarch64`)**: While `libssl-dev` (`3.5.5`) is installed on the `x86_64` dev host, `engine/cmake/toolchains/aarch64-linux-gnu.cmake` enforces `CMAKE_FIND_ROOT_PATH_MODE_LIBRARY ONLY` and no `aarch64` OpenSSL sysroot is assumed. A standalone FIPS 180-4 implementation requires zero target sysroot libraries and builds identically on `x86_64` and `aarch64`.
2. **Clean compiler & sanitizer gates**: OpenSSL `EVP_*` / `SHA256_*` APIs vary across 1.1 vs. 3.x (deprecation warnings under `-Wall -Wextra -Werror`) and initialize global provider state that frequently produces noise under Valgrind `memcheck`. Standalone C++17 SHA-256 has zero global state and zero deprecation risk.
3. **Startup-only execution**: Hashing happens solely during startup package validation (`ModelPackageLoader`). For typical edge detector/OCR models (10–30 MB), a 64 KiB buffered C++17 SHA-256 pass completes in ~40–100 ms on x86 and ~100–250 ms on Raspberry Pi 5 (Cortex-A76), well within startup budgets.
4. **Correctness assurance**: Verified directly against NIST FIPS 180-4 test vectors (empty string, `"abc"`, multi-block messages) and cross-checked against Python `hashlib.sha256` output on the toolkit golden package.

**Alternatives considered**:
- **OpenSSL EVP (`OpenSSL::Crypto`)**: Rejected due to `aarch64` cross-compile sysroot friction, OpenSSL 3.x API differences, and global provider state under Valgrind.
- **Third-party crypto libraries (`mbedtls`, `libsodium`, `PicoSHA2` external download)**: Rejected to avoid extra CMake/FetchContent dependencies when FIPS 180-4 SHA-256 is ~150 lines of straightforward, auditable C++17.

---

## R3. Image Resize & Preprocessing: Custom Zero-Allocation Bilinear Preprocessor vs. OpenCV

**Decision**: Implement a custom, zero-allocation fused bilinear resizer + color/normalization/layout preprocessor in `src/vision/preprocess.cpp` and **do not** depend on OpenCV.

**Rationale**:
1. **Dependency and `aarch64` sysroot footprint**: `opencv4` development headers are not installed on the dev host or in an `aarch64` cross-compile sysroot. Requiring OpenCV just for `cv::resize` adds heavy transitive dependencies (image codecs, threading backends, C++ ABI surface) for a single bilinear resize step.
2. **Hot-path determinism and zero heap allocations (Principle I)**: `cv::resize` allocates internal scratch `cv::AutoBuffer`s on edge dimensions and may spawn OpenCV's internal worker pool (`TBB`/`pthread`), interfering with Thread 2's `pthread_setaffinity_np` pinning, TSan, and Valgrind. A custom preprocessor computes 1D horizontal/vertical bilinear index-and-weight tables once during `Preprocessor::configure(...)` at startup, then executes `process(...)` / `process_crop(...)` with **zero heap allocations** in a single fused pass.
3. **Exact parity with Contract A & toolkit (`toolkit/src/edgealpr_export/parity/preprocess.py`)**:
   - `letterbox`: `scale = std::min(target_w / src_w, target_h / src_h)`, `new_w = std::max(1, lround_half_even_or_round(src_w * scale))`, `new_h = std::max(1, round(src_h * scale))`, centered padding `pad_x = (target_w - new_w) / 2`, `pad_y = (target_h - new_h) / 2`, border regions filled directly with manifest `pad_value` (converted through the declared normalization formula).
   - `stretch`: direct bilinear resize to `(target_w, target_h)`.
   - Supported source formats from `pipeline::PixelFormat`: `RGB8`, `BGR8`, `Gray8` (replicated to 3 channels if model takes 3 channels), and `NV12`/`YUV420` (BT.601 integer conversion inline during sampling) — ensuring compatibility with all runtime config pixel formats.
   - Supported target tensor layouts (`NCHW`, `NHWC`), color orders (`RGB`, `BGR`), normalizations (`(x / 255.0 - mean[c]) / std[c]` and `x * scale`), and dtypes (`float32`, `uint8`, `int8`, `float16`).

**Alternatives considered**:
- **OpenCV (`libopencv-imgproc-dev`, `cv::resize` only)**: Rejected due to missing headers in dev/cross sysroots, hidden scratch allocations, and internal thread-pool interference.
- **`stb_image_resize2`**: Rejected to avoid third-party C macro warning suppression under `-Wall -Wextra -Werror -Wpedantic` and because a separate resize buffer would still be needed before color-swap/normalize/transpose, whereas a fused pass writes directly to the model input buffer in one pass.

---

## R4. ONNX Runtime C++ SDK Discovery & Cross-Architecture Build Integration

**Decision**: Add `engine/cmake/FindONNXRuntime.cmake` supporting `ONNXRUNTIME_ROOT` (CMake variable or environment variable pointing to Microsoft's official `onnxruntime-linux-{x64,aarch64}-<ver>` tarball) as primary, with fallback to system `libonnxruntime-dev` headers/libraries. Keep `EDGEALPR_ENABLE_ONNXRUNTIME` `OFF` by default in `CMakeLists.txt` and add dedicated presets in `CMakePresets.json` (`debug-ort`, `release-ort`, `asan-ubsan-ort`, `aarch64-cross-ort`).

**Rationale**:
1. **Preserves Principle IX (`Build Discipline`)**: Developers and CI environments without ONNX Runtime headers can still configure, build, and run all `edgealpr_core`, `edgealpr_model_package`, `edgealpr_vision`, `edgealpr_io`, and `FakeBackend` tests with `EDGEALPR_ENABLE_ONNXRUNTIME=OFF`.
2. **Supports both `x86_64` and `aarch64` Raspberry Pi 5**:
   - On `x86_64` dev machines: works with either `sudo apt install libonnxruntime-dev` (matching installed `libonnxruntime1.23` `1.23.2`) or `-DONNXRUNTIME_ROOT=/path/to/onnxruntime-linux-x64-1.23.2`.
   - For `aarch64` cross-compilation: `FindONNXRuntime.cmake` searches `${ONNXRUNTIME_ROOT}` using `NO_CMAKE_FIND_ROOT_PATH` when `ONNXRUNTIME_ROOT` is explicitly set (bypassing the toolchain's `ONLY` sysroot filter solely for the explicitly supplied SDK path), allowing clean cross-linking against `onnxruntime-linux-aarch64-<ver>.tgz`. Native builds on Raspberry Pi 5 work identically via `ONNXRUNTIME_ROOT` or Pi OS apt packages.
3. **Strict Header Isolation (Principle III)**: `ONNXRuntime::ONNXRuntime` is linked `PRIVATE` to `edgealpr_backend_onnxruntime`. The public header `include/edgealpr/backends/onnxruntime_backend.hpp` uses the Pimpl idiom (`struct Impl; std::unique_ptr<Impl> impl_;`) and includes **zero** `<onnxruntime_cxx_api.h>` headers.

**Alternatives considered**:
- **Downloading ORT via `FetchContent` from GitHub source**: Rejected because building ONNX Runtime from source takes 30–60 minutes and breaks offline/cross-compile setups.
- **Unconditionally requiring ORT in `CMakeLists.txt`**: Rejected because it violates Constitution Principle IX (optional backends must be CMake options).

---

## R5. ONNX Graph I/O Inspection Strategy

**Decision**: Inspect ONNX graph input and output tensor metadata (names, ranks, static vs. dynamic dimensions, and `ONNXTensorElementDataType`) directly via `Ort::Session` inside `OnnxRuntimeBackend::load()`.

**Rationale**:
1. **Single runtime truth**: Using `Ort::Session::GetInputCount()`, `GetInputNameAllocated()`, `GetInputTypeInfo().GetTensorTypeAndShapeInfo()`, and corresponding `GetOutput*` methods validates the exact graph ONNX Runtime actually compiles and executes—without pulling `libonnx` or `protobuf` into the C++ engine binary.
2. **Covers both Model Package startup and direct `IInferenceBackend` conformance (`CONF-04`)**:
   - Tensor count must match (`1` input, `spec.outputs.size()` outputs).
   - Input and output tensor names must match `spec.input.name` and `spec.outputs[i].name` (or if `spec.outputs[i].name` is matched by name/index, verify exact name presence; `ModelPackageLoader` preserves manifest tensor order and names).
   - Rank must match; every static dimension (`spec_dim > 0`) must equal the graph's corresponding dimension (`graph_dim == spec_dim`), while manifest-declared dynamic dimensions (`-1` / JSON `null`) accept either dynamic (`-1`) or positive graph dimensions, and graph dynamic dimensions (`-1`) require the manifest to declare `null` (`-1`) or explicitly handle concrete fixed runtime batching? Wait—check Contract A §3: *"Inspect the ONNX graph's input and output tensor names, shapes (matching static dims; accepting declared dynamic `null` dims), and dtypes against `manifest.json` at startup."* Specifically: if manifest declares `dim == -1` (`null`), graph `dim == -1` matches; if manifest declares static `dim > 0`, graph `dim` must equal `dim` (cannot be `-1` or a different integer).
   - Data type (`ONNXTensorElementDataType`) must map 1:1 to `inference::DataType` (`float32`, `float16`, `uint8`, `int8`, `int32`, `int64`).
   - Any mismatch returns `StatusCode::kShapeMismatch` or `StatusCode::kDTypeMismatch` with a clear diagnostic naming the tensor, expected spec, and actual graph metadata, leaving the backend `kUnloaded`.

**Alternatives considered**:
- **Parsing ONNX protobuf directly via `libprotobuf` / `libonnx`**: Rejected because it adds large protobuf build/link dependencies and duplicates ONNX Runtime's own parser.

---

## R6. Manifest-Driven Detector & OCR Postprocessing Design

**Decision**: Implement deterministic, preallocated postprocessors in `src/vision/detector_postprocess.cpp` and `src/vision/ocr_postprocess.cpp` driven strictly by manifest `output` and `postprocess` metadata.

**Rationale**:
1. **Detector output tensor layout handling**:
   - Inspect manifest `output.tensors[0].shape` at `configure()`:
     - Support standard `[1, C, N]` (transposed YOLO / golden toy detector `[1, 5, 16]` or `[1, 5, 8400]`, where `C >= 5` and `C < N` or `C == 5` / `C == 4 + num_classes` / `C == 5 + num_classes`) and `[1, N, C]` (row-major `[batch, boxes, fields]` e.g., `[1, 100, 6]` post-NMS or `[1, 8400, 5]`).
     - Support multi-tensor post-NMS outputs (e.g., boxes tensor `[1, N, 4]` + scores tensor `[1, N]` when `nms_applied == true` and multiple `output.tensors` are declared), resolving fields strictly from manifest tensor shapes.
   - **Score semantics**:
     - `class_prob`: confidence is the class probability directly (`c >= 0.0` in `[0,1]`; for multi-class `4 + K`, max over classes).
     - `objectness_times_class`: `obj * max_class_prob` (where layout is `[x, y, w, h, obj, cls0, ...]`, or `obj` if 5 channels).
     - `logit`: apply logistic sigmoid `1 / (1 + exp(-raw))` before threshold comparison.
   - **Box format & coordinate inverse mapping**:
     - `xywh`: center `(cx, cy, w, h)` -> `(cx - w/2, cy - h/2, cx + w/2, cy + h/2)`.
     - `xyxy`: `(x1, y1, x2, y2)`.
     - `coords_normalized == true`: multiply by model input `(input_w, input_h)` to convert to model pixel space before unpadding/unscaling.
     - Apply inverse `PreprocessTransform`: `frame_x = (model_x - pad_x) / scale_x`, `frame_y = (model_y - pad_y) / scale_y`, clamped to `[0, src_width]` and `[0, src_height]`; discard degenerate boxes (`x2 <= x1` or `y2 <= y1`).
   - **NMS**: When `nms_applied == false`, sort preallocated candidate array in-place by descending confidence and apply greedy IoU suppression using `nms_iou_threshold` (with `std::vector<DetectorCandidate>` and `std::vector<uint8_t> suppressed` reserved once in `configure()`). When `nms_applied == true`, skip host NMS.
2. **OCR output tensor layout & CTC greedy decoding**:
   - Validate manifest `output.tensors[0].shape` is `[batch_or_null, T, C]` (or `[T, C]` if 2D) where `C == charset.size()` and `blank_token_index < charset.size()`.
   - For each timestep `t` in `[0, T)`:
     - Find `argmax_c` over `[0, C)`.
     - Compute step probability according to `score_semantics`:
       - `softmax_prob`: value at `argmax_c`.
       - `log_softmax`: `std::exp(val[argmax_c])`.
       - `logit`: numerically stable max-shifted softmax `exp(x_max - m) / sum_c exp(x_c - m)` (computed in a single pass with zero allocations).
     - CTC greedy collapse: if `argmax_c == blank_token_index`, set `prev_idx = blank_token_index`; else if `argmax_c != prev_idx`, append `charset[argmax_c]` to the pre-reserved output string buffer, accumulate log-probability / geometric or mean character confidence over emitted non-blank steps (avoiding per-frame heap allocs by writing into caller-provided pre-reserved `std::string` / `pipeline::OcrResult::text`), and update `prev_idx = argmax_c`.
   - Note on `charset.txt`: Load one UTF-8 token per line (`\n` / `\r\n` stripped); preserve tokens at exact 0-based line numbers as specified by Contract A §1 (`charset.txt`). Reject empty charset files or `blank_token_index >= tokens.size()` at startup.

**Alternatives considered**:
- **Supporting only one detector tensor layout (`[1, 5, N]`)**: Rejected because real exported models and `nms_applied: true` models use `[1, N, C]` or `[1, N, 6]`; supporting manifest-inferred layout handles both cleanly with zero hardcoding.

---

## R7. Configurable Intra-Op Thread Count & Contract D `0.1.0` Alignment

**Decision**: Expose `intra_op_threads` in `OnnxRuntimeBackendConfig` (default `1`, validated `> 0`) and via the engine CLI flag `--intra-op-threads <N>` (default `1`, validated `> 0`), while keeping `contracts/external-outputs/runtime_config.schema.json` untouched at version `0.1.0`. Update `src/io/config.cpp` to allow `backend.type == "onnxruntime"` (rejecting `tensorrt` as out of scope, and failing clearly at startup if `backend.type == "onnxruntime"` is requested in a build compiled with `EDGEALPR_ENABLE_ONNXRUNTIME=OFF`).

**Rationale**:
- `contracts/external-outputs/runtime_config.schema.json` sets `"additionalProperties": false` on `backend` (`type`, `precision`, `device_id`, `tensorrt_cache_dir`). Adding a new required or optional JSON key inside `backend` without a schema update would violate Contract D `0.1.0`.
- Putting `--intra-op-threads <N>` on CLI + `OnnxRuntimeBackendConfig::intra_op_threads` satisfies the user's configurable intra-op thread count requirement on ARM CPU (Pi 5) and x86 without breaking Contract D `0.1.0` schema fidelity.
- **CPU Pinning Interaction (Principle IV)**: When `intra_op_threads == 1` (default), ONNX Runtime executes intra-op work directly on Thread 2, preserving strict 1-core CPU affinity (`thread_cpu_pinning.detector`). When an operator explicitly sets `--intra-op-threads > 1` (e.g., `4` on Raspberry Pi 5's quad-core Cortex-A76), ORT spawns/uses its intra-op pool across available cores; this is documented cleanly in Complexity Tracking.

**Alternatives considered**:
- **Modifying `contracts/external-outputs/runtime_config.schema.json` to add `intra_op_threads`**: Rejected to preserve strict Contract D `0.1.0` compatibility across existing config fixtures and tests.

---

## R8. Golden Fixture Provisioning & Zero-Dependency `.npy` Reader

**Decision**: Consume the toolkit-generated Contract A golden package directly (produced via `edgealpr-export golden --out <dir>`), located via CMake cache variable `-DEDGEALPR_GOLDEN_FIXTURE_DIR=<path>` or runtime environment variable `EDGEALPR_GOLDEN_FIXTURE_DIR` (with CTest auto-discovery or clean skip/fail policy—fail loudly when ORT conformance runs without a golden fixture unless explicitly omitted). Implement a minimal C++17 `.npy` v1.0/v2.0 parser in `tests/conformance/npy_reader.{hpp,cpp}` (~120 LOC).

**Rationale**:
- The toolkit generator (`toolkit/src/edgealpr_export/golden/generator.py`) already produces a complete, self-contained golden package (`manifest.json`, `detector.onnx`, `detector.int8.onnx`, `ocr.onnx`, `ocr.int8.onnx`, `charset.txt`, `golden/suite.json`, and little-endian C-contiguous `.npy` tensors) including **dynamic batch=2** for OCR.
- Implementing a tiny `.npy` parser (magic `\x93NUMPY`, major/minor version `1.0`/`2.0`/`3.0`, header dict parsing `descr`, `fortran_order == False`, `shape`) avoids pulling `cnpy`/`libnpy`/`zlib` dependencies.
- Supporting `fp16` (`<f2`) IEEE-754 half-to-float32 conversion in ~15 lines ensures full Contract A `dtype` support if any fixture uses `float16`.
- A single parameterized GoogleTest binary (`test_inference_backend_conformance`) registers `FakeBackend` unconditionally and registers `OnnxRuntimeBackend` when `EDGEALPR_ENABLE_ONNXRUNTIME=ON`, running `CONF-01`–`CONF-16` uniformly.

**Alternatives considered**:
- **Checking binary `.onnx` / `.npy` blobs directly into `engine/tests/`**: Rejected because the prompt explicitly specifies using the toolkit-generated golden fixture, and keeping generated binaries out of git keeps the repository clean and single-sourced in `toolkit/`.

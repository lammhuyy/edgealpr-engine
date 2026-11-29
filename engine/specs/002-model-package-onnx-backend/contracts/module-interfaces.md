# Phase 1 Module & Interface Contracts

**Feature Branch**: `002-model-package-onnx-backend`  
**Date**: 2026-11-29  
**Upstream Monorepo Contracts**: `model-package` `0.1.0`, `inference-backend` `0.1.0`, `pipeline-messages` `0.1.0`, `external-outputs` `0.1.0`.

---

## 1. `edgealpr::model_package` Public Interface

Public headers (`include/edgealpr/model_package/sha256.hpp`, `manifest.hpp`, `package_loader.hpp`) MUST NOT include `<nlohmann/json.hpp>` or any ONNX Runtime headers.

- **SHA-256 Digest Helpers**:
  - `std::string sha256_bytes(const void* data, std::size_t size)` — returns 64-character lowercase hex digest.
  - `bool sha256_file(const std::string& file_path, std::string& hex_out, std::string& error_out)` — streams file via fixed stack buffer (`64 KiB`); returns `false` with actionable OS error if missing/unreadable.
- **Package Loader**:
  - `PackageLoadResult load_model_package(const std::string& package_dir, bool verify_checksums = true)`
    - Validates directory, `manifest.json` strict schema (`additionalProperties: false`), `contract_version` SemVer major `== 0`, safe relative paths (rejecting `..`, absolute paths, symlinks escaping `package_dir`, `.engine`/`.plan` files), duplicate `(role, precision)` entries, SHA-256 of **every** model in `models[]`, and OCR `charset_file` + `blank_token_index` bounds.
    - Returns `PackageLoadResult{Status status, std::optional<LoadedModelPackage> package}`.
  - `const PackageModelEntry* find_model_entry(const LoadedModelPackage& pkg, ModelRole role, inference::Precision precision) noexcept`
  - `inference::ModelSpec to_model_spec(const PackageModelEntry& entry)` — converts a validated manifest entry into a Contract B `inference::ModelSpec` (`model_path`, `expected_sha256`, `precision`, `input`, `outputs`).

---

## 2. `edgealpr::vision` Public Interface

Public headers (`include/edgealpr/vision/preprocess.hpp`, `detector_postprocess.hpp`, `ocr_postprocess.hpp`) MUST NOT include `<nlohmann/json.hpp>`, OpenCV, or ONNX Runtime headers.

- **`Preprocessor`**:
  - `bool configure(const model_package::ModelInputSpec& spec, std::uint32_t max_src_width, std::uint32_t max_src_height, std::string* error_out = nullptr)` — precomputes resize lookup tables and normalization parameters once at startup.
  - `bool process(const std::uint8_t* src_data, std::uint32_t src_width, std::uint32_t src_height, std::uint32_t src_stride_bytes, pipeline::PixelFormat src_format, void* dst_data, std::size_t dst_byte_size, PreprocessTransform& out_transform) const noexcept` — zero heap allocations.
  - `bool process_crop(const std::uint8_t* src_data, std::uint32_t src_width, std::uint32_t src_height, std::uint32_t src_stride_bytes, pipeline::PixelFormat src_format, CropRect crop, void* dst_data, std::size_t dst_byte_size, PreprocessTransform& out_transform) const noexcept` — zero heap allocations.
- **`DetectorPostprocessor`**:
  - `bool configure(const model_package::DetectorOutputSpec& out_spec, const model_package::DetectorPostprocessSpec& post_spec, std::uint32_t model_width, std::uint32_t model_height, std::string* error_out = nullptr)` — preallocates candidate/NMS scratch buffers once at startup.
  - `bool decode(const inference::TensorViewSet& outputs, const PreprocessTransform& transform, pipeline::DetectionBox* out_boxes, std::size_t max_boxes, std::size_t& out_count) noexcept` — zero heap allocations, applies manifest score semantics, threshold filtering, host NMS iff `!nms_applied`, and inverse coordinate transform clamped to source bounds.
- **`OcrPostprocessor`**:
  - `bool configure(const model_package::OcrOutputSpec& out_spec, const model_package::OcrPostprocessSpec& post_spec, std::string* error_out = nullptr)` — validates charset & `blank_token_index` against output class dim once at startup.
  - `bool decode(const inference::TensorViewSet& outputs, std::size_t batch_idx, char* out_utf8, std::size_t out_capacity, std::size_t& out_len, float& out_confidence) const noexcept` — zero heap allocations, applies manifest score semantics and `ctc_greedy` decoding.

---

## 3. `edgealpr::backends::OnnxRuntimeBackend` Public Interface

Public header (`include/edgealpr/backends/onnxruntime_backend.hpp`) MUST include ONLY `"inference_backend.hpp"` and standard C++ headers (no `<onnxruntime_cxx_api.h>`).

- Constructor: `explicit OnnxRuntimeBackend(OnnxRuntimeBackendConfig cfg = {});`
- Implements `inference::IInferenceBackend`:
  - `Status load(const ModelSpec& spec)` — validates `intra_op_threads >= 1`, file existence (`kFileNotFound`), SHA-256 (`kChecksumMismatch`), creates ORT CPU session (`ORT_SEQUENTIAL`, `intra_op_threads`, `inter_op_threads = 1`), inspects graph input/output names/shapes/dtypes (`kShapeMismatch` / `kDTypeMismatch`), and preallocates all aligned I/O buffers + `BatchBindingSlot`s. Failure leaves state unloaded.
  - `Result<TensorViewSet> infer(const TensorView& input)` — non-throwing, **zero heap allocations**, validates `kNotLoaded`, `kInvalidArgument`, `kDTypeMismatch`, `kShapeMismatch`, copies input into preallocated buffer, runs pre-bound `IoBinding`, returns backend-owned `TensorViewSet` valid until next `infer()` or destruction.
  - `BackendInfo info() const` — returns `{"onnxruntime", loaded_precision, "cpu"}`.
  - `Shape input_shape() const noexcept` / `std::vector<Shape> output_shapes() const`.

---

## 4. `edgealpr_engine` CLI & Runtime Configuration Contract

- CLI flags:
  - `--config <path>` (required)
  - `--intra-op-threads <N>` (optional, positive integer `>= 1`, default `1`; non-positive exits `1`)
  - `--duration-sec <N>` (optional positive integer)
  - `--fake-latency-ms <N>` (optional non-negative integer, applies to `fake` backend)
- Runtime Config (`backend.type`):
  - `"fake"`: uses `FakeBackend` with `model_package_path` version extraction (`fake://<semver>` or `"0.1.0"`).
  - `"onnxruntime"`: loads & validates `model_package_path` directory (`manifest.json`, every SHA-256, detector + OCR entries for `backend.precision`, charset, ONNX graph I/O shapes/dtypes) and configures `OnnxRuntimeBackend` with `--intra-op-threads`.
  - `"tensorrt"`: rejected at startup (`exit 1` or `2` with diagnostic stating TensorRT is out of scope).
- Exit Codes:
  - `0`: Clean execution and graceful `SIGINT`/duration shutdown with `accounting_ok() && pool_in_use == 0`.
  - `1`: CLI argument error or malformed/invalid `runtime_config.json`.
  - `2`: Startup failure in model package validation (unknown contract major version, missing file, SHA-256 mismatch, invalid charset, ONNX graph I/O mismatch), CPU pinning failure, or sink/pipeline startup failure.

---

## 5. CMake Build Options & Conformance Matrix

- **CMake Cache Options**:
  - `EDGEALPR_ENABLE_ONNXRUNTIME` (`OFF` default): enables `edgealpr_backend_onnxruntime` and registers `OnnxRuntimeBackend` in `test_inference_backend_conformance`.
  - `ONNXRUNTIME_ROOT` (path, optional): path to unpacked Microsoft ORT SDK (`include/` + `lib/`).
  - `EDGEALPR_GOLDEN_FIXTURE_DIR` (path, optional): path to toolkit-generated golden package fixture (`manifest.json`, `*.onnx`, `charset.txt`, `golden/suite.json`, `golden/*.npy`). Also overridable at test runtime via `EDGEALPR_GOLDEN_FIXTURE_DIR` env var.
- **Parameterized Conformance Matrix (`test_inference_backend_conformance`)**:

| Case ID | Description | `FakeBackend` | `OnnxRuntimeBackend` |
| --- | --- | :---: | :---: |
| `CONF-01` | `infer()` before `load()` returns `kNotLoaded` | Yes | Yes |
| `CONF-02` | `load()` with non-existent `model_path` returns `kFileNotFound` | N/A | Yes |
| `CONF-03` | `load()` with tampered `expected_sha256` returns `kChecksumMismatch`, stays unloaded | N/A | Yes |
| `CONF-04` | `load()` with wrong tensor name/shape/dtype vs ONNX graph returns `kShapeMismatch` / `kDTypeMismatch` | N/A | Yes |
| `CONF-05` | `info()`, `input_shape()`, `output_shapes()` after valid `load()` | Yes | Yes |
| `CONF-06` | `infer()` with `nullptr` or mismatched `byte_size` returns `kInvalidArgument` | Yes | Yes |
| `CONF-07` | `infer()` with wrong rank or static dim returns `kShapeMismatch` | Yes | Yes |
| `CONF-08` | `infer()` with wrong `DataType` returns `kDTypeMismatch` | Yes | Yes |
| `CONF-09` | Load golden package (`detector` + `ocr`, `fp32` + `int8`) | N/A | Yes |
| `CONF-10` | Run every `golden/suite.json` case within `atol`/`rtol` and zero `NaN`/`Inf` | N/A | Yes |
| `CONF-11` | 10-call determinism (`memcmp == 0`) | Yes | Yes |
| `CONF-12` | Output buffer lifetime across 100 iterations | Yes | Yes |
| `CONF-13` | 50 warm `infer()` calls with 0 heap allocations | Yes | Yes |
| `CONF-14` | Canned detection sequence & wrap-around | Yes | N/A |
| `CONF-15` | Fault injection & recovery | Yes | N/A |
| `CONF-16` | Combined `FakeBackend` subset parity | Yes | N/A |

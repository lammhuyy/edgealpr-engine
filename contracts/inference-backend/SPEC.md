# Contract B: Inference Backend (`inference-backend`)

- **Version**: `0.1.0` (semver)
- **Owner**: `engine/`
- **Artifacts**: [inference_backend.hpp](inference_backend.hpp), [conformance_tests.md](conformance_tests.md)

## 1. Purpose

Decouples the EdgeALPR C++17 pipeline from concrete inference runtimes (ONNX Runtime on Raspberry Pi 5, TensorRT on NVIDIA RTX 5000, and `FakeBackend` for tests/offline pipeline development). Header consumers must never include ONNX Runtime or TensorRT headers.

## 2. Minimal Interface

Defined in `edgealpr::inference::IInferenceBackend` ([inference_backend.hpp](inference_backend.hpp)):

| Method | Signature | Notes |
| --- | --- | --- |
| `load` | `Status load(const ModelSpec& spec)` | Validates file, SHA-256, I/O shapes/dtypes; preallocates all buffers; builds/loads local TensorRT cache if applicable. |
| `infer` | `Result<TensorViewSet> infer(const TensorView& input)` | Executes synchronous inference on preallocated buffers. |
| `info` | `BackendInfo info() const` | Returns `{backend_name, precision, device}`. |
| `input_shape` | `Shape input_shape() const` | Returns the loaded model's expected input shape (`-1` for dynamic dims). |
| `output_shapes` | `std::vector<Shape> output_shapes() const` | Returns the loaded model's output tensor shapes. |

## 3. Behavioral Guarantees

1. **Single-Thread Affinity**: Each `IInferenceBackend` instance is called by **exactly one thread** at a time. Implementations do not need internal locks or thread-safety.
2. **Buffer Lifetime & Zero-Allocation Hot Path**: Output tensor memory exposed via `TensorViewSet` is **owned by the backend** and remains valid until the next `infer()` call or backend destruction. After `load()` succeeds, `infer()` **must perform zero heap allocations** (and zero dynamic GPU memory allocations) on the hot path.
3. **No-Throw Hot Path**: `infer()` **must never throw** C++ exceptions. Any underlying runtime error or exception must be caught at the backend boundary and returned as a non-OK `Status` inside `Result<TensorViewSet>`.
4. **Determinism**: Given identical input tensor bytes on the same backend instance and hardware, `infer()` must produce identical output tensor bytes across repeated invocations.
5. **Startup Validation**: `load()` must reject missing files, SHA-256 mismatches, unsupported dtypes, and ONNX graph I/O mismatches against `ModelSpec` with a clear `Status` error.
6. **Conformance**: Every production backend (`onnxruntime`, `tensorrt`) must pass the shared conformance test suite in [conformance_tests.md](conformance_tests.md) against the Contract A golden package within the stated tolerances.

## 4. `FakeBackend` (Required Implementation)

`FakeBackend` is a first-class, supported implementation of `IInferenceBackend` (`backend_name = "fake"`, `device = "cpu"`) used for unit/integration tests and for developing or benchmarking the pipeline without trained ONNX models.

- **Configurable Outputs**: Accepts canned, configurable responses (either raw output tensors matching `ModelSpec`, or helper builders producing valid detector bounding-box tensors and OCR CTC logit tensors that decode to caller-specified plate strings). Supports static responses or repeating call-indexed sequences.
- **Fault & Latency Injection**: Optionally returns a configured `Status` error on specified call indices and/or sleeps for a configurable duration to test pipeline timeouts, drop counters, and error handling.
- **Full Contract Compliance**: Must obey all behavioral guarantees above — preallocating its response buffers in `load()`, performing zero heap allocations in `infer()`, keeping returned `TensorViewSet` pointers valid until the next `infer()`, never throwing, and behaving deterministically for a given configured sequence.

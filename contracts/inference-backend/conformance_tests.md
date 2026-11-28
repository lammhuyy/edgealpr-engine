# Inference Backend Conformance Test Suite

- **Contract**: `inference-backend` `0.1.0`
- **Applies to**: Every `IInferenceBackend` implementation (`onnxruntime`, `tensorrt`, `fake`).

All backends must be registered in a single parameterized test harness that executes every test case below.

## 1. Lifecycle & Startup Validation

| ID | Test Case | Expected Behavior |
| --- | --- | --- |
| `CONF-01` | Call `infer()` before `load()` | Returns `StatusCode::kNotLoaded`; does not throw or crash. |
| `CONF-02` | `load()` with non-existent `model_path` | Returns `StatusCode::kFileNotFound` with descriptive message (real backends). |
| `CONF-03` | `load()` with tampered `expected_sha256` | Returns `StatusCode::kChecksumMismatch` and leaves backend unloaded (real backends). |
| `CONF-04` | `load()` with wrong input/output tensor name, shape, or dtype vs ONNX graph | Returns `StatusCode::kShapeMismatch` or `StatusCode::kDTypeMismatch` (real backends). |
| `CONF-05` | Query `info()`, `input_shape()`, `output_shapes()` after valid `load()` | Returns non-empty `backend_name` and `device`, exact `precision`, and shapes matching `ModelSpec`. |

## 2. Input Validation & No-Throw Hot Path

| ID | Test Case | Expected Behavior |
| --- | --- | --- |
| `CONF-06` | `infer()` with `data == nullptr` or mismatched `byte_size` | Returns `StatusCode::kInvalidArgument`; no exception thrown. |
| `CONF-07` | `infer()` with wrong input rank or static dim | Returns `StatusCode::kShapeMismatch`; no exception thrown. |
| `CONF-08` | `infer()` with wrong input `DataType` | Returns `StatusCode::kDTypeMismatch`; no exception thrown. |

## 3. Golden Package Numerical Conformance (Real Backends)

| ID | Test Case | Expected Behavior |
| --- | --- | --- |
| `CONF-09` | Load Contract A Golden Test Package (`detector` and `ocr`, for every precision supported by the backend) | `load()` succeeds for each model. |
| `CONF-10` | Run every case in `golden/suite.json` (`*.npy` input -> `infer()`) | Output tensor count, shapes, and dtypes match expected `.npy` exactly; every element satisfies `|actual - expected| <= atol + rtol * |expected|` using the precision tolerance in `suite.json`; no unexpected `NaN`/`Inf`. |

## 4. Determinism

| ID | Test Case | Expected Behavior |
| --- | --- | --- |
| `CONF-11` | Run `infer()` 10 times consecutively with the same input buffer | All 10 output byte buffers are bit-for-bit identical (`memcmp == 0`). |

## 5. Buffer Lifetime & Zero-Allocation Hot Path

| ID | Test Case | Expected Behavior |
| --- | --- | --- |
| `CONF-12` | Copy output bytes after call `i`, verify buffer contents remain unchanged before call `i + 1`, then invoke call `i + 1` | Output memory remains readable and unaltered until the next `infer()` call; backend does not leak memory across 100 iterations. |
| `CONF-13` | Execute 50 warm `infer()` calls under a global `operator new` / allocation counter | Exactly **0 heap allocations** occur during `infer()`. |

## 6. `FakeBackend` Specific Tests

| ID | Test Case | Expected Behavior |
| --- | --- | --- |
| `CONF-14` | Configure canned detector boxes and OCR plate outputs | `infer()` returns configured tensors deterministically in order and wraps cleanly. |
| `CONF-15` | Configure fault injection on call `k` | Call `k` returns the injected `Status` without throwing; subsequent calls resume normally. |
| `CONF-16` | Run `CONF-01`, `CONF-05`–`CONF-08`, `CONF-11`–`CONF-13` against `FakeBackend` | All pass with zero allocations in `infer()`. |

# Quickstart & Validation Guide: Model Package Loading & ONNX Runtime Backend

**Feature Branch**: `002-model-package-onnx-backend`  
**Date**: 2026-11-29  
**Contracts**: [module-interfaces.md](contracts/module-interfaces.md) | **Data Model**: [data-model.md](data-model.md)

This guide walks through generating the toolkit golden fixture, building `edgealpr-engine` (with and without ONNX Runtime on `x86_64` and `aarch64`), running unit and conformance tests, and verifying startup tamper rejection and Pi 5 execution.

---

## 1. Prerequisites

- **Core build (`FakeBackend` + `model_package` + `vision`)**:
  - CMake `>= 3.20`, C++17 compiler (`g++` or `clang++`), `nlohmann-json3-dev`, GoogleTest (or `EDGEALPR_ALLOW_FETCHCONTENT=ON`).
- **ONNX Runtime backend (`EDGEALPR_ENABLE_ONNXRUNTIME=ON`)**:
  - Either `libonnxruntime-dev` matching installed `libonnxruntime` (e.g., `1.23.2` on Ubuntu) **or** the official Microsoft ONNX Runtime C++ SDK tarball unpacked to `ONNXRUNTIME_ROOT`:
    - `x86_64`: `onnxruntime-linux-x64-<ver>.tgz`
    - Raspberry Pi 5 (`aarch64`): `onnxruntime-linux-aarch64-<ver>.tgz`
- **Cross-compilation (`aarch64` from `x86_64`)**:
  - `g++-aarch64-linux-gnu` plus an unpacked `onnxruntime-linux-aarch64-<ver>` directory passed via `-DONNXRUNTIME_ROOT=...`.
- **Golden fixture generator**:
  - `edgealpr-export` installed in `../toolkit/.venv`.

---

## 2. Generate the Golden Package Fixture

Generate the Contract A + Contract B golden test package (FP32 + INT8 QDQ toy detector & OCR models, `charset.txt`, `manifest.json`, and `golden/suite.json` + `.npy` files) using the toolkit:

```bash
cd /home/fablabnnlh/edgealpr-engine/toolkit
.venv/bin/edgealpr-export golden --out /tmp/edgealpr-golden-pkg --include-int8
```

Verify the generated fixture contains `manifest.json`, `detector.onnx`, `detector.int8.onnx`, `ocr.onnx`, `ocr.int8.onnx`, `charset.txt`, and `golden/suite.json`.

---

## 3. Configure & Build

### A. Core + FakeBackend (ONNX Runtime Disabled — Principle IX Gate)

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset debug
cmake --build --preset debug -j
ctest --preset debug --output-on-failure
```

### B. x86_64 with ONNX Runtime Enabled

Using `ONNXRUNTIME_ROOT` (or system `libonnxruntime-dev`):

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset debug-ort \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime-linux-x64 \
  -DEDGEALPR_GOLDEN_FIXTURE_DIR=/tmp/edgealpr-golden-pkg
cmake --build --preset debug-ort -j
```

### C. ARM64 (`aarch64`) Cross-Compile for Raspberry Pi 5

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
cmake --preset aarch64-cross-ort \
  -DONNXRUNTIME_ROOT=/opt/onnxruntime-linux-aarch64
cmake --build --preset aarch64-cross-ort -j
```

*(For native build on Raspberry Pi 5, run the `debug-ort` or `release-ort` preset directly with `ONNXRUNTIME_ROOT` set to the `aarch64` ORT SDK and `EDGEALPR_GOLDEN_FIXTURE_DIR` pointing to the copied golden fixture.)*

---

## 4. Run Validation Suites

### 1. Unit Tests (SHA-256, Manifest/Package Loader, Vision Pre/Postprocessing)

```bash
cd /home/fablabnnlh/edgealpr-engine/engine
ctest --preset debug-ort -R "Sha256|ModelPackage|Preprocess|DetectorPostprocess|OcrPostprocess" --output-on-failure
```

Expected: All unit tests pass, including NIST SHA-256 vectors, Contract A negative manifest/checksum/shape/charset tests, all preprocessing policies (`letterbox`/`stretch`, `RGB`/`BGR`, `NCHW`/`NHWC`, `mean/std` & `scale`), detector NMS/inverse-box math, and OCR CTC greedy decoding.

### 2. Shared Backend Conformance Suite (`FakeBackend` + `OnnxRuntimeBackend`)

```bash
EDGEALPR_GOLDEN_FIXTURE_DIR=/tmp/edgealpr-golden-pkg \
  ./build/debug-ort/tests/test_inference_backend_conformance
```

Expected:
- `FakeBackendConformance/*` (`CONF-01`, `CONF-05`–`CONF-08`, `CONF-11`–`CONF-13`) and `FakeBackendSpecificTest/*` (`CONF-14`–`CONF-15`) pass.
- `OnnxRuntimeBackendConformance/*` (`CONF-01`–`CONF-13`) passes, including:
  - Golden FP32 and INT8 detector + OCR inference matching reference `.npy` shapes, dtypes, and `atol`/`rtol` tolerances with zero `NaN`/`Inf`.
  - 10-call determinism (`memcmp == 0`), 100-call buffer lifetime, and **0 heap allocations** across 50 warm `infer()` calls (`CONF-13`).

### 3. Sanitizers & Valgrind (`memcheck`)

```bash
cmake --preset asan-ubsan-ort -DONNXRUNTIME_ROOT=/opt/onnxruntime-linux-x64 -DEDGEALPR_GOLDEN_FIXTURE_DIR=/tmp/edgealpr-golden-pkg
cmake --build --preset asan-ubsan-ort -j
ctest --preset asan-ubsan-ort --output-on-failure

cmake --preset release-ort -DONNXRUNTIME_ROOT=/opt/onnxruntime-linux-x64 -DEDGEALPR_GOLDEN_FIXTURE_DIR=/tmp/edgealpr-golden-pkg
cmake --build --preset release-ort -j
EDGEALPR_GOLDEN_FIXTURE_DIR=/tmp/edgealpr-golden-pkg \
  valgrind --leak-check=full --error-exitcode=1 \
  ./build/release-ort/tests/test_inference_backend_conformance
```

### 4. End-to-End Tampering & Thread-Count CLI Checks (x86 & Raspberry Pi 5)

Run `edgealpr_engine` against a copy of `/tmp/edgealpr-golden-pkg` with `backend.type: "onnxruntime"`:

1. **Valid run with configurable intra-op threads** (e.g., `--intra-op-threads 4` on Raspberry Pi 5):
   - Exits `0` cleanly after `--duration-sec 5` or `SIGINT`, printing shutdown metrics with `produced == processed + dropped` and `pool_in_use == 0`.
2. **Invalid thread count**: `--intra-op-threads 0` exits non-zero (`1`) with diagnostic.
3. **Model byte tampering**: Flip 1 byte in `detector.onnx` -> startup aborts immediately (exit `2`) with `Checksum mismatch` naming `detector.onnx`.
4. **Manifest tampering**: Change `contract_version` to `"1.0.0"`, or alter `input.shape` / `dtype` / `tensor_name` -> startup aborts immediately (exit `2`) with a specific diagnostic before launching pipeline threads.

# Phase 1 Quickstart & Validation Guide: Engine Pipeline Skeleton

**Feature**: `001-engine-pipeline-skeleton`  
**Date**: 2026-11-29  
**Contracts**: [engine-cli-and-runtime.md](contracts/engine-cli-and-runtime.md) | **Data Model**: [data-model.md](data-model.md)

This guide defines the runnable build, test, sanitizer, Valgrind, and 60-second soak validation scenarios that prove the engine skeleton meets all specification success criteria (`SC-001`–`SC-007`).

---

## 1. Prerequisites

- Linux host (x86_64 or aarch64) with `g++` >= 11 (or `clang++` >= 14), `cmake` >= 3.20, `make` or `ninja`, and `valgrind`.
- Optional system packages (otherwise resolved via CMake `FetchContent` when online): `nlohmann-json3-dev`, `libgtest-dev`, `clang-tidy`.
- All commands below are run from `engine/`.

---

## 2. Build & Test Across CMake Presets

### 2.1 Debug Build & Full Test Suite (Unit + Conformance + Integration)

```bash
cmake --preset debug
cmake --build --preset debug -j
ctest --preset debug --output-on-failure
```

**Expected outcome**: Zero compiler warnings (`-Wall -Wextra -Werror`) and 100% of GoogleTest unit, `FakeBackend` conformance (`CONF-01`, `CONF-05`–`CONF-08`, `CONF-11`–`CONF-16`), saturation, hot-path zero-allocation, affinity pinning, and graceful-shutdown tests pass.

### 2.2 ASan + UBSan Preset

```bash
cmake --preset asan-ubsan
cmake --build --preset asan-ubsan -j
ctest --preset asan-ubsan --output-on-failure
```

**Expected outcome**: All tests pass with 0 AddressSanitizer and 0 UndefinedBehaviorSanitizer findings (no memory leaks, no out-of-bounds access, no UB).

### 2.3 TSan Preset

```bash
cmake --preset tsan
cmake --build --preset tsan -j
ctest --preset tsan --output-on-failure
```

**Expected outcome**: All tests (including multi-threaded saturation and `SIGINT` shutdown tests) pass with 0 ThreadSanitizer data-race or lock-order warnings.

### 2.4 Release (RelWithDebInfo) Preset for Valgrind

```bash
cmake --preset release
cmake --build --preset release -j
ctest --preset release --output-on-failure
```

### 2.5 Static Analysis (`clang-tidy`) & `aarch64` Cross-Compilation

```bash
# Static analysis (when clang-tidy is installed; uses compile_commands.json from debug preset)
clang-tidy -p build/debug src/core/*.cpp src/backends/*.cpp src/io/*.cpp src/main.cpp

# ARM64 (Raspberry Pi 5) cross-compilation check (when aarch64-linux-gnu-g++ is installed)
cmake --preset aarch64-cross
cmake --build --preset aarch64-cross -j
```

---

## 3. End-to-End Validation Scenarios

### Scenario A: 60-Second 30 FPS Soak Run with `SIGINT` (`SC-001`, `SC-002`, `SC-007`)

Create or use the provided sample skeleton config (e.g., `configs/skeleton_30fps.json` with `source: "synthetic"`, `fps: 30.0`, `backend.type: "fake"`, `logging.path: "stdout"`, and valid host CPU core IDs):

```bash
# Run for 60 seconds and terminate via SIGINT (using timeout -s INT)
timeout -s INT 60s ./build/release/edgealpr_engine --config configs/skeleton_30fps.json \
  > /tmp/edgealpr_out.jsonl 2> /tmp/edgealpr_metrics.txt
```

**Verify**:
1. Process exits cleanly with status `0` within 5 seconds of `SIGINT`.
2. `/tmp/edgealpr_metrics.txt` shows:
   - `produced` ≈ `1800`
   - `accounting_ok: true (produced == processed + dropped_total)`
   - `in_use_at_shutdown: 0`
   - Valid `p50`, `p95`, `p99` for `stage1_capture`, `stage2_inference`, `stage3_output`, and `end_to_end`, plus `q1` and `q2` depths.
3. Every line in `/tmp/edgealpr_out.jsonl` parses as valid compact JSON matching `../contracts/external-outputs/log_record.schema.json`.

### Scenario B: 60-Second Run Under ASan/UBSan and TSan (`SC-003`)

```bash
timeout -s INT 60s ./build/asan-ubsan/edgealpr_engine --config configs/skeleton_30fps.json > /dev/null
timeout -s INT 60s ./build/tsan/edgealpr_engine --config configs/skeleton_30fps.json > /dev/null
```

**Expected outcome**: Zero sanitizer diagnostics, `accounting_ok: true`, exit code `0`.

### Scenario C: Valgrind Leak Check (`SC-003`)

```bash
timeout -s INT 60s valgrind --leak-check=full --show-leak-kinds=all --errors-for-leak-kinds=all \
  --error-exitcode=99 ./build/release/edgealpr_engine --config configs/skeleton_30fps.json > /dev/null
```

**Expected outcome**: `definitely lost: 0 bytes`, `indirectly lost: 0 bytes`, `possibly lost: 0 bytes`, `still reachable: 0 bytes`, `ERROR SUMMARY: 0 errors`, exit code `0`.

### Scenario D: Downstream Saturation / Drop-Oldest Backpressure (`SC-004`)

```bash
timeout -s INT 10s ./build/release/edgealpr_engine \
  --config configs/skeleton_30fps.json --fake-latency-ms 80 > /dev/null
```

**Expected outcome**:
- `produced` ≈ `300` (Stage 1 maintained 30 fps without blocking).
- `q1_cap_to_infer` `dropped > 0` and `depth_peak <= capacity`.
- `accounting_ok: true (produced == processed + dropped_total)`.
- `in_use_at_shutdown: 0`.

### Scenario E: Fail-Loud Startup Validation (`SC-006`)

Run with:
1. Malformed JSON -> non-zero exit (`1`) + clear diagnostic.
2. `"contract_version": "1.0.0"` -> non-zero exit (`1`) + major version mismatch diagnostic.
3. Disallowed host CPU core ID (e.g., `999`) -> non-zero exit (`2`) + core affinity diagnostic; negative core ID (e.g., `-1`) -> non-zero exit (`1`) + schema validation diagnostic.
4. Undersized `buffer_pool_size` (e.g., `2` when `q1 + q2 + 3 > 2`) -> non-zero exit (`1`) + pool sizing diagnostic.

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

PRESET="${1:-debug-ort}"

ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-/home/fablabnnlh/edgealpr-engine/.sdk/onnxruntime-x64}"
EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR:-/home/fablabnnlh/edgealpr-engine/.sdk/golden-pkg}"

export EDGEALPR_GOLDEN_FIXTURE_DIR
export LD_LIBRARY_PATH="${ONNXRUNTIME_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"

cd "${ENGINE_DIR}"

cmake --preset "${PRESET}" \
  -DONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT}" \
  -DEDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}"

cmake --build --preset "${PRESET}" -j

ctest --preset "${PRESET}" --output-on-failure

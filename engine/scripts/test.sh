#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${ENGINE_DIR}/.." && pwd)"

PRESET="${1:-debug-ort}"

HOST_ARCH="$(uname -m)"
case "${HOST_ARCH}" in
  aarch64|arm64)
    DEFAULT_ORT_ROOT="${REPO_ROOT}/.sdk/onnxruntime-aarch64"
    ;;
  *)
    DEFAULT_ORT_ROOT="${REPO_ROOT}/.sdk/onnxruntime-x64"
    ;;
esac

ONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT:-${DEFAULT_ORT_ROOT}}"
EDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR:-${REPO_ROOT}/.sdk/golden-pkg}"

export EDGEALPR_GOLDEN_FIXTURE_DIR
if [[ -d "${ONNXRUNTIME_ROOT}/lib" ]]; then
  export LD_LIBRARY_PATH="${ONNXRUNTIME_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

EXTRA_CMAKE_ARGS=()
case "${PRESET}" in
  *trt*)
    DEFAULT_TRT_ROOT="${REPO_ROOT}/.sdk/tensorrt-x64"
    TENSORRT_ROOT="${TENSORRT_ROOT:-${DEFAULT_TRT_ROOT}}"
    if [[ -d "${TENSORRT_ROOT}" ]]; then
      EXTRA_CMAKE_ARGS+=(-DTENSORRT_ROOT="${TENSORRT_ROOT}")
      for _trt_lib in "${TENSORRT_ROOT}/lib" "${TENSORRT_ROOT}/lib64" "${TENSORRT_ROOT}/targets/x86_64-linux/lib"; do
        if [[ -d "${_trt_lib}" ]]; then
          export LD_LIBRARY_PATH="${_trt_lib}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
        fi
      done
    fi
    ;;
esac

cd "${ENGINE_DIR}"

cmake --preset "${PRESET}" \
  -U ONNXRUNTIME_INCLUDE_DIR \
  -U ONNXRUNTIME_LIBRARY \
  -DONNXRUNTIME_ROOT="${ONNXRUNTIME_ROOT}" \
  -DEDGEALPR_GOLDEN_FIXTURE_DIR="${EDGEALPR_GOLDEN_FIXTURE_DIR}" \
  ${EXTRA_CMAKE_ARGS[@]+"${EXTRA_CMAKE_ARGS[@]}"}

cmake --build --preset "${PRESET}" -j

ctest --preset "${PRESET}" --output-on-failure

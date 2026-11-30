#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ORT_VERSION="1.23.2"
TARGET_ARCH="all"
DEST_DIR="${REPO_ROOT}/.sdk"
SKIP_APT=0
SKIP_GOLDEN=0
FORCE=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Provision host cross-compile/QEMU tools, ONNX Runtime C++ SDKs (x64 / aarch64),
and the Contract A golden test package fixture under a gitignored directory.

Options:
  --version <ver>   ONNX Runtime release version (default: ${ORT_VERSION})
  --arch <arch>     Target SDK architecture: x64, aarch64, or all (default: ${TARGET_ARCH})
  --dest <dir>      Destination directory for SDKs and fixtures (default: ${DEST_DIR})
  --skip-apt        Skip installing host apt packages (curl, tar, cmake, qemu-user, cross g++, etc.)
  --skip-golden     Skip generating the golden package fixture via toolkit
  --force           Re-download and overwrite existing SDK/fixture directories
  -h, --help        Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      [[ $# -ge 2 ]] || { echo "Error: --version requires a value" >&2; exit 1; }
      ORT_VERSION="$2"
      shift 2
      ;;
    --arch)
      [[ $# -ge 2 ]] || { echo "Error: --arch requires a value" >&2; exit 1; }
      TARGET_ARCH="$2"
      shift 2
      ;;
    --dest)
      [[ $# -ge 2 ]] || { echo "Error: --dest requires a value" >&2; exit 1; }
      DEST_DIR="$2"
      shift 2
      ;;
    --skip-apt)
      SKIP_APT=1
      shift
      ;;
    --skip-golden)
      SKIP_GOLDEN=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "Error: unknown option '$1'" >&2
      usage >&2
      exit 1
      ;;
  esac
done

case "${TARGET_ARCH}" in
  x64|aarch64|all) ;;
  *)
    echo "Error: --arch must be one of: x64, aarch64, all (got '${TARGET_ARCH}')" >&2
    exit 1
    ;;
esac

if [[ ! "${ORT_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Error: --version must be a semver like 1.23.2 (got '${ORT_VERSION}')" >&2
  exit 1
fi

run_as_root() {
  if [[ "${EUID}" -eq 0 ]]; then
    "$@"
  elif command -v sudo >/dev/null 2>&1; then
    sudo "$@"
  else
    echo "Error: root privileges required to run '$*' (sudo not found)" >&2
    exit 1
  fi
}

install_host_deps() {
  local missing_pkgs=()

  command -v curl >/dev/null 2>&1 || missing_pkgs+=(curl)
  command -v tar >/dev/null 2>&1 || missing_pkgs+=(tar)
  command -v cmake >/dev/null 2>&1 || missing_pkgs+=(cmake)
  command -v aarch64-linux-gnu-g++ >/dev/null 2>&1 || missing_pkgs+=(g++-aarch64-linux-gnu)

  if ! command -v qemu-aarch64 >/dev/null 2>&1 && ! command -v qemu-aarch64-static >/dev/null 2>&1; then
    missing_pkgs+=(qemu-user)
  fi

  if ! dpkg -s nlohmann-json3-dev >/dev/null 2>&1; then
    missing_pkgs+=(nlohmann-json3-dev)
  fi
  if ! dpkg -s libgtest-dev >/dev/null 2>&1; then
    missing_pkgs+=(libgtest-dev)
  fi

  if [[ "${#missing_pkgs[@]}" -eq 0 ]]; then
    echo "[apt] All required host dependencies are already installed."
    return 0
  fi

  if ! command -v apt-get >/dev/null 2>&1; then
    echo "Error: apt-get not found; please install manually: ${missing_pkgs[*]}" >&2
    exit 1
  fi

  echo "[apt] Installing missing host packages: ${missing_pkgs[*]}"
  run_as_root apt-get update
  run_as_root apt-get install -y "${missing_pkgs[@]}"
}

STAGE_DIR=""
cleanup() {
  if [[ -n "${STAGE_DIR}" && -d "${STAGE_DIR}" ]]; then
    rm -rf "${STAGE_DIR}"
  fi
}
trap cleanup EXIT

download_ort_sdk() {
  local arch="$1"
  local pkg_name="onnxruntime-linux-${arch}-${ORT_VERSION}"
  local target_dir="${DEST_DIR}/${pkg_name}"
  local symlink_path="${DEST_DIR}/onnxruntime-${arch}"
  local url="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/${pkg_name}.tgz"

  if [[ "${FORCE}" -eq 0 && -f "${target_dir}/include/onnxruntime_cxx_api.h" && -e "${target_dir}/lib/libonnxruntime.so" ]]; then
    echo "[ort:${arch}] Already provisioned at ${target_dir} (use --force to re-download)."
  else
    command -v curl >/dev/null 2>&1 || { echo "Error: curl is required" >&2; exit 1; }
    command -v tar >/dev/null 2>&1 || { echo "Error: tar is required" >&2; exit 1; }

    STAGE_DIR="$(mktemp -d "${DEST_DIR}/.tmp-ort-${arch}-XXXXXX")"
    local tarball="${STAGE_DIR}/${pkg_name}.tgz"

    echo "[ort:${arch}] Downloading ${url} ..."
    curl -fL --retry 3 --retry-delay 2 -o "${tarball}" "${url}"

    rm -rf "${target_dir}"
    echo "[ort:${arch}] Extracting into ${DEST_DIR} ..."
    tar -xzf "${tarball}" -C "${DEST_DIR}"
    rm -rf "${STAGE_DIR}"
    STAGE_DIR=""

    if [[ ! -f "${target_dir}/include/onnxruntime_cxx_api.h" || ! -e "${target_dir}/lib/libonnxruntime.so" ]]; then
      echo "Error: unpacked SDK at ${target_dir} is missing onnxruntime_cxx_api.h or libonnxruntime.so" >&2
      exit 1
    fi
  fi

  ln -sfn "${pkg_name}" "${symlink_path}"
  echo "[ort:${arch}] Ready: ${target_dir} (symlink: ${symlink_path})"
}

generate_golden_fixture() {
  local export_bin="${REPO_ROOT}/toolkit/.venv/bin/edgealpr-export"
  local golden_dir="${DEST_DIR}/golden-pkg"

  if [[ ! -x "${export_bin}" ]]; then
    echo "[golden] Skipping golden fixture (${export_bin} not found)."
    return 0
  fi

  if [[ "${FORCE}" -eq 0 && -f "${golden_dir}/manifest.json" && -f "${golden_dir}/golden/suite.json" ]]; then
    echo "[golden] Already present at ${golden_dir} (use --force to regenerate)."
    return 0
  fi

  rm -rf "${golden_dir}"
  echo "[golden] Generating Contract A golden fixture at ${golden_dir} ..."
  "${export_bin}" golden --out "${golden_dir}" --include-int8
}

if [[ "${SKIP_APT}" -eq 0 ]]; then
  install_host_deps
else
  echo "[apt] Skipped (--skip-apt)."
fi

mkdir -p "${DEST_DIR}"

if [[ "${TARGET_ARCH}" == "x64" || "${TARGET_ARCH}" == "all" ]]; then
  download_ort_sdk "x64"
fi
if [[ "${TARGET_ARCH}" == "aarch64" || "${TARGET_ARCH}" == "all" ]]; then
  download_ort_sdk "aarch64"
fi

if [[ "${SKIP_GOLDEN}" -eq 0 ]]; then
  generate_golden_fixture
else
  echo "[golden] Skipped (--skip-golden)."
fi

QEMU_BIN="$(command -v qemu-aarch64 || command -v qemu-aarch64-static || true)"

cat <<EOF

Setup complete.

SDK & Fixture Paths:
  ONNXRUNTIME_ROOT (x64):     ${DEST_DIR}/onnxruntime-x64
  ONNXRUNTIME_ROOT (aarch64): ${DEST_DIR}/onnxruntime-aarch64
  EDGEALPR_GOLDEN_FIXTURE:    ${DEST_DIR}/golden-pkg

Next commands:
  # 1. Native x86_64 debug-ort build & tests
  cd "${REPO_ROOT}/engine"
  cmake --preset debug-ort \\
    -DONNXRUNTIME_ROOT="${DEST_DIR}/onnxruntime-x64" \\
    -DEDGEALPR_GOLDEN_FIXTURE_DIR="${DEST_DIR}/golden-pkg"
  cmake --build --preset debug-ort -j
  EDGEALPR_GOLDEN_FIXTURE_DIR="${DEST_DIR}/golden-pkg" ctest --preset debug-ort --output-on-failure

  # 2. Cross-compile aarch64 + ONNX Runtime (Raspberry Pi 5)
  cmake --preset aarch64-cross-ort \\
    -DONNXRUNTIME_ROOT="${DEST_DIR}/onnxruntime-aarch64"
  cmake --build --preset aarch64-cross-ort -j
EOF

if [[ -n "${QEMU_BIN}" ]]; then
  cat <<EOF

  # 3. Run aarch64 binary under QEMU user-mode
  LD_LIBRARY_PATH="${DEST_DIR}/onnxruntime-aarch64/lib" \\
    ${QEMU_BIN} -L /usr/aarch64-linux-gnu \\
    ./build/aarch64-cross-ort/edgealpr_engine --help
EOF
fi

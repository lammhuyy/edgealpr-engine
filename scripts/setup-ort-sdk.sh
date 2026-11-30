#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ORT_VERSION="1.23.2"
ORT_SOURCE="nuget"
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
  --version <ver>   ONNX Runtime release: latest, <major>.<minor>.x (e.g. 1.23.x),
                    or exact <major>.<minor>.<patch> (default: ${ORT_VERSION})
  --source <src>    SDK download source: nuget or github (default: ${ORT_SOURCE})
  --arch <arch>     Target SDK architecture: x64, aarch64, or all (default: ${TARGET_ARCH})
  --dest <dir>      Destination directory for SDKs and fixtures (default: ${DEST_DIR})
  --skip-apt        Skip installing host apt packages (curl, tar, cmake, python3, qemu-user, cross g++, etc.)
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
    --source)
      [[ $# -ge 2 ]] || { echo "Error: --source requires a value" >&2; exit 1; }
      ORT_SOURCE="$2"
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

case "${ORT_SOURCE}" in
  nuget|github) ;;
  *)
    echo "Error: --source must be one of: nuget, github (got '${ORT_SOURCE}')" >&2
    exit 1
    ;;
esac

if [[ "${ORT_VERSION}" != "latest" && \
      ! "${ORT_VERSION}" =~ ^[0-9]+\.[0-9]+\.x$ && \
      ! "${ORT_VERSION}" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Error: --version must be 'latest', '<major>.<minor>.x' (e.g. 1.23.x), or '<major>.<minor>.<patch>' (got '${ORT_VERSION}')" >&2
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
  command -v python3 >/dev/null 2>&1 || missing_pkgs+=(python3)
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

sdk_is_present() {
  local dir="$1"
  [[ -f "${dir}/include/onnxruntime_cxx_api.h" && -e "${dir}/lib/libonnxruntime.so" ]]
}

ensure_soname_symlink() {
  local arch="$1"
  local lib_dir="$2"
  local so_path="${lib_dir}/libonnxruntime.so"
  [[ -f "${so_path}" ]] || return 0

  local readelf_bin=""
  if [[ "${arch}" == "aarch64" ]] && command -v aarch64-linux-gnu-readelf >/dev/null 2>&1; then
    readelf_bin="aarch64-linux-gnu-readelf"
  elif command -v readelf >/dev/null 2>&1; then
    readelf_bin="readelf"
  fi
  [[ -n "${readelf_bin}" ]] || return 0

  local soname=""
  soname="$("${readelf_bin}" -d "${so_path}" 2>/dev/null | sed -n 's/.*(SONAME).*Library soname: \[\(.*\)\].*/\1/p' | head -n 1 || true)"
  if [[ -n "${soname}" && "${soname}" != "libonnxruntime.so" && ! -e "${lib_dir}/${soname}" ]]; then
    ln -sfn "libonnxruntime.so" "${lib_dir}/${soname}"
  fi
}

# Reads NuGet flat-container index.json on stdin and prints highest matching stable semver.
resolve_nuget_version_from_json() {
  local req_ver="$1"
  python3 - "$req_ver" <<'PY'
import json
import re
import sys

req_ver = sys.argv[1]
try:
    payload = json.load(sys.stdin)
except Exception as exc:
    sys.stderr.write(f"Error: failed to parse NuGet index.json: {exc}\n")
    sys.exit(2)

versions = payload.get("versions", []) if isinstance(payload, dict) else []

if req_ver == "latest":
    ver_re = re.compile(r"^(\d+)\.(\d+)\.(\d+)$")
elif req_ver.endswith(".x"):
    major_minor = re.escape(req_ver[:-2])
    ver_re = re.compile(rf"^({major_minor.split(chr(92) + '.')[0]})\.({major_minor.split(chr(92) + '.')[1]})\.(\d+)$")
else:
    parts = req_ver.split(".")
    ver_re = re.compile(rf"^({re.escape(parts[0])})\.({re.escape(parts[1])})\.({re.escape(parts[2])})$")

candidates = []
for v in versions:
    if not isinstance(v, str):
        continue
    m = ver_re.match(v)
    if m:
        candidates.append(((int(m.group(1)), int(m.group(2)), int(m.group(3))), v))

if not candidates:
    sys.stderr.write(
        f"Error: no stable Microsoft.ML.OnnxRuntime NuGet version found matching '{req_ver}'.\n"
    )
    sys.exit(3)

candidates.sort(key=lambda item: item[0])
print(candidates[-1][1])
PY
}

# Unpacks headers and native libraries for one arch from a Microsoft.ML.OnnxRuntime .nupkg
extract_nupkg_arch() {
  local nupkg_path="$1"
  local arch="$2"
  local out_dir="$3"
  local rid="linux-x64"
  if [[ "${arch}" == "aarch64" ]]; then
    rid="linux-arm64"
  fi

  python3 - "$nupkg_path" "$rid" "$out_dir" <<'PY'
import os
import pathlib
import stat
import sys
import zipfile

nupkg_path = sys.argv[1]
rid = sys.argv[2]
out_dir = pathlib.Path(sys.argv[3]).resolve()

inc_prefix = "build/native/include/"
lib_prefix = f"runtimes/{rid}/native/"

inc_count = 0
lib_count = 0

with zipfile.ZipFile(nupkg_path, "r") as zf:
    for info in zf.infolist():
        if info.is_dir():
            continue
        name = info.filename.replace("\\", "/")
        lower = name.lower()

        if lower.startswith(inc_prefix):
            rel = name[len(inc_prefix):]
            dest_sub = "include"
        elif lower.startswith(lib_prefix):
            rel = name[len(lib_prefix):]
            dest_sub = "lib"
        else:
            continue

        if not rel or rel.startswith("/") or ".." in pathlib.PurePosixPath(rel).parts:
            sys.stderr.write(f"Error: unsafe archive entry path '{name}'\n")
            sys.exit(2)

        target = (out_dir / dest_sub / rel).resolve()
        if not str(target).startswith(str(out_dir) + os.sep):
            sys.stderr.write(f"Error: archive entry escapes target directory: '{name}'\n")
            sys.exit(2)

        target.parent.mkdir(parents=True, exist_ok=True)
        with zf.open(info, "r") as src, open(target, "wb") as dst:
            dst.write(src.read())

        if dest_sub == "lib":
            lib_count += 1
            if ".so" in target.name:
                target.chmod(0o755)
        else:
            inc_count += 1

if inc_count == 0 or lib_count == 0:
    sys.stderr.write(
        f"Error: nupkg missing expected contents for {rid} "
        f"(headers={inc_count}, libs={lib_count}).\n"
    )
    sys.exit(3)
PY
}

# Reads GitHub Releases JSON (array for list, or single object for tag lookup) on stdin
# and prints: "<resolved_version>\t<x64_url>\t<aarch64_url>"
resolve_ort_assets_from_json() {
  local req_ver="$1"
  local req_arch="$2"
  python3 - "$req_ver" "$req_arch" <<'PY'
import json
import re
import sys

req_ver = sys.argv[1]
req_arch = sys.argv[2]
needed_arches = ["x64", "aarch64"] if req_arch == "all" else [req_arch]

try:
    payload = json.load(sys.stdin)
except Exception as exc:
    sys.stderr.write(f"Error: failed to parse GitHub Releases API JSON: {exc}\n")
    sys.exit(2)

releases = payload if isinstance(payload, list) else [payload]

if req_ver == "latest":
    tag_re = re.compile(r"^v(\d+\.\d+\.\d+)$")
elif req_ver.endswith(".x"):
    major_minor = re.escape(req_ver[:-2])
    tag_re = re.compile(rf"^v({major_minor}\.\d+)$")
else:
    tag_re = re.compile(rf"^v({re.escape(req_ver)})$")

matched_tag_without_assets = False

for rel in releases:
    if not isinstance(rel, dict):
        continue
    if rel.get("draft") or rel.get("prerelease"):
        continue
    tag = rel.get("tag_name") or ""
    m = tag_re.match(tag)
    if not m:
        continue
    ver = m.group(1)
    assets = {
        a.get("name"): a.get("browser_download_url")
        for a in rel.get("assets", [])
        if isinstance(a, dict) and a.get("name") and a.get("browser_download_url")
    }
    urls = {}
    ok = True
    for arch in needed_arches:
        expected_name = f"onnxruntime-linux-{arch}-{ver}.tgz"
        if expected_name not in assets:
            ok = False
            break
        urls[arch] = assets[expected_name]
    if ok:
        print(f"{ver}\t{urls.get('x64', '')}\t{urls.get('aarch64', '')}")
        sys.exit(0)
    matched_tag_without_assets = True

if matched_tag_without_assets:
    sys.stderr.write(
        f"Error: ONNX Runtime release v{req_ver} exists on GitHub, but does not publish "
        f"onnxruntime-linux-({'|'.join(needed_arches)})-{req_ver}.tgz assets.\n"
        f"Try '--source nuget' (default) or another version.\n"
    )
    sys.exit(3)

sys.stderr.write(
    f"Error: no matching ONNX Runtime release with Linux {req_arch} .tgz assets found for '{req_ver}'.\n"
)
sys.exit(4)
PY
}

RESOLVED_VERSION=""
URL_X64=""
URL_AARCH64=""

provision_from_nuget() {
  command -v curl >/dev/null 2>&1 || { echo "Error: curl is required" >&2; exit 1; }
  command -v python3 >/dev/null 2>&1 || { echo "Error: python3 is required" >&2; exit 1; }

  if [[ "${ORT_VERSION}" == "latest" || "${ORT_VERSION}" =~ ^[0-9]+\.[0-9]+\.x$ ]]; then
    local index_url="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/index.json"
    echo "[nuget] Querying NuGet package index for version '${ORT_VERSION}' ..."
    local index_json=""
    index_json="$(curl -fsSL --retry 3 --retry-delay 2 "${index_url}")"
    RESOLVED_VERSION="$(printf '%s' "${index_json}" | resolve_nuget_version_from_json "${ORT_VERSION}")"
  else
    RESOLVED_VERSION="${ORT_VERSION}"
  fi
  echo "[nuget] Using Microsoft.ML.OnnxRuntime version: ${RESOLVED_VERSION}"

  local arches=()
  if [[ "${TARGET_ARCH}" == "x64" || "${TARGET_ARCH}" == "all" ]]; then
    arches+=(x64)
  fi
  if [[ "${TARGET_ARCH}" == "aarch64" || "${TARGET_ARCH}" == "all" ]]; then
    arches+=(aarch64)
  fi

  local need_download=0
  for arch in "${arches[@]}"; do
    local target_dir="${DEST_DIR}/onnxruntime-linux-${arch}-${RESOLVED_VERSION}"
    if [[ "${FORCE}" -eq 1 ]] || ! sdk_is_present "${target_dir}"; then
      need_download=1
      break
    fi
  done

  if [[ "${need_download}" -eq 1 ]]; then
    local lower_ver="${RESOLVED_VERSION,,}"
    local nupkg_url="https://api.nuget.org/v3-flatcontainer/microsoft.ml.onnxruntime/${lower_ver}/microsoft.ml.onnxruntime.${lower_ver}.nupkg"
    STAGE_DIR="$(mktemp -d "${DEST_DIR}/.tmp-ort-nuget-XXXXXX")"
    local nupkg_file="${STAGE_DIR}/microsoft.ml.onnxruntime.${lower_ver}.nupkg"

    echo "[nuget] Downloading ${nupkg_url} ..."
    curl -fL --retry 3 --retry-delay 2 -o "${nupkg_file}" "${nupkg_url}"

    for arch in "${arches[@]}"; do
      local pkg_name="onnxruntime-linux-${arch}-${RESOLVED_VERSION}"
      local target_dir="${DEST_DIR}/${pkg_name}"
      if [[ "${FORCE}" -eq 0 ]] && sdk_is_present "${target_dir}"; then
        echo "[ort:${arch}] Already provisioned at ${target_dir} (use --force to overwrite)."
        continue
      fi
      rm -rf "${target_dir}"
      mkdir -p "${target_dir}"
      echo "[ort:${arch}] Extracting headers and native libs into ${target_dir} ..."
      extract_nupkg_arch "${nupkg_file}" "${arch}" "${target_dir}"
      ensure_soname_symlink "${arch}" "${target_dir}/lib"
      if ! sdk_is_present "${target_dir}"; then
        echo "Error: unpacked SDK at ${target_dir} is missing onnxruntime_cxx_api.h or libonnxruntime.so" >&2
        exit 1
      fi
    done

    rm -rf "${STAGE_DIR}"
    STAGE_DIR=""
  else
    echo "[nuget] Requested SDKs already provisioned (use --force to re-download)."
  fi

  for arch in "${arches[@]}"; do
    local pkg_name="onnxruntime-linux-${arch}-${RESOLVED_VERSION}"
    local target_dir="${DEST_DIR}/${pkg_name}"
    local symlink_path="${DEST_DIR}/onnxruntime-${arch}"
    ln -sfn "${pkg_name}" "${symlink_path}"
    echo "[ort:${arch}] Ready: ${target_dir} (symlink: ${symlink_path})"
  done
}

resolve_github_urls() {
  command -v curl >/dev/null 2>&1 || { echo "Error: curl is required" >&2; exit 1; }
  command -v python3 >/dev/null 2>&1 || { echo "Error: python3 is required" >&2; exit 1; }

  local api_headers=(
    -H "Accept: application/vnd.github+json"
    -H "User-Agent: edgealpr-setup-ort-sdk"
  )

  local resolved_line=""
  if [[ "${ORT_VERSION}" == "latest" || "${ORT_VERSION}" =~ ^[0-9]+\.[0-9]+\.x$ ]]; then
    local list_url="https://api.github.com/repos/microsoft/onnxruntime/releases?per_page=25"
    echo "[github] Querying GitHub Releases for version '${ORT_VERSION}' (${TARGET_ARCH}) ..."
    local json_body=""
    json_body="$(curl -fsSL --retry 3 --retry-delay 2 "${api_headers[@]}" "${list_url}")"
    resolved_line="$(printf '%s' "${json_body}" | resolve_ort_assets_from_json "${ORT_VERSION}" "${TARGET_ARCH}")"
  else
    local tag_url="https://api.github.com/repos/microsoft/onnxruntime/releases/tags/v${ORT_VERSION}"
    echo "[github] Checking release v${ORT_VERSION} assets on GitHub ..."
    local json_body=""
    if json_body="$(curl -fsSL --retry 2 --retry-delay 1 "${api_headers[@]}" "${tag_url}" 2>/dev/null)"; then
      resolved_line="$(printf '%s' "${json_body}" | resolve_ort_assets_from_json "${ORT_VERSION}" "${TARGET_ARCH}")"
    else
      echo "[github] Warning: GitHub API lookup failed or rate-limited; falling back to direct release URL for v${ORT_VERSION}." >&2
      RESOLVED_VERSION="${ORT_VERSION}"
      URL_X64="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-x64-${ORT_VERSION}.tgz"
      URL_AARCH64="https://github.com/microsoft/onnxruntime/releases/download/v${ORT_VERSION}/onnxruntime-linux-aarch64-${ORT_VERSION}.tgz"
      return 0
    fi
  fi

  IFS=$'\t' read -r RESOLVED_VERSION URL_X64 URL_AARCH64 <<< "${resolved_line}"
  if [[ -z "${RESOLVED_VERSION}" ]]; then
    echo "Error: failed to resolve ONNX Runtime release version from GitHub." >&2
    exit 1
  fi
  echo "[github] Resolved ONNX Runtime version: ${RESOLVED_VERSION}"
}

download_github_ort_sdk() {
  local arch="$1"
  local url="$2"
  local pkg_name="onnxruntime-linux-${arch}-${RESOLVED_VERSION}"
  local target_dir="${DEST_DIR}/${pkg_name}"
  local symlink_path="${DEST_DIR}/onnxruntime-${arch}"

  if [[ "${FORCE}" -eq 0 ]] && sdk_is_present "${target_dir}"; then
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

    if ! sdk_is_present "${target_dir}"; then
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

if [[ "${ORT_SOURCE}" == "nuget" ]]; then
  provision_from_nuget
else
  resolve_github_urls
  if [[ "${TARGET_ARCH}" == "x64" || "${TARGET_ARCH}" == "all" ]]; then
    download_github_ort_sdk "x64" "${URL_X64}"
  fi
  if [[ "${TARGET_ARCH}" == "aarch64" || "${TARGET_ARCH}" == "all" ]]; then
    download_github_ort_sdk "aarch64" "${URL_AARCH64}"
  fi
fi

if [[ "${SKIP_GOLDEN}" -eq 0 ]]; then
  generate_golden_fixture
else
  echo "[golden] Skipped (--skip-golden)."
fi

QEMU_BIN="$(command -v qemu-aarch64 || command -v qemu-aarch64-static || true)"

cat <<EOF

Setup complete (ONNX Runtime v${RESOLVED_VERSION}, source: ${ORT_SOURCE}).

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

#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DEFAULT_TRT_VERSION="10.16.1.11"
DEFAULT_CUDA_VERSION="12.9"

TRT_VERSION="${DEFAULT_TRT_VERSION}"
CUDA_VERSION="${DEFAULT_CUDA_VERSION}"
VERSION_EXPLICIT=0
CUDA_EXPLICIT=0
TARBALL_PATH=""
CUSTOM_URL=""
DEST_DIR="${REPO_ROOT}/.sdk"
USER_STAGE_DIR=""
FULL_EXTRACT=0
FORCE=0
SKIP_VERIFY=0

usage() {
  cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Download (or unpack a local) NVIDIA TensorRT 10.x CUDA 12 Linux x86_64 SDK tarball
and stage it into <dest>/TensorRT-<version> with symlink <dest>/tensorrt-x64.

Options:
  --version <ver>     TensorRT 10.x release (10.<minor>.<patch>.<build>, or 'latest'
                      resolved from NVIDIA Ubuntu 24.04 x86_64 CUDA repo Packages.gz)
                      (default: ${DEFAULT_TRT_VERSION})
  --cuda <ver>        CUDA tag in tarball filename (12.<minor>, default: ${DEFAULT_CUDA_VERSION})
  --tarball <path>    Use an existing local .tar.gz instead of downloading
  --url <url>         Download tarball from a custom URL
  --dest <dir>        Target SDK root directory (default: ${REPO_ROOT}/.sdk)
  --stage-dir <dir>   Custom staging directory (default: <dest>/.tmp-trt-sdk.XXXXXX)
  --full              Extract the entire tarball without skipping python/ or *_static.a
  --force             Re-download/re-extract and overwrite an existing installation
  --skip-verify       Skip ldd and trtexec post-install checks
  -h, --help          Show this help message and exit
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --version)
      [[ $# -ge 2 ]] || { echo "Error: --version requires a value" >&2; exit 1; }
      TRT_VERSION="$2"
      VERSION_EXPLICIT=1
      shift 2
      ;;
    --cuda)
      [[ $# -ge 2 ]] || { echo "Error: --cuda requires a value" >&2; exit 1; }
      CUDA_VERSION="$2"
      CUDA_EXPLICIT=1
      shift 2
      ;;
    --tarball)
      [[ $# -ge 2 ]] || { echo "Error: --tarball requires a value" >&2; exit 1; }
      TARBALL_PATH="$2"
      shift 2
      ;;
    --url)
      [[ $# -ge 2 ]] || { echo "Error: --url requires a value" >&2; exit 1; }
      CUSTOM_URL="$2"
      shift 2
      ;;
    --dest)
      [[ $# -ge 2 ]] || { echo "Error: --dest requires a value" >&2; exit 1; }
      DEST_DIR="$2"
      shift 2
      ;;
    --stage-dir)
      [[ $# -ge 2 ]] || { echo "Error: --stage-dir requires a value" >&2; exit 1; }
      USER_STAGE_DIR="$2"
      shift 2
      ;;
    --full)
      FULL_EXTRACT=1
      shift
      ;;
    --force)
      FORCE=1
      shift
      ;;
    --skip-verify)
      SKIP_VERIFY=1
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

if [[ -n "${TARBALL_PATH}" && -n "${CUSTOM_URL}" ]]; then
  echo "Error: --tarball and --url are mutually exclusive" >&2
  exit 1
fi

if [[ "${TRT_VERSION}" != "latest" && ! "${TRT_VERSION}" =~ ^10\.[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "Error: --version must be 'latest' or '10.<minor>.<patch>.<build>' (got '${TRT_VERSION}')" >&2
  exit 1
fi

if [[ ! "${CUDA_VERSION}" =~ ^12\.[0-9]+$ ]]; then
  echo "Error: --cuda must match '12.<minor>' (got '${CUDA_VERSION}')" >&2
  exit 1
fi

if [[ -n "${TARBALL_PATH}" ]]; then
  if [[ ! -f "${TARBALL_PATH}" || ! -r "${TARBALL_PATH}" ]]; then
    echo "Error: --tarball file does not exist or is not readable: ${TARBALL_PATH}" >&2
    exit 1
  fi
  TARBALL_PATH="$(cd "$(dirname "${TARBALL_PATH}")" && pwd)/$(basename "${TARBALL_PATH}")"
fi

if [[ -z "${DEST_DIR}" ]]; then
  echo "Error: --dest cannot be empty" >&2
  exit 1
fi

require_cmd() {
  local cmd="$1"
  if ! command -v "${cmd}" >/dev/null 2>&1; then
    echo "Error: required command '${cmd}' not found in PATH" >&2
    exit 1
  fi
}

require_cmd tar
require_cmd python3

if [[ -z "${TARBALL_PATH}" || "${TRT_VERSION}" == "latest" ]]; then
  require_cmd curl
  require_cmd gzip
fi

STAGE_WORK_DIR=""
IN_PROGRESS_TARGET_DIR=""

cleanup() {
  if [[ -n "${STAGE_WORK_DIR}" && -d "${STAGE_WORK_DIR}" ]]; then
    rm -rf "${STAGE_WORK_DIR}"
  fi
  if [[ -n "${IN_PROGRESS_TARGET_DIR}" && -d "${IN_PROGRESS_TARGET_DIR}" ]]; then
    rm -rf "${IN_PROGRESS_TARGET_DIR}"
  fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

init_stage_dir() {
  if [[ -n "${STAGE_WORK_DIR}" && -d "${STAGE_WORK_DIR}" ]]; then
    return 0
  fi
  if [[ -n "${USER_STAGE_DIR}" ]]; then
    mkdir -p "${USER_STAGE_DIR}"
    STAGE_WORK_DIR="$(mktemp -d "${USER_STAGE_DIR}/.tmp-trt-sdk.XXXXXX")"
  else
    mkdir -p "${DEST_DIR}"
    STAGE_WORK_DIR="$(mktemp -d "${DEST_DIR}/.tmp-trt-sdk.XXXXXX")"
  fi
}

extract_version_from_string() {
  local input="$1"
  if [[ "${input}" =~ TensorRT-(10\.[0-9]+\.[0-9]+\.[0-9]+) ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
    return 0
  fi
  if [[ "${input}" =~ (10\.[0-9]+\.[0-9]+\.[0-9]+) ]]; then
    printf '%s\n' "${BASH_REMATCH[1]}"
    return 0
  fi
  return 1
}

resolve_latest_trt_version() {
  local requested_cuda="$1"
  local cuda_explicit="$2"
  local packages_url="https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2404/x86_64/Packages.gz"

  echo "[trt] Querying latest TensorRT 10.x (CUDA ${requested_cuda}) from ${packages_url} ..." >&2

  curl -fsSL --retry 3 --retry-delay 2 "${packages_url}" | gzip -dc | python3 -c '
import re
import sys

req_cuda = sys.argv[1]
cuda_explicit = sys.argv[2] == "1"

ver_re = re.compile(r"^(10\.\d+\.\d+\.\d+)-[^+\s]*\+cuda(12\.\d+)$")
target_pkgs = {"libnvinfer10", "tensorrt"}

candidates = []
pkg_name = None
pkg_ver = None

def flush_stanza():
    if pkg_name in target_pkgs and pkg_ver:
        m = ver_re.match(pkg_ver)
        if m:
            trt_ver, cuda_ver = m.group(1), m.group(2)
            if cuda_explicit and cuda_ver != req_cuda:
                return
            trt_tuple = tuple(int(x) for x in trt_ver.split("."))
            cuda_tuple = tuple(int(x) for x in cuda_ver.split("."))
            candidates.append((trt_tuple, cuda_tuple, trt_ver, cuda_ver))

for raw_line in sys.stdin:
    line = raw_line.rstrip("\r\n")
    if not line:
        flush_stanza()
        pkg_name = None
        pkg_ver = None
        continue
    if line.startswith("Package: "):
        pkg_name = line[len("Package: "):].strip()
    elif line.startswith("Version: "):
        pkg_ver = line[len("Version: "):].strip()

flush_stanza()

if not candidates:
    if cuda_explicit:
        sys.stderr.write(
            f"Error: no TensorRT 10.x package for CUDA {req_cuda} found in NVIDIA Packages.gz.\n"
        )
    else:
        sys.stderr.write(
            "Error: no TensorRT 10.x CUDA 12.x package found in NVIDIA Packages.gz.\n"
        )
    sys.exit(2)

candidates.sort(key=lambda item: (item[0], item[1]))
best = candidates[-1]
print(f"{best[2]}\t{best[3]}")
' "${requested_cuda}" "${cuda_explicit}"
}

sdk_is_present() {
  local dir="$1"
  [[ -f "${dir}/include/NvInfer.h" && \
     -f "${dir}/include/NvInferVersion.h" && \
     -f "${dir}/include/NvOnnxParser.h" && \
     -e "${dir}/lib/libnvinfer.so" && \
     -e "${dir}/lib/libnvonnxparser.so" ]]
}

validate_tarball() {
  local tarball="$1"
  if [[ ! -s "${tarball}" ]]; then
    echo "Error: tarball is empty or missing: ${tarball}" >&2
    exit 1
  fi

  python3 - "${tarball}" <<'PY'
import sys

path = sys.argv[1]
with open(path, "rb") as fh:
    head = fh.read(512)

if not head:
    sys.stderr.write(f"Error: downloaded file is empty: {path}\n")
    sys.exit(1)

if head[:2] == b"\x1f\x8b":
    sys.exit(0)

text_head = head.decode("utf-8", errors="ignore").lstrip().lower()
html_markers = ("<!doctype", "<html", "<head", "<body", "<?xml", "<title")
if any(text_head.startswith(m) for m in html_markers) or "<html" in text_head or "<title" in text_head:
    sys.stderr.write(
        f"Error: file appears to be an HTML/login error page rather than a .tar.gz archive: {path}\n"
    )
    sys.exit(2)

sys.stderr.write(
    f"Error: file is not a valid gzip-compressed tarball (missing gzip header): {path}\n"
)
sys.exit(3)
PY
}

resolve_real_dir() {
  local dir="$1"
  if [[ -d "${dir}" ]]; then
    (cd "${dir}" && pwd -P)
  fi
}

find_lib_dir() {
  local root="$1"
  local candidates=(
    "${root}/lib"
    "${root}/targets/x86_64-linux-gnu/lib"
  )
  local fallback=""
  local cand real_cand f
  for cand in "${candidates[@]}"; do
    real_cand="$(resolve_real_dir "${cand}" || true)"
    [[ -n "${real_cand}" ]] || continue
    for f in "${real_cand}"/libnvinfer.so*; do
      if [[ -f "${f}" && ! -L "${f}" ]]; then
        printf '%s\n' "${real_cand}"
        return 0
      elif [[ -z "${fallback}" && -e "${f}" ]]; then
        fallback="${real_cand}"
      fi
    done
  done
  if [[ -n "${fallback}" ]]; then
    printf '%s\n' "${fallback}"
    return 0
  fi
  return 1
}

find_include_dir() {
  local root="$1"
  local candidates=(
    "${root}/include"
    "${root}/targets/x86_64-linux-gnu/include"
  )
  local cand real_cand
  for cand in "${candidates[@]}"; do
    real_cand="$(resolve_real_dir "${cand}" || true)"
    if [[ -n "${real_cand}" && -f "${real_cand}/NvInfer.h" ]]; then
      printf '%s\n' "${real_cand}"
      return 0
    fi
  done
  return 1
}

find_bin_dir() {
  local root="$1"
  local candidates=(
    "${root}/bin"
    "${root}/targets/x86_64-linux-gnu/bin"
  )
  local fallback=""
  local cand real_cand
  for cand in "${candidates[@]}"; do
    real_cand="$(resolve_real_dir "${cand}" || true)"
    [[ -n "${real_cand}" ]] || continue
    if [[ -e "${real_cand}/trtexec" ]]; then
      printf '%s\n' "${real_cand}"
      return 0
    fi
    if [[ -z "${fallback}" ]] && find "${real_cand}" -mindepth 1 -maxdepth 1 -print -quit | grep -q .; then
      fallback="${real_cand}"
    fi
  done
  if [[ -n "${fallback}" ]]; then
    printf '%s\n' "${fallback}"
    return 0
  fi
  return 1
}

ensure_trt_lib_symlink() {
  local lib_dir="$1"
  local lib_base="$2"
  local unversioned="${lib_dir}/${lib_base}.so"

  if [[ -e "${unversioned}" ]]; then
    return 0
  fi

  local target=""
  if [[ -e "${lib_dir}/${lib_base}.so.10" ]]; then
    target="${lib_base}.so.10"
  else
    local best_match=""
    local f
    while IFS= read -r f; do
      best_match="${f}"
    done < <(find "${lib_dir}" -maxdepth 1 \( -type f -o -type l \) -name "${lib_base}.so.10.*" -printf '%f\n' | sort -V)

    if [[ -z "${best_match}" ]]; then
      echo "Error: missing ${lib_base}.so.10* in ${lib_dir}" >&2
      exit 1
    fi

    local soname=""
    if command -v readelf >/dev/null 2>&1; then
      soname="$(readelf -d "${lib_dir}/${best_match}" 2>/dev/null | sed -n 's/.*(SONAME).*Library soname: \[\(.*\)\].*/\1/p' | head -n 1 || true)"
    fi
    if [[ -z "${soname}" ]]; then
      soname="${lib_base}.so.10"
    fi
    if [[ "${soname}" != "${best_match}" && ! -e "${lib_dir}/${soname}" ]]; then
      ln -sfn "${best_match}" "${lib_dir}/${soname}"
    fi
    target="${soname}"
  fi

  ln -sfn "${target}" "${unversioned}"
}

parse_trt_version_header() {
  local include_dir="$1"
  local fallback_version="$2"

  local req_header
  for req_header in NvInfer.h NvInferVersion.h NvOnnxParser.h; do
    if [[ ! -f "${include_dir}/${req_header}" ]]; then
      echo "Error: required TensorRT header missing: ${include_dir}/${req_header}" >&2
      exit 1
    fi
  done

  python3 - "${include_dir}" "${fallback_version}" <<'PY'
import ast
import operator
import os
import re
import sys

include_dir = sys.argv[1]
fallback_ver = sys.argv[2].strip()
version_header = os.path.join(include_dir, "NvInferVersion.h")

define_re = re.compile(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)(?:\s+(.*))?$")
include_re = re.compile(r'^\s*#\s*include\s+"([^"]+)"')
ident_re = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)\b")
ver_str_re = re.compile(r"^(10)\.(\d+)\.(\d+)(?:\.(\d+))?$")

def strip_comments_and_join(text):
    text = re.sub(r"\\\r?\n", "", text)
    text = re.sub(r"/\*.*?\*/", "", text, flags=re.DOTALL)
    text = re.sub(r"//[^\r\n]*", "", text)
    return text

macros = {}
visited = set()

def load_header(path, depth=0):
    real_path = os.path.realpath(path)
    if depth > 3 or real_path in visited or not os.path.isfile(real_path):
        return
    visited.add(real_path)
    with open(real_path, "r", encoding="utf-8", errors="replace") as fh:
        cleaned = strip_comments_and_join(fh.read())
    for line in cleaned.splitlines():
        m_inc = include_re.match(line)
        if m_inc:
            inc_target = os.path.join(os.path.dirname(real_path), m_inc.group(1))
            if not os.path.isfile(inc_target):
                inc_target = os.path.join(include_dir, m_inc.group(1))
            load_header(inc_target, depth + 1)
            continue
        m_def = define_re.match(line)
        if m_def:
            name = m_def.group(1)
            val = (m_def.group(2) or "").strip()
            if val:
                macros.setdefault(name, []).append(val)

load_header(version_header)

BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,
    ast.Mod: operator.mod,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
    ast.BitOr: operator.or_,
    ast.BitXor: operator.xor,
    ast.BitAnd: operator.and_,
}

UNARY_OPS = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
    ast.Invert: operator.invert,
}

def eval_ast(node):
    if isinstance(node, ast.Expression):
        return eval_ast(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPS:
        return UNARY_OPS[type(node.op)](eval_ast(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BIN_OPS:
        left = eval_ast(node.left)
        right = eval_ast(node.right)
        return BIN_OPS[type(node.op)](left, right)
    raise ValueError("Unsupported AST node")

def strip_c_casts_and_suffixes(expr):
    prev = None
    while prev != expr:
        prev = expr
        expr = re.sub(r"\b(?:U?INT(?:8|16|32|64)_C)\s*\(([^()]*)\)", r"(\1)", expr)
        expr = re.sub(r"\b(?:static_cast|reinterpret_cast|const_cast)\s*<[^>]+>\s*\(([^()]*)\)", r"(\1)", expr)
        expr = re.sub(
            r"\(\s*(?:unsigned|signed|long|short|int|char|u?int(?:8|16|32|64)_t|size_t)(?:\s+(?:long|int))*\s*\)\s*",
            "",
            expr,
        )
    expr = re.sub(r"\b(0[xX][0-9a-fA-F]+|\d+)[uUlL]+\b", r"\1", expr)
    return expr.strip()

def eval_macro(name, stack=None):
    if stack is None:
        stack = set()
    if name in stack or name not in macros:
        return None
    stack.add(name)
    try:
        for raw_val in macros[name]:
            expanded = raw_val
            ok = True
            for _ in range(16):
                changed = False
                def repl(m):
                    nonlocal changed
                    sym = m.group(1)
                    if sym in ("INT8_C", "INT16_C", "INT32_C", "INT64_C",
                               "UINT8_C", "UINT16_C", "UINT32_C", "UINT64_C",
                               "static_cast", "reinterpret_cast", "const_cast",
                               "unsigned", "signed", "long", "short", "int", "char",
                               "int8_t", "int16_t", "int32_t", "int64_t",
                               "uint8_t", "uint16_t", "uint32_t", "uint64_t", "size_t"):
                        return sym
                    if sym in macros:
                        sub = eval_macro(sym, stack.copy())
                        if sub is not None:
                            changed = True
                            return str(sub)
                    return sym
                new_expanded = ident_re.sub(repl, expanded)
                expanded = new_expanded
                if not changed:
                    break
            cleaned = strip_c_casts_and_suffixes(expanded)
            if not cleaned:
                continue
            try:
                tree = ast.parse(cleaned, mode="eval")
                val = eval_ast(tree)
                if isinstance(val, int) and val >= 0:
                    return val
            except Exception:
                ok = False
        return None
    finally:
        stack.remove(name)

major = eval_macro("NV_TENSORRT_MAJOR")
if major is None:
    major = eval_macro("NV_TENSORRT_SONAME_MAJOR")

minor = eval_macro("NV_TENSORRT_MINOR")
if minor is None:
    minor = eval_macro("NV_TENSORRT_SONAME_MINOR")

patch = eval_macro("NV_TENSORRT_PATCH")
if patch is None:
    patch = eval_macro("NV_TENSORRT_SONAME_PATCH")

build = eval_macro("NV_TENSORRT_BUILD")

if major == 10 and minor is not None and patch is not None:
    short_ver = f"{major}.{minor}.{patch}"
    full_ver = f"{short_ver}.{build}" if build is not None else short_ver
    print(f"parsed\t{short_ver}\t{full_ver}")
    sys.exit(0)

m_fb = ver_str_re.match(fallback_ver)
if m_fb:
    short_ver = f"{m_fb.group(1)}.{m_fb.group(2)}.{m_fb.group(3)}"
    full_ver = f"{short_ver}.{m_fb.group(4)}" if m_fb.group(4) else short_ver
    print(f"fallback\t{short_ver}\t{full_ver}")
    sys.exit(0)

sys.stderr.write(
    f"Error: unable to resolve TensorRT 10.x version from {version_header} "
    f"and no valid fallback version was provided (fallback='{fallback_ver}').\n"
)
sys.exit(2)
PY
}

RESOLVED_VERSION=""
if [[ "${TRT_VERSION}" == "latest" ]]; then
  latest_info="$(resolve_latest_trt_version "${CUDA_VERSION}" "${CUDA_EXPLICIT}")"
  IFS=$'\t' read -r RESOLVED_VERSION RESOLVED_CUDA <<< "${latest_info}"
  if [[ "${CUDA_EXPLICIT}" -eq 0 && -n "${RESOLVED_CUDA}" ]]; then
    CUDA_VERSION="${RESOLVED_CUDA}"
  fi
  echo "[trt] Resolved latest version: ${RESOLVED_VERSION} (CUDA ${CUDA_VERSION})"
elif [[ "${VERSION_EXPLICIT}" -eq 1 ]]; then
  RESOLVED_VERSION="${TRT_VERSION}"
elif [[ -n "${TARBALL_PATH}" ]]; then
  RESOLVED_VERSION="$(extract_version_from_string "$(basename "${TARBALL_PATH}")" || true)"
elif [[ -n "${CUSTOM_URL}" ]]; then
  RESOLVED_VERSION="$(extract_version_from_string "$(basename "${CUSTOM_URL%%\?*}")" || true)"
else
  RESOLVED_VERSION="${TRT_VERSION}"
fi

mkdir -p "${DEST_DIR}"
DEST_DIR="$(cd "${DEST_DIR}" && pwd -P)"

SYMLINK_PATH="${DEST_DIR}/tensorrt-x64"
if [[ -d "${SYMLINK_PATH}" && ! -L "${SYMLINK_PATH}" ]]; then
  echo "Error: ${SYMLINK_PATH} exists as a real directory rather than a symlink; remove or move it first." >&2
  exit 1
fi

DID_PROVISION=0
FALLBACK_VERSION="${RESOLVED_VERSION}"

if [[ -n "${RESOLVED_VERSION}" && "${FORCE}" -eq 0 ]] && sdk_is_present "${DEST_DIR}/TensorRT-${RESOLVED_VERSION}"; then
  echo "[trt] Already provisioned at ${DEST_DIR}/TensorRT-${RESOLVED_VERSION} (use --force to overwrite)."
  ln -sfn "TensorRT-${RESOLVED_VERSION}" "${SYMLINK_PATH}"
else
  init_stage_dir
  ARCHIVE_FILE=""

  if [[ -n "${TARBALL_PATH}" ]]; then
    ARCHIVE_FILE="${TARBALL_PATH}"
    echo "[trt] Using local tarball: ${ARCHIVE_FILE}"
  else
    if [[ -n "${CUSTOM_URL}" ]]; then
      DOWNLOAD_URL="${CUSTOM_URL}"
    else
      IFS='.' read -r ver_maj ver_min ver_pat _ver_build <<< "${RESOLVED_VERSION}"
      TRT_SHORT_VER="${ver_maj}.${ver_min}.${ver_pat}"
      DOWNLOAD_URL="https://developer.download.nvidia.com/compute/machine-learning/tensorrt/${TRT_SHORT_VER}/tars/TensorRT-${RESOLVED_VERSION}.Linux.x86_64-gnu.cuda-${CUDA_VERSION}.tar.gz"
    fi
    ARCHIVE_FILE="${STAGE_WORK_DIR}/download.tar.gz"
    echo "[trt] Downloading ${DOWNLOAD_URL} ..."
    curl -fL --retry 3 --retry-delay 2 -o "${ARCHIVE_FILE}" "${DOWNLOAD_URL}"
  fi

  validate_tarball "${ARCHIVE_FILE}"

  EXTRACT_DIR="${STAGE_WORK_DIR}/extract"
  mkdir -p "${EXTRACT_DIR}"

  if [[ "${FULL_EXTRACT}" -eq 1 ]]; then
    echo "[trt] Extracting full tarball into staging directory ${EXTRACT_DIR} ..."
    tar -xzf "${ARCHIVE_FILE}" -C "${EXTRACT_DIR}"
  else
    echo "[trt] Extracting C++ SDK (include/, lib/*.so*, bin/; skipping python/ and *_static.a) into ${EXTRACT_DIR} ..."
    tar -xzf "${ARCHIVE_FILE}" -C "${EXTRACT_DIR}" \
      --exclude='*/python' --exclude='*/python/*' --exclude='python' --exclude='python/*' \
      --exclude='*_static.a' --exclude='*.a' --exclude='*.whl' \
      --exclude='*/samples' --exclude='*/samples/*' --exclude='samples' --exclude='samples/*' \
      --exclude='*/data' --exclude='*/data/*' --exclude='data' --exclude='data/*' \
      --exclude='*/doc' --exclude='*/doc/*' --exclude='doc' --exclude='doc/*' \
      --exclude='*/onnx_graphsurgeon' --exclude='*/onnx_graphsurgeon/*' \
      --exclude='*/graphsurgeon' --exclude='*/graphsurgeon/*' \
      --exclude='*/uff' --exclude='*/uff/*'
  fi

  mapfile -t TOP_ENTRIES < <(find "${EXTRACT_DIR}" -mindepth 1 -maxdepth 1)
  SRC_ROOT="${EXTRACT_DIR}"
  TOP_DIR_NAME=""
  if [[ "${#TOP_ENTRIES[@]}" -eq 1 && -d "${TOP_ENTRIES[0]}" ]]; then
    SRC_ROOT="${TOP_ENTRIES[0]}"
    TOP_DIR_NAME="$(basename "${SRC_ROOT}")"
  fi

  if [[ -z "${FALLBACK_VERSION}" && -n "${TOP_DIR_NAME}" ]]; then
    FALLBACK_VERSION="$(extract_version_from_string "${TOP_DIR_NAME}" || true)"
  fi

  SRC_INCLUDE="$(find_include_dir "${SRC_ROOT}" || true)"
  SRC_LIB="$(find_lib_dir "${SRC_ROOT}" || true)"
  SRC_BIN="$(find_bin_dir "${SRC_ROOT}" || true)"

  if [[ -z "${SRC_INCLUDE}" ]]; then
    echo "Error: extracted tarball does not contain NvInfer.h in include/ or targets/x86_64-linux-gnu/include/" >&2
    exit 1
  fi
  if [[ -z "${SRC_LIB}" ]]; then
    echo "Error: extracted tarball does not contain libnvinfer.so* in lib/ or targets/x86_64-linux-gnu/lib/" >&2
    exit 1
  fi

  STAGED_SDK="${STAGE_WORK_DIR}/staged_sdk"
  if [[ "${FULL_EXTRACT}" -eq 1 ]]; then
    mv "${SRC_ROOT}" "${STAGED_SDK}"
    if [[ ! -f "${STAGED_SDK}/include/NvInfer.h" && -f "${STAGED_SDK}/targets/x86_64-linux-gnu/include/NvInfer.h" ]]; then
      rm -rf "${STAGED_SDK}/include"
      ln -sfn "targets/x86_64-linux-gnu/include" "${STAGED_SDK}/include"
    fi
    if [[ ! -e "${STAGED_SDK}/lib/libnvinfer.so" && ! -d "${STAGED_SDK}/lib" && -d "${STAGED_SDK}/targets/x86_64-linux-gnu/lib" ]]; then
      ln -sfn "targets/x86_64-linux-gnu/lib" "${STAGED_SDK}/lib"
    fi
    if [[ ! -d "${STAGED_SDK}/bin" && -d "${STAGED_SDK}/targets/x86_64-linux-gnu/bin" ]]; then
      ln -sfn "targets/x86_64-linux-gnu/bin" "${STAGED_SDK}/bin"
    fi
  else
    mkdir -p "${STAGED_SDK}/include" "${STAGED_SDK}/lib"
    while IFS= read -r -d '' item; do
      mv "${item}" "${STAGED_SDK}/include/"
    done < <(find "${SRC_INCLUDE}" -mindepth 1 -maxdepth 1 -print0)

    lib_count=0
    while IFS= read -r -d '' item; do
      mv "${item}" "${STAGED_SDK}/lib/"
      lib_count=$((lib_count + 1))
    done < <(find "${SRC_LIB}" -mindepth 1 -maxdepth 1 \( -type f -o -type l \) -name '*.so*' -print0)

    if [[ "${lib_count}" -eq 0 ]]; then
      echo "Error: no shared libraries (*.so*) found in ${SRC_LIB}" >&2
      exit 1
    fi

    if [[ -n "${SRC_BIN}" ]]; then
      mkdir -p "${STAGED_SDK}/bin"
      while IFS= read -r -d '' item; do
        mv "${item}" "${STAGED_SDK}/bin/"
      done < <(find "${SRC_BIN}" -mindepth 1 -maxdepth 1 -print0)
    fi
  fi

  ensure_trt_lib_symlink "${STAGED_SDK}/lib" "libnvinfer"
  ensure_trt_lib_symlink "${STAGED_SDK}/lib" "libnvonnxparser"

  HEADER_INFO="$(parse_trt_version_header "${STAGED_SDK}/include" "${FALLBACK_VERSION}")"
  IFS=$'\t' read -r _PARSED_SOURCE _PARSED_SHORT PARSED_FULL <<< "${HEADER_INFO}"

  if [[ -z "${RESOLVED_VERSION}" ]]; then
    RESOLVED_VERSION="${PARSED_FULL}"
  fi

  TARGET_DIR="${DEST_DIR}/TensorRT-${RESOLVED_VERSION}"
  if [[ "${FORCE}" -eq 0 ]] && sdk_is_present "${TARGET_DIR}"; then
    echo "[trt] Already provisioned at ${TARGET_DIR} (use --force to overwrite)."
  else
    rm -rf "${TARGET_DIR}"
    IN_PROGRESS_TARGET_DIR="${TARGET_DIR}"
    mv "${STAGED_SDK}" "${TARGET_DIR}"
    if ! sdk_is_present "${TARGET_DIR}"; then
      echo "Error: staged SDK at ${TARGET_DIR} failed completeness check" >&2
      exit 1
    fi
    IN_PROGRESS_TARGET_DIR=""
    DID_PROVISION=1
  fi

  ln -sfn "TensorRT-${RESOLVED_VERSION}" "${SYMLINK_PATH}"
  rm -rf "${STAGE_WORK_DIR}"
  STAGE_WORK_DIR=""
fi

TARGET_DIR="${DEST_DIR}/TensorRT-${RESOLVED_VERSION}"
HEADER_INFO="$(parse_trt_version_header "${SYMLINK_PATH}/include" "${RESOLVED_VERSION}")"
IFS=$'\t' read -r VERSION_SOURCE VERSION_SHORT VERSION_FULL <<< "${HEADER_INFO}"

if [[ "${SKIP_VERIFY}" -eq 0 ]]; then
  VERIFY_LD_PATH="${SYMLINK_PATH}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  echo "[verify] Checking shared library dependencies with LD_LIBRARY_PATH=${SYMLINK_PATH}/lib ..."

  for so_name in libnvinfer.so libnvonnxparser.so; do
    so_path="${SYMLINK_PATH}/lib/${so_name}"
    if command -v ldd >/dev/null 2>&1; then
      ldd_out="$(LD_LIBRARY_PATH="${VERIFY_LD_PATH}" ldd "${so_path}" 2>&1 || true)"
      missing_deps="$(printf '%s\n' "${ldd_out}" | grep '=> not found' || true)"
      if [[ -n "${missing_deps}" ]]; then
        echo "[verify] Warning: ${so_name} has unresolved shared library dependencies:" >&2
        printf '%s\n' "${missing_deps}" | sed 's/^/  /' >&2
        echo "[verify] Note: missing CUDA 12 runtime libraries (e.g. libcudart.so.12, libcublas.so.12) require CUDA 12 toolkit/runtime on LD_LIBRARY_PATH." >&2
      else
        echo "[verify] ldd ${so_name}: all dependencies resolved."
      fi
    else
      echo "[verify] Warning: ldd not found; skipping shared library check for ${so_name}." >&2
    fi
  done

  TRTEXEC_BIN="${SYMLINK_PATH}/bin/trtexec"
  if [[ -x "${TRTEXEC_BIN}" ]]; then
    if LD_LIBRARY_PATH="${VERIFY_LD_PATH}" "${TRTEXEC_BIN}" --help >/dev/null 2>&1; then
      echo "[verify] trtexec --help: OK."
    else
      echo "[verify] Warning: ${TRTEXEC_BIN} --help returned non-zero (check CUDA 12 runtime libraries on LD_LIBRARY_PATH)." >&2
    fi
  else
    echo "[verify] trtexec not present or not executable at ${TRTEXEC_BIN}; skipping trtexec check."
  fi
else
  echo "[verify] Skipped (--skip-verify)."
fi

NVCC_SUMMARY="not found"
if command -v nvcc >/dev/null 2>&1; then
  NVCC_SUMMARY="$(nvcc --version 2>/dev/null | tr '\n' ' ' | sed 's/[[:space:]]\+/ /g; s/[[:space:]]$//')"
fi

NVIDIA_SMI_SUMMARY="not available"
if command -v nvidia-smi >/dev/null 2>&1; then
  NVIDIA_SMI_SUMMARY="$(nvidia-smi --query-gpu=index,name,compute_cap,driver_version --format=csv,noheader 2>/dev/null || nvidia-smi -L 2>/dev/null || echo "failed to query GPU")"
fi

if [[ "${DID_PROVISION}" -eq 1 ]]; then
  PROVISION_STATE="Installed"
else
  PROVISION_STATE="Ready (existing)"
fi

cat <<EOF

${PROVISION_STATE}: TensorRT ${VERSION_SHORT} (full: ${VERSION_FULL}, source: ${VERSION_SOURCE})

SDK Paths:
  Install Directory: ${TARGET_DIR}
  TENSORRT_ROOT:     ${SYMLINK_PATH} -> $(readlink "${SYMLINK_PATH}")

Host CUDA & GPU:
  nvcc --version:    ${NVCC_SUMMARY}
  nvidia-smi GPUs:
$(printf '%s\n' "${NVIDIA_SMI_SUMMARY}" | sed 's/^/    /')

Environment Exports:
  export TENSORRT_ROOT="${SYMLINK_PATH}"
  export LD_LIBRARY_PATH="${SYMLINK_PATH}/lib\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"

CMake Usage:
  cmake -B build -DTENSORRT_ROOT="${SYMLINK_PATH}" -DEDGEALPR_ENABLE_TENSORRT=ON
EOF

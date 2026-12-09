#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENGINE_DIR="${REPO_ROOT}/engine"
SUPP_DIR="${ENGINE_DIR}/tests/suppressions"

if [[ $# -lt 1 ]]; then
  echo "Usage: scripts/verify.sh <sanitizers|valgrind|perf|all> [options]" >&2
  exit 1
fi

SUBCMD="$1"
shift

OUT_DIR="${ENGINE_DIR}/bench/results"
ENGINE_BIN=""
VIDEO_PATH=""
VIDEO_EXPLICIT="0"
CONFIG_PATH="${ENGINE_DIR}/bench/bench_config.json"
CONFIG_EXPLICIT="0"
MODEL_PKG_PATH="${REPO_ROOT}/.sdk/golden-pkg"
DURATION_SEC="3"
HOST_NAME="$(hostname -s)"
WITH_TSAN_ORT="0"
PERF_RECORD="0"

usage() {
  cat <<'EOF'
Usage: scripts/verify.sh <sanitizers|valgrind|perf|all> [options]

Options:
  --out-dir <dir>         Output directory for verify_*.json (default: engine/bench/results)
  --engine-bin <path>     Executable edgealpr_engine path (auto-detected for valgrind/perf)
  --video <path>          Clip path for valgrind/perf runs (default: engine/tests/fixtures/tiny_test_clip.mkv)
  --config <path>         Base runtime config JSON (default: engine/bench/bench_config.json)
  --duration-sec <int>    Bounded duration in seconds for valgrind/perf (default: 3)
  --host-name <name>      Host tag for output JSON (default: hostname -s)
  --with-tsan-ort         Also run optional tsan-ort preset inside sanitizers
  --record                Capture optional perf.data via perf record (perf subcommand only)
  --help, -h              Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir)
      OUT_DIR="$2"; shift 2 ;;
    --engine-bin)
      ENGINE_BIN="$2"; shift 2 ;;
    --video)
      VIDEO_PATH="$2"; VIDEO_EXPLICIT="1"; shift 2 ;;
    --config)
      CONFIG_PATH="$2"; CONFIG_EXPLICIT="1"; shift 2 ;;
    --duration-sec)
      DURATION_SEC="$2"; shift 2 ;;
    --host-name)
      HOST_NAME="$2"; shift 2 ;;
    --with-tsan-ort)
      WITH_TSAN_ORT="1"; shift ;;
    --record)
      PERF_RECORD="1"; shift ;;
    --help|-h)
      usage; exit 0 ;;
    *)
      echo "Error: unknown option '$1'" >&2
      usage >&2
      exit 1 ;;
  esac
done

resolve_path() {
  local p="$1"
  if [[ "${p}" == /* ]]; then
    printf '%s\n' "${p}"
  elif [[ -e "${PWD}/${p}" ]]; then
    printf '%s\n' "$(cd "$(dirname "${PWD}/${p}")" && pwd)/$(basename "${PWD}/${p}")"
  elif [[ -e "${REPO_ROOT}/${p}" ]]; then
    printf '%s\n' "$(cd "$(dirname "${REPO_ROOT}/${p}")" && pwd)/$(basename "${REPO_ROOT}/${p}")"
  else
    printf '%s\n' "${REPO_ROOT}/${p}"
  fi
}

if ! [[ "${DURATION_SEC}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --duration-sec must be a positive integer" >&2
  exit 1
fi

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
if [[ -d "${ONNXRUNTIME_ROOT}/lib" ]]; then
  export LD_LIBRARY_PATH="${ONNXRUNTIME_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

CONFIG_PATH="$(resolve_path "${CONFIG_PATH}")"
if [[ -n "${VIDEO_PATH}" ]]; then
  VIDEO_PATH="$(resolve_path "${VIDEO_PATH}")"
fi
MODEL_PKG_PATH="$(resolve_path "${MODEL_PKG_PATH}")"
mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/edgealpr_verify.XXXXXX")"
cleanup() {
  rm -rf "${TMP_ROOT}"
}
trap cleanup EXIT

CPU_MODEL="$(awk -F': *' '/^(Model|model name)[[:space:]]*:/ {print $2; exit}' /proc/cpuinfo || uname -p)"
CPU_CORES="$(nproc)"
RAM_MB="$(awk '/^MemTotal:/ {printf "%d", int($2 / 1024); exit}' /proc/meminfo)"
OS_NAME="$(awk -F= '/^PRETTY_NAME=/{gsub(/^"|"$/, "", $2); print $2; exit}' /etc/os-release 2>/dev/null || uname -s)"
KERNEL_VER="$(uname -r)"
COMPILER_VER="$(c++ --version 2>/dev/null | head -n1 || echo "unknown")"
ORT_VER="$(readlink -f "${ONNXRUNTIME_ROOT}" 2>/dev/null | xargs basename || echo "unknown")"
GST_VER="$(pkg-config --modversion gstreamer-1.0 2>/dev/null || echo "unknown")"
GIT_COMMIT="${GIT_COMMIT:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")}"

find_engine_bin() {
  if [[ -n "${ENGINE_BIN}" ]]; then
    ENGINE_BIN="$(resolve_path "${ENGINE_BIN}")"
  else
    for cand in \
      "${ENGINE_DIR}/build/release-ort-gst/edgealpr_engine" \
      "${ENGINE_DIR}/build/release-ort/edgealpr_engine" \
      "${ENGINE_DIR}/build/debug-ort-gst/edgealpr_engine" \
      "${ENGINE_DIR}/build/debug-ort/edgealpr_engine"; do
      if [[ -x "${cand}" ]]; then
        ENGINE_BIN="${cand}"
        break
      fi
    done
  fi
  if [[ -z "${ENGINE_BIN}" || ! -x "${ENGINE_BIN}" ]]; then
    echo "Error: executable edgealpr_engine binary not found. Build first via ./engine/scripts/test.sh release-ort-gst" >&2
    exit 1
  fi
}

make_short_config() {
  local out_cfg="$1"
  local out_log="$2"
  local clip_path="$3"
  python3 - "${CONFIG_PATH}" "${clip_path}" "${MODEL_PKG_PATH}" "${out_log}" "${out_cfg}" <<'PY'
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
cap = cfg.get("capture", cfg.get("camera", {}))
cap["source"] = "file"
cap["file_path"] = sys.argv[2]
cap["loop"] = False
cfg["model_package_path"] = sys.argv[3]
cfg.setdefault("ocr", {})["gating"] = "on"
cfg.setdefault("logging", {})["path"] = sys.argv[4]
open(sys.argv[5], "w", encoding="utf-8").write(json.dumps(cfg, indent=2) + "\n")
PY
}

write_verify_json() {
  local tool="$1"
  local status="$2"
  local repro_cmd="$3"
  local findings_cnt="$4"
  local details_json_file="$5"
  local out_json="${OUT_DIR}/verify_${HOST_NAME}_${tool}.json"
  local ts_utc
  ts_utc="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  python3 - \
    "${out_json}" "${HOST_NAME}" "${HOST_ARCH}" "${tool}" "${status}" "${ts_utc}" "${repro_cmd}" \
    "${CPU_MODEL}" "${CPU_CORES}" "${RAM_MB}" "${OS_NAME}" "${KERNEL_VER}" "${COMPILER_VER}" \
    "${ORT_VER}" "${GST_VER}" "${GIT_COMMIT}" "${findings_cnt}" "${details_json_file}" <<'PY'
import json, sys
from pathlib import Path

(
    out_json, host_name, cpu_arch, tool, status, ts_utc, repro_cmd,
    cpu_model, cpu_cores, ram_mb, os_name, kernel_ver, compiler_ver,
    ort_ver, gst_ver, git_commit, findings_cnt, details_file,
) = sys.argv[1:]

doc = {
    "schema_type": "verification_run",
    "schema_version": "1.0.0",
    "host_name": host_name,
    "cpu_arch": cpu_arch,
    "tool": tool,
    "status": status,
    "timestamp_utc": ts_utc,
    "reproduction_command": repro_cmd,
    "hardware": {
        "cpu_model": cpu_model,
        "cpu_cores": int(cpu_cores),
        "ram_mb": int(ram_mb),
    },
    "software": {
        "os": os_name,
        "kernel": kernel_ver,
        "compiler": compiler_ver,
        "onnxruntime_version": ort_ver,
        "gstreamer_version": gst_ver,
        "git_commit": git_commit,
    },
    "project_findings_count": int(findings_cnt),
    "details": json.loads(Path(details_file).read_text(encoding="utf-8")),
}
Path(out_json).write_text(json.dumps(doc, indent=2) + "\n", encoding="utf-8")
print(f"[verify:{tool}] status={status} project_findings={findings_cnt} -> {out_json}")
PY
}

run_sanitizers() {
  local runs_tsv="${TMP_ROOT}/sanitizer_runs.tsv"
  : > "${runs_tsv}"

  local presets=("asan-ubsan-ort")
  if pkg-config --exists gstreamer-1.0 2>/dev/null; then
    presets+=("asan-ubsan-gst")
  fi
  presets+=("tsan")
  if [[ "${WITH_TSAN_ORT}" == "1" ]]; then
    presets+=("tsan-ort")
  fi

  local overall_rc=0
  local project_findings=0
  local page_size
  page_size="$(getconf PAGESIZE 2>/dev/null || echo 4096)"

  export ASAN_OPTIONS="detect_leaks=1:halt_on_error=1"
  export LSAN_OPTIONS="suppressions=${SUPP_DIR}/lsan.supp:print_suppressions=1"
  export UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1"
  export TSAN_OPTIONS="suppressions=${SUPP_DIR}/tsan.supp:second_deadlock_stack=1"

  for preset in "${presets[@]}"; do
    local san_label supp_rel note_str
    note_str=""
    case "${preset}" in
      asan-ubsan-*)
        san_label="ASan+UBSan+LSan"
        supp_rel="engine/tests/suppressions/lsan.supp"
        ;;
      tsan-ort)
        san_label="TSan"
        supp_rel="engine/tests/suppressions/tsan.supp"
        ;;
      tsan)
        san_label="TSan"
        supp_rel="none"
        ;;
      *)
        san_label="${preset}"
        supp_rel="none"
        ;;
    esac

    if [[ "${preset}" == tsan* ]] && [[ "${HOST_ARCH}" == "aarch64" || "${HOST_ARCH}" == "arm64" ]] && [[ "${page_size}" == "16384" ]]; then
      note_str="aarch64 16KB-page 47-bit VMA unsupported by GCC libtsan; TSan verified on x86_64"
      echo "[verify:sanitizers] Skipping ${preset} on ${HOST_ARCH} (${note_str})"
      printf '%s\t%s\t%s\t%d\t%d\t%s\t%s\n' "${preset}" "${san_label}" "skipped" "0" "0" "${supp_rel}" "${note_str}" >> "${runs_tsv}"
      continue
    fi

    local t0 t1 elapsed rc status
    t0="$(date +%s)"
    echo "[verify:sanitizers] Running ./engine/scripts/test.sh ${preset} ..."
    set +e
    "${ENGINE_DIR}/scripts/test.sh" "${preset}"
    rc=$?
    set -e
    t1="$(date +%s)"
    elapsed=$((t1 - t0))

    if (( rc == 0 )); then
      status="pass"
    else
      status="fail"
      overall_rc=1
      project_findings=$((project_findings + 1))
    fi
    printf '%s\t%s\t%s\t%d\t%d\t%s\t%s\n' "${preset}" "${san_label}" "${status}" "${rc}" "${elapsed}" "${supp_rel}" "${note_str}" >> "${runs_tsv}"
  done

  local details_json="${TMP_ROOT}/sanitizers_details.json"
  python3 - "${runs_tsv}" "${details_json}" <<'PY'
import json, sys
from pathlib import Path
runs = []
for line in Path(sys.argv[1]).read_text(encoding="utf-8").splitlines():
    preset, sans, status, rc, dur, supp, note = line.split("\t")
    entry = {
        "preset": preset,
        "sanitizers": sans,
        "status": status,
        "exit_code": int(rc),
        "duration_sec": int(dur),
        "suppression_file": supp,
    }
    if note:
        entry["note"] = note
    runs.append(entry)
Path(sys.argv[2]).write_text(json.dumps({"runs": runs}, indent=2) + "\n", encoding="utf-8")
PY

  local final_status="pass"
  if (( overall_rc != 0 )); then
    final_status="fail"
  fi
  local repro="./scripts/verify.sh sanitizers"
  if [[ "${WITH_TSAN_ORT}" == "1" ]]; then
    repro="${repro} --with-tsan-ort"
  fi
  write_verify_json "sanitizers" "${final_status}" "${repro}" "${project_findings}" "${details_json}"
  return "${overall_rc}"
}

run_valgrind() {
  if ! command -v valgrind >/dev/null 2>&1; then
    echo "Error: valgrind is not installed. On Debian/Raspberry Pi OS install via: sudo apt-get install -y valgrind" >&2
    exit 1
  fi
  find_engine_bin
  local clip_path="${VIDEO_PATH}"
  if [[ -z "${clip_path}" ]]; then
    clip_path="${ENGINE_DIR}/tests/fixtures/tiny_test_clip.mkv"
  fi
  if [[ ! -f "${clip_path}" ]]; then
    echo "Error: clip not found for valgrind pass: ${clip_path}" >&2
    exit 1
  fi

  local vg_dir="${TMP_ROOT}/valgrind"
  mkdir -p "${vg_dir}"
  local cfg_file="${vg_dir}/config.json"
  local log_file="${vg_dir}/plates.jsonl"
  local xml_file="${vg_dir}/memcheck.xml"
  local vg_supp="${SUPP_DIR}/valgrind.supp"
  make_short_config "${cfg_file}" "${log_file}" "${clip_path}"

  echo "[verify:valgrind] Running memcheck on ${ENGINE_BIN} (${DURATION_SEC}s)..."
  set +e
  valgrind \
    --tool=memcheck \
    --leak-check=full \
    --show-leak-kinds=definite,indirect \
    --errors-for-leak-kinds=definite,indirect \
    --track-origins=yes \
    --error-exitcode=1 \
    --suppressions="${vg_supp}" \
    --xml=yes \
    --xml-file="${xml_file}" \
    "${ENGINE_BIN}" \
    --config "${cfg_file}" \
    --duration-sec "${DURATION_SEC}" \
    --intra-op-threads 1 > /dev/null 2> "${vg_dir}/stderr.log"
  local vg_rc=$?
  set -e

  if [[ ! -s "${xml_file}" ]]; then
    echo "Error: Valgrind did not produce XML output (${xml_file}):" >&2
    cat "${vg_dir}/stderr.log" >&2
    exit 1
  fi

  local details_json="${TMP_ROOT}/valgrind_details.json"
  local findings_cnt
  findings_cnt="$(python3 - "${xml_file}" "${details_json}" "${ENGINE_BIN}" "${clip_path}" "${DURATION_SEC}" "${vg_supp}" "${REPO_ROOT}" <<'PY'
import json, os, sys
import xml.etree.ElementTree as ET
from pathlib import Path

xml_path, details_path, engine_bin, video_path, dur_sec, supp_path, repo_root = sys.argv[1:]
tree = ET.parse(xml_path)
root = tree.getroot()

errors = root.findall(".//error")
unsuppressed_errors = 0
definite_bytes = 0
indirect_bytes = 0

for err in errors:
    kind = (err.findtext("kind") or "").strip()
    if kind == "Leak_DefinitelyLost":
        b = err.findtext(".//xwhat/leakedbytes") or "0"
        definite_bytes += int(b)
    elif kind == "Leak_IndirectlyLost":
        b = err.findtext(".//xwhat/leakedbytes") or "0"
        indirect_bytes += int(b)
    elif kind in ("Leak_PossiblyLost", "Leak_StillReachable"):
        continue
    else:
        unsuppressed_errors += 1

applied = []
suppressed_total = 0
for pair in root.findall(".//suppcounts/pair"):
    cnt = int(pair.findtext("count") or "0")
    name = (pair.findtext("name") or "").strip()
    suppressed_total += cnt
    applied.append({"name": name, "count": cnt})
applied.sort(key=lambda x: x["name"])

preset = Path(engine_bin).parent.name
details = {
    "preset": preset,
    "clip": os.path.relpath(video_path, repo_root),
    "duration_sec": int(dur_sec),
    "unsuppressed_errors": unsuppressed_errors,
    "definite_leaks_bytes": definite_bytes,
    "indirect_leaks_bytes": indirect_bytes,
    "suppressed_errors": suppressed_total,
    "suppression_file": os.path.relpath(supp_path, repo_root),
    "applied_suppressions": applied,
}
Path(details_path).write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
print(unsuppressed_errors + (1 if definite_bytes > 0 or indirect_bytes > 0 else 0))
PY
)"

  local status="pass"
  if (( vg_rc != 0 || findings_cnt != 0 )); then
    status="fail"
  fi
  local rel_clip
  rel_clip="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${clip_path}" "${REPO_ROOT}")"
  local repro="./scripts/verify.sh valgrind --video ${rel_clip} --duration-sec ${DURATION_SEC}"
  if [[ "${CONFIG_EXPLICIT}" == "1" ]]; then
    local rel_cfg
    rel_cfg="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${CONFIG_PATH}" "${REPO_ROOT}")"
    repro="${repro} --config ${rel_cfg}"
  fi
  write_verify_json "valgrind" "${status}" "${repro}" "${findings_cnt}" "${details_json}"
  if [[ "${status}" != "pass" ]]; then
    echo "Valgrind memcheck reported unsuppressed errors or leaks; inspect ${xml_file} / ${vg_dir}/stderr.log" >&2
    cat "${vg_dir}/stderr.log" >&2
    return 1
  fi
  return 0
}

run_perf() {
  if ! command -v perf >/dev/null 2>&1; then
    echo "Error: perf is not installed. On Raspberry Pi OS install via: sudo apt-get install -y linux-perf" >&2
    exit 1
  fi
  find_engine_bin
  local clip_path="${VIDEO_PATH}"
  if [[ -z "${clip_path}" ]]; then
    if [[ -f "${ENGINE_DIR}/bench/bench_clip.mkv" ]]; then
      clip_path="${ENGINE_DIR}/bench/bench_clip.mkv"
    else
      clip_path="${ENGINE_DIR}/tests/fixtures/tiny_test_clip.mkv"
    fi
  fi
  if [[ ! -f "${clip_path}" ]]; then
    echo "Error: clip not found for perf pass: ${clip_path}" >&2
    exit 1
  fi

  local paranoid="unknown"
  if [[ -r /proc/sys/kernel/perf_event_paranoid ]]; then
    paranoid="$(cat /proc/sys/kernel/perf_event_paranoid)"
  fi

  local pf_dir="${TMP_ROOT}/perf"
  mkdir -p "${pf_dir}"
  local cfg_file="${pf_dir}/config.json"
  local log_file="${pf_dir}/plates.jsonl"
  local csv_file="${pf_dir}/perf_stat.csv"
  local err_file="${pf_dir}/perf_stderr.log"
  make_short_config "${cfg_file}" "${log_file}" "${clip_path}"

  echo "[verify:perf] Running perf stat on ${ENGINE_BIN} (${DURATION_SEC}s, perf_event_paranoid=${paranoid})..."
  set +e
  perf stat -x, -o "${csv_file}" \
    -e task-clock,context-switches,cpu-migrations,page-faults,cycles,instructions,branches,branch-misses,cache-references,cache-misses \
    -- "${ENGINE_BIN}" --config "${cfg_file}" --duration-sec "${DURATION_SEC}" --intra-op-threads 1 \
    > /dev/null 2> "${err_file}"
  local pf_rc=$?
  set -e

  if (( pf_rc != 0 )) || grep -qiE "perf_event_paranoid|Permission denied|Access to performance monitoring" "${err_file}" "${csv_file}" 2>/dev/null; then
    echo "Error: perf stat failed or was blocked by kernel perf_event_paranoid=${paranoid}." >&2
    echo "Remediation on Linux / Raspberry Pi 5: sudo sysctl -w kernel.perf_event_paranoid=1" >&2
    cat "${err_file}" >&2
    exit 1
  fi

  local record_rel="null"
  if [[ "${PERF_RECORD}" == "1" ]]; then
    local rec_file="${OUT_DIR}/perf_${HOST_NAME}.data"
    perf record -F 99 -g -o "${rec_file}" \
      -- "${ENGINE_BIN}" --config "${cfg_file}" --duration-sec "${DURATION_SEC}" --intra-op-threads 1 \
      > /dev/null 2>> "${err_file}"
    record_rel="\"$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${rec_file}" "${REPO_ROOT}")\""
  fi

  local details_json="${TMP_ROOT}/perf_details.json"
  python3 - "${csv_file}" "${details_json}" "${ENGINE_BIN}" "${clip_path}" "${paranoid}" "${record_rel}" "${REPO_ROOT}" <<'PY'
import json, os, sys
from pathlib import Path

csv_path, details_path, engine_bin, video_path, paranoid, record_rel_json, repo_root = sys.argv[1:]
raw_vals = {}
raw_units = {}
for line in Path(csv_path).read_text(encoding="utf-8").splitlines():
    s = line.strip()
    if not s or s.startswith("#"):
        continue
    cols = [c.strip() for c in s.split(",")]
    if len(cols) < 3:
        continue
    val_str, unit_str, event = cols[0], cols[1].lower(), cols[2]
    event_key = event.split(":")[0]
    raw_units[event_key] = unit_str
    if val_str in ("<not counted>", "<not supported>", ""):
        raw_vals[event_key] = None
    else:
        try:
            raw_vals[event_key] = float(val_str) if "." in val_str else int(val_str)
        except ValueError:
            raw_vals[event_key] = None

if paranoid.lstrip("-").isdigit() and int(paranoid) > 1:
    if raw_vals.get("cycles") is None and raw_vals.get("instructions") is None:
        raise SystemExit(
            f"Error: perf hardware counters (cycles/instructions) blocked under perf_event_paranoid={paranoid}. "
            "Run: sudo sysctl -w kernel.perf_event_paranoid=1"
        )
if all(raw_vals.get(k) is None for k in ("task-clock", "cycles", "instructions")):
    raise SystemExit(
        f"Error: perf stat produced no usable counters (perf_event_paranoid={paranoid}). "
        "Run: sudo sysctl -w kernel.perf_event_paranoid=1"
    )

task_clock_raw = raw_vals.get("task-clock")
task_clock_unit = raw_units.get("task-clock", "")
task_clock_ms = None
if task_clock_raw is not None:
    tc = float(task_clock_raw)
    if task_clock_unit in ("ns", "nsec", "nanoseconds"):
        task_clock_ms = round(tc / 1_000_000.0, 3)
    elif task_clock_unit in ("us", "usec", "microseconds"):
        task_clock_ms = round(tc / 1_000.0, 3)
    elif task_clock_unit in ("ms", "msec", "milliseconds"):
        task_clock_ms = round(tc, 3)
    elif task_clock_unit in ("s", "sec", "seconds"):
        task_clock_ms = round(tc * 1_000.0, 3)
    elif isinstance(task_clock_raw, int) and tc >= 1_000_000.0:
        task_clock_ms = round(tc / 1_000_000.0, 3)
    else:
        task_clock_ms = round(tc, 3)

cycles = raw_vals.get("cycles")
inst = raw_vals.get("instructions")
ipc = round(float(inst) / float(cycles), 4) if (cycles and inst and cycles > 0) else None
branches = raw_vals.get("branches")
b_miss = raw_vals.get("branch-misses")
b_miss_pct = round((float(b_miss) / float(branches)) * 100.0, 4) if (branches and b_miss is not None and branches > 0) else None
c_refs = raw_vals.get("cache-references")
c_miss = raw_vals.get("cache-misses")
c_miss_pct = round((float(c_miss) / float(c_refs)) * 100.0, 4) if (c_refs and c_miss is not None and c_refs > 0) else None

details = {
    "preset": Path(engine_bin).parent.name,
    "clip": os.path.relpath(video_path, repo_root),
    "perf_event_paranoid": int(paranoid) if paranoid.lstrip("-").isdigit() else paranoid,
    "counters": {
        "task_clock_ms": task_clock_ms,
        "context_switches": raw_vals.get("context-switches"),
        "cpu_migrations": raw_vals.get("cpu-migrations"),
        "page_faults": raw_vals.get("page-faults"),
        "cycles": cycles,
        "instructions": inst,
        "ipc": ipc,
        "branches": branches,
        "branch_misses": b_miss,
        "branch_miss_pct": b_miss_pct,
        "cache_references": c_refs,
        "cache_misses": c_miss,
        "cache_miss_pct": c_miss_pct,
    },
    "perf_record_file": json.loads(record_rel_json),
}
Path(details_path).write_text(json.dumps(details, indent=2) + "\n", encoding="utf-8")
PY

  local rel_clip
  rel_clip="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${clip_path}" "${REPO_ROOT}")"
  local repro="./scripts/verify.sh perf --video ${rel_clip} --duration-sec ${DURATION_SEC}"
  if [[ "${CONFIG_EXPLICIT}" == "1" ]]; then
    local rel_cfg
    rel_cfg="$(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${CONFIG_PATH}" "${REPO_ROOT}")"
    repro="${repro} --config ${rel_cfg}"
  fi
  if [[ "${PERF_RECORD}" == "1" ]]; then
    repro="${repro} --record"
  fi
  write_verify_json "perf" "pass" "${repro}" "0" "${details_json}"
}

case "${SUBCMD}" in
  sanitizers)
    run_sanitizers ;;
  valgrind)
    run_valgrind ;;
  perf)
    run_perf ;;
  all)
    run_sanitizers
    run_valgrind
    run_perf
    ;;
  --help|-h)
    usage ;;
  *)
    echo "Error: unknown subcommand '${SUBCMD}' (expected sanitizers|valgrind|perf|all)" >&2
    usage >&2
    exit 1 ;;
esac

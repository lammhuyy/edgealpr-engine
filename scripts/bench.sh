#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
ENGINE_DIR="${REPO_ROOT}/engine"

CONFIG_PATH="${ENGINE_DIR}/bench/bench_config.json"
VIDEO_PATH=""
GROUND_TRUTH_PATH="${ENGINE_DIR}/bench/ground_truth.json"
OUT_DIR="${ENGINE_DIR}/bench/results"
ENGINE_BIN=""
MODEL_PKG_PATH=""
WARMUP_SEC="5"
DURATION_SEC=""
INTRA_OP_THREADS="1"
HOST_NAME="$(hostname -s)"
BACKEND="onnxruntime"

usage() {
  cat <<'EOF'
Usage: scripts/bench.sh [options]

Options:
  --config <path>            Base runtime config JSON (default: engine/bench/bench_config.json)
  --video <path>             Fixed test video clip override
  --ground-truth <path>      Ground-truth plates JSON (default: engine/bench/ground_truth.json if present)
  --out-dir <dir>            Results output directory (default: engine/bench/results)
  --engine-bin <path>        Path to edgealpr_engine binary (auto-detected if omitted)
  --model-package <path>     Model package directory override
  --warmup-sec <int>         Warm-up duration in seconds excluded from metrics (default: 5)
  --duration-sec <int>       Optional measured run duration cap in seconds
  --intra-op-threads <int>   ONNX Runtime intra-op thread count (default: 1)
  --host-name <name>         Host tag for output JSON (default: hostname -s)
  --backend <name>           Backend tag for output JSON (default: onnxruntime)
  --help, -h                 Show this help message
EOF
}

ORIG_ARGS=("$0" "$@")

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)
      CONFIG_PATH="$2"; shift 2 ;;
    --video)
      VIDEO_PATH="$2"; shift 2 ;;
    --ground-truth)
      GROUND_TRUTH_PATH="$2"; shift 2 ;;
    --out-dir)
      OUT_DIR="$2"; shift 2 ;;
    --engine-bin)
      ENGINE_BIN="$2"; shift 2 ;;
    --model-package)
      MODEL_PKG_PATH="$2"; shift 2 ;;
    --warmup-sec)
      WARMUP_SEC="$2"; shift 2 ;;
    --duration-sec)
      DURATION_SEC="$2"; shift 2 ;;
    --intra-op-threads)
      INTRA_OP_THREADS="$2"; shift 2 ;;
    --host-name)
      HOST_NAME="$2"; shift 2 ;;
    --backend)
      BACKEND="$2"; shift 2 ;;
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
  elif [[ -e "${ENGINE_DIR}/${p}" ]]; then
    printf '%s\n' "$(cd "$(dirname "${ENGINE_DIR}/${p}")" && pwd)/$(basename "${ENGINE_DIR}/${p}")"
  else
    printf '%s\n' "${REPO_ROOT}/${p}"
  fi
}

if ! [[ "${WARMUP_SEC}" =~ ^[0-9]+$ ]]; then
  echo "Error: --warmup-sec must be a non-negative integer, got '${WARMUP_SEC}'" >&2
  exit 1
fi
if [[ -n "${DURATION_SEC}" ]] && ! [[ "${DURATION_SEC}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --duration-sec must be a positive integer, got '${DURATION_SEC}'" >&2
  exit 1
fi
if ! [[ "${INTRA_OP_THREADS}" =~ ^[1-9][0-9]*$ ]]; then
  echo "Error: --intra-op-threads must be a positive integer, got '${INTRA_OP_THREADS}'" >&2
  exit 1
fi

CONFIG_PATH="$(resolve_path "${CONFIG_PATH}")"
if [[ ! -f "${CONFIG_PATH}" ]]; then
  echo "Error: config file not found: ${CONFIG_PATH}" >&2
  exit 1
fi

if [[ -z "${ENGINE_BIN}" ]]; then
  for cand in \
    "${ENGINE_DIR}/build/release-trt-gst/edgealpr_engine" \
    "${ENGINE_DIR}/build/release-ort-gst/edgealpr_engine" \
    "${ENGINE_DIR}/build/release-ort/edgealpr_engine" \
    "${ENGINE_DIR}/build/debug-ort/edgealpr_engine"; do
    if [[ -x "${cand}" ]]; then
      ENGINE_BIN="${cand}"
      break
    fi
  done
else
  ENGINE_BIN="$(resolve_path "${ENGINE_BIN}")"
fi

if [[ -z "${ENGINE_BIN}" || ! -x "${ENGINE_BIN}" ]]; then
  echo "Error: executable edgealpr_engine binary not found. Build first via ./engine/scripts/test.sh release-ort-gst" >&2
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
TENSORRT_ROOT="${TENSORRT_ROOT:-${REPO_ROOT}/.sdk/tensorrt-x64}"
if [[ -d "${TENSORRT_ROOT}/lib" ]]; then
  export LD_LIBRARY_PATH="${TENSORRT_ROOT}/lib${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
fi

if [[ -z "${VIDEO_PATH}" ]]; then
  VIDEO_PATH="$(python3 -c '
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
cap = cfg.get("capture", cfg.get("camera", {}))
print(cap.get("file_path", ""))
' "${CONFIG_PATH}")"
fi
VIDEO_PATH="$(resolve_path "${VIDEO_PATH}")"
if [[ ! -f "${VIDEO_PATH}" ]]; then
  echo "Error: benchmark video file not found: ${VIDEO_PATH}" >&2
  exit 1
fi

if [[ -z "${MODEL_PKG_PATH}" ]]; then
  MODEL_PKG_PATH="$(python3 -c '
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
print(cfg.get("model_package_path", ""))
' "${CONFIG_PATH}")"
fi
MODEL_PKG_PATH="$(resolve_path "${MODEL_PKG_PATH}")"
if [[ ! -d "${MODEL_PKG_PATH}" ]]; then
  echo "Error: model package directory not found: ${MODEL_PKG_PATH}" >&2
  exit 1
fi

if [[ -n "${GROUND_TRUTH_PATH}" ]]; then
  GROUND_TRUTH_PATH="$(resolve_path "${GROUND_TRUTH_PATH}")"
  if [[ ! -f "${GROUND_TRUTH_PATH}" ]]; then
    echo "Warning: ground truth file not found (${GROUND_TRUTH_PATH}); accuracy will be null" >&2
    GROUND_TRUTH_PATH=""
  fi
fi

# Warm-up window guard: fail loudly if clip or duration is <= warmup_sec
if (( WARMUP_SEC > 0 )); then
  if [[ -n "${DURATION_SEC}" ]] && (( DURATION_SEC <= WARMUP_SEC )); then
    echo "Error: --duration-sec (${DURATION_SEC}s) must exceed --warmup-sec (${WARMUP_SEC}s) so steady-state frames remain." >&2
    exit 1
  fi
  CLIP_DURATION_SEC=""
  if command -v ffprobe >/dev/null 2>&1; then
    CLIP_DURATION_SEC="$(ffprobe -v error -show_entries format=duration -of default=noprint_wrappers=1:nokey=1 "${VIDEO_PATH}" 2>/dev/null | head -n1 || true)"
  elif command -v gst-discoverer-1.0 >/dev/null 2>&1; then
    RAW_DUR="$(gst-discoverer-1.0 "${VIDEO_PATH}" 2>/dev/null | awk -F': ' '/Duration:/{print $2; exit}' || true)"
    if [[ "${RAW_DUR}" =~ ^[0-9]+:[0-9]+:[0-9]+(\.[0-9]+)?$ ]]; then
      CLIP_DURATION_SEC="$(awk -F: '{printf "%.6f", ($1 * 3600) + ($2 * 60) + $3}' <<< "${RAW_DUR}")"
    elif [[ "${RAW_DUR}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
      CLIP_DURATION_SEC="${RAW_DUR}"
    fi
  fi
  if [[ -n "${CLIP_DURATION_SEC}" ]] && [[ "${CLIP_DURATION_SEC}" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    TOO_SHORT="$(awk -v d="${CLIP_DURATION_SEC}" -v w="${WARMUP_SEC}" 'BEGIN { print (d <= w) ? 1 : 0 }')"
    if [[ "${TOO_SHORT}" == "1" ]]; then
      echo "Error: clip duration (${CLIP_DURATION_SEC}s) is <= warmup period (${WARMUP_SEC}s); zero steady-state frames would remain." >&2
      exit 1
    fi
  fi
fi

mkdir -p "${OUT_DIR}"
OUT_DIR="$(cd "${OUT_DIR}" && pwd)"

TMP_ROOT="$(mktemp -d "${TMPDIR:-/tmp}/edgealpr_bench.XXXXXX")"
cleanup() {
  rm -rf "${TMP_ROOT}"
}
trap cleanup EXIT

# Collect hardware and software metadata once per invocation
CPU_MODEL="$(awk -F': *' '/^(Model|model name)[[:space:]]*:/ {print $2; exit}' /proc/cpuinfo || uname -p)"
CPU_CORES="$(nproc)"
RAM_MB="$(awk '/^MemTotal:/ {printf "%d", int($2 / 1024); exit}' /proc/meminfo)"
OS_NAME="$(awk -F= '/^PRETTY_NAME=/{gsub(/^"|"$/, "", $2); print $2; exit}' /etc/os-release 2>/dev/null || uname -s)"
KERNEL_VER="$(uname -r)"
COMPILER_VER="$(c++ --version 2>/dev/null | head -n1 || echo "unknown")"
ORT_VER="$(readlink -f "${ONNXRUNTIME_ROOT}" 2>/dev/null | xargs basename || echo "unknown")"
GST_VER="$(pkg-config --modversion gstreamer-1.0 2>/dev/null || echo "unknown")"
GIT_COMMIT="${GIT_COMMIT:-$(git -C "${REPO_ROOT}" rev-parse --short HEAD 2>/dev/null || echo "unknown")}"
REPRO_CMD="./scripts/bench.sh --config $(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${CONFIG_PATH}" "${REPO_ROOT}") --video $(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${VIDEO_PATH}" "${REPO_ROOT}") --backend ${BACKEND} --warmup-sec ${WARMUP_SEC} --intra-op-threads ${INTRA_OP_THREADS}"
if [[ -n "${GROUND_TRUTH_PATH}" ]]; then
  REPRO_CMD="${REPRO_CMD} --ground-truth $(python3 -c 'import os,sys; print(os.path.relpath(sys.argv[1], sys.argv[2]))' "${GROUND_TRUTH_PATH}" "${REPO_ROOT}")"
fi
if [[ -n "${DURATION_SEC}" ]]; then
  REPRO_CMD="${REPRO_CMD} --duration-sec ${DURATION_SEC}"
fi

calc_cpu_per_core_json() {
  local before_file="$1"
  local after_file="$2"
  awk '
    NR == FNR {
      if ($1 ~ /^cpu[0-9]*$/) {
        total[$1] = $2 + $3 + $4 + $5 + $6 + $7 + $8 + $9
        idle[$1] = $5 + $6
      }
      next
    }
    $1 ~ /^cpu[0-9]*$/ {
      dt = ($2 + $3 + $4 + $5 + $6 + $7 + $8 + $9) - total[$1]
      di = ($5 + $6) - idle[$1]
      pct = (dt > 0) ? ((dt - di) / dt) * 100.0 : 0.0
      if (pct < 0.0) pct = 0.0
      if (pct > 100.0) pct = 100.0
      printf "%s %.4f\n", $1, pct
    }
  ' "${before_file}" "${after_file}"
}

SCHEMA_PATH="${REPO_ROOT}/contracts/external-outputs/log_record.schema.json"

for MODE in on off; do
  MODE_DIR="${TMP_ROOT}/mode_${MODE}"
  mkdir -p "${MODE_DIR}"

  # 1. Untimed warm-up pass (excluded from all steady-state statistics)
  if (( WARMUP_SEC > 0 )); then
    WARMUP_CFG="${MODE_DIR}/config_warmup.json"
    WARMUP_LOG="${MODE_DIR}/warmup_plates.jsonl"
    WARMUP_METRICS="${MODE_DIR}/warmup_metrics.json"
    python3 -c '
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
cfg.setdefault("ocr", {})["gating"] = sys.argv[2]
cap = cfg.get("capture", cfg.get("camera", {}))
cap["source"] = "file"
cap["file_path"] = sys.argv[3]
cap["loop"] = True
cfg["model_package_path"] = sys.argv[4]
cfg.setdefault("logging", {})["path"] = sys.argv[5]
open(sys.argv[6], "w", encoding="utf-8").write(json.dumps(cfg, indent=2) + "\n")
' "${CONFIG_PATH}" "${MODE}" "${VIDEO_PATH}" "${MODEL_PKG_PATH}" "${WARMUP_LOG}" "${WARMUP_CFG}"

    "${ENGINE_BIN}" \
      --config "${WARMUP_CFG}" \
      --intra-op-threads "${INTRA_OP_THREADS}" \
      --duration-sec "${WARMUP_SEC}" \
      --metrics-json "${WARMUP_METRICS}" >/dev/null 2>&1
    rm -f "${WARMUP_LOG}"* "${WARMUP_METRICS}"
  fi

  # 2. Measured steady-state run
  MEAS_CFG="${MODE_DIR}/config_measured.json"
  MEAS_LOG="${MODE_DIR}/plates.jsonl"
  MEAS_METRICS="${MODE_DIR}/engine_metrics.json"
  MEAS_STDERR="${MODE_DIR}/engine_stderr.log"

  python3 -c '
import json, sys
cfg = json.load(open(sys.argv[1], encoding="utf-8"))
cfg.setdefault("ocr", {})["gating"] = sys.argv[2]
cap = cfg.get("capture", cfg.get("camera", {}))
cap["source"] = "file"
cap["file_path"] = sys.argv[3]
cap["loop"] = False
cfg["model_package_path"] = sys.argv[4]
cfg.setdefault("logging", {})["path"] = sys.argv[5]
open(sys.argv[6], "w", encoding="utf-8").write(json.dumps(cfg, indent=2) + "\n")
' "${CONFIG_PATH}" "${MODE}" "${VIDEO_PATH}" "${MODEL_PKG_PATH}" "${MEAS_LOG}" "${MEAS_CFG}"

  ENGINE_ARGS=(
    --config "${MEAS_CFG}"
    --intra-op-threads "${INTRA_OP_THREADS}"
    --metrics-json "${MEAS_METRICS}"
  )
  if [[ -n "${DURATION_SEC}" ]]; then
    ENGINE_ARGS+=(--duration-sec "${DURATION_SEC}")
  fi

  STAT_BEFORE="${MODE_DIR}/proc_stat_before.txt"
  STAT_AFTER="${MODE_DIR}/proc_stat_after.txt"
  cp /proc/stat "${STAT_BEFORE}"

  "${ENGINE_BIN}" "${ENGINE_ARGS[@]}" > /dev/null 2> "${MEAS_STDERR}" &
  ENGINE_PID=$!

  PEAK_VMHWM_KB=0
  while kill -0 "${ENGINE_PID}" 2>/dev/null; do
    if [[ -r "/proc/${ENGINE_PID}/status" ]]; then
      CUR_HWM="$(awk '/^VmHWM:/ {print $2; exit}' "/proc/${ENGINE_PID}/status" 2>/dev/null || true)"
      if [[ -n "${CUR_HWM}" ]] && [[ "${CUR_HWM}" =~ ^[0-9]+$ ]] && (( CUR_HWM > PEAK_VMHWM_KB )); then
        PEAK_VMHWM_KB="${CUR_HWM}"
      fi
    fi
    sleep 0.05
  done

  set +e
  wait "${ENGINE_PID}"
  ENGINE_RC=$?
  set -e
  cp /proc/stat "${STAT_AFTER}"

  if (( ENGINE_RC != 0 )); then
    echo "Error: edgealpr_engine failed in gating=${MODE} (rc=${ENGINE_RC}):" >&2
    cat "${MEAS_STDERR}" >&2
    exit "${ENGINE_RC}"
  fi

  CPU_RATES_FILE="${MODE_DIR}/cpu_rates.txt"
  calc_cpu_per_core_json "${STAT_BEFORE}" "${STAT_AFTER}" > "${CPU_RATES_FILE}"

  OUT_JSON="${OUT_DIR}/bench_${HOST_NAME}_${BACKEND}_gating-${MODE}.json"
  TS_UTC="$(date -u +%Y-%m-%dT%H:%M:%SZ)"

  python3 - \
    "${MEAS_METRICS}" \
    "${CPU_RATES_FILE}" \
    "${MEAS_LOG}" \
    "${SCHEMA_PATH}" \
    "${GROUND_TRUTH_PATH}" \
    "${OUT_JSON}" \
    "${HOST_NAME}" \
    "${HOST_ARCH}" \
    "${BACKEND}" \
    "${MODE}" \
    "${TS_UTC}" \
    "${REPRO_CMD}" \
    "${CPU_MODEL}" \
    "${CPU_CORES}" \
    "${RAM_MB}" \
    "${OS_NAME}" \
    "${KERNEL_VER}" \
    "${COMPILER_VER}" \
    "${ORT_VER}" \
    "${GST_VER}" \
    "${GIT_COMMIT}" \
    "${VIDEO_PATH}" \
    "${WARMUP_SEC}" \
    "${PEAK_VMHWM_KB}" <<'PY'
import glob, json, math, re, sys
from pathlib import Path

(
    metrics_path,
    cpu_rates_path,
    meas_log_path,
    schema_path,
    gt_path,
    out_json_path,
    host_name,
    cpu_arch,
    backend,
    gating_mode,
    ts_utc,
    repro_cmd,
    cpu_model,
    cpu_cores,
    ram_mb,
    os_name,
    kernel_ver,
    compiler_ver,
    ort_ver,
    gst_ver,
    git_commit,
    video_path,
    warmup_sec,
    peak_vmhwm_kb,
) = sys.argv[1:]

engine = json.loads(Path(metrics_path).read_text(encoding="utf-8"))
frames = engine["frames"]
if frames["processed"] <= 0:
    raise SystemExit(f"Error: gating={gating_mode} processed 0 frames after warm-up")
if not frames["accounting_ok"]:
    raise SystemExit(f"Error: gating={gating_mode} failed frame accounting invariant")
wall_sec = float(engine["process_timing"]["wall_time_sec"])
if wall_sec <= 0.0:
    raise SystemExit(f"Error: gating={gating_mode} recorded non-positive wall_time_sec={wall_sec}")

cpu_time_sec = float(engine["process_timing"]["cpu_time_sec"])
sustained_fps = float(frames["processed"]) / wall_sec
process_cpu_pct = (cpu_time_sec / wall_sec) * 100.0

host_cpu_total = 0.0
per_core = []
for line in Path(cpu_rates_path).read_text(encoding="utf-8").splitlines():
    parts = line.split()
    if len(parts) != 2:
        continue
    name, val = parts[0], float(parts[1])
    if name == "cpu":
        host_cpu_total = round(val, 2)
    elif name.startswith("cpu") and name[3:].isdigit():
        per_core.append({"core": int(name[3:]), "util_pct": round(val, 2)})
per_core.sort(key=lambda c: c["core"])
if not per_core:
    raise SystemExit("Error: failed to sample per-core CPU utilization from /proc/stat")

vmhwm_int = int(peak_vmhwm_kb)
if vmhwm_int > 0:
    peak_rss_kb = vmhwm_int
    peak_rss_source = "proc_status_vmhwm"
else:
    peak_rss_kb = int(engine["memory_rss_kb"]["end_kb"])
    peak_rss_source = "engine_end_rss_fallback"

def to_ms(lat_obj: dict) -> dict:
    return {
        "count": int(lat_obj["count"]),
        "min": round(float(lat_obj["min_us"]) / 1000.0, 4),
        "p50": round(float(lat_obj["p50_us"]) / 1000.0, 4),
        "p95": round(float(lat_obj["p95_us"]) / 1000.0, 4),
        "p99": round(float(lat_obj["p99_us"]) / 1000.0, 4),
        "max": round(float(lat_obj["max_us"]) / 1000.0, 4),
    }

schema = json.loads(Path(schema_path).read_text(encoding="utf-8"))
def check_schema(doc, sch, path="$"):
    errs = []
    t = sch.get("type")
    if t == "object" and not isinstance(doc, dict):
        return [f"{path}: expected object"]
    if t == "string" and not isinstance(doc, str):
        return [f"{path}: expected string"]
    if t == "integer" and (isinstance(doc, bool) or not isinstance(doc, int)):
        return [f"{path}: expected integer"]
    if t == "number" and (isinstance(doc, bool) or not isinstance(doc, (int, float)) or not math.isfinite(doc)):
        return [f"{path}: expected finite number"]
    if "enum" in sch and doc not in sch["enum"]:
        errs.append(f"{path}: {doc!r} not in {sch['enum']}")
    if isinstance(doc, str):
        if "minLength" in sch and len(doc) < sch["minLength"]:
            errs.append(f"{path}: len < {sch['minLength']}")
        if "maxLength" in sch and len(doc) > sch["maxLength"]:
            errs.append(f"{path}: len > {sch['maxLength']}")
        if "pattern" in sch and re.fullmatch(sch["pattern"], doc) is None:
            errs.append(f"{path}: pattern mismatch")
    if not isinstance(doc, bool) and isinstance(doc, (int, float)):
        if "minimum" in sch and doc < sch["minimum"]:
            errs.append(f"{path}: < {sch['minimum']}")
        if "maximum" in sch and doc > sch["maximum"]:
            errs.append(f"{path}: > {sch['maximum']}")
    if isinstance(doc, dict):
        for req in sch.get("required", []):
            if req not in doc:
                errs.append(f"{path}: missing {req}")
        props = sch.get("properties", {})
        for k, v in doc.items():
            if k in props:
                errs.extend(check_schema(v, props[k], f"{path}.{k}"))
            elif sch.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected {k}")
    return errs

log_files = [Path(meas_log_path)] + sorted(Path(p) for p in glob.glob(f"{meas_log_path}.*"))
valid_lines = 0
observed = []
for lf in log_files:
    if not lf.exists():
        continue
    for idx, raw in enumerate(lf.read_text(encoding="utf-8").splitlines(), 1):
        s = raw.strip()
        if not s:
            continue
        doc = json.loads(s)
        errs = check_schema(doc, schema)
        if errs:
            raise SystemExit(f"JSONL schema violation {lf}:{idx}: {errs}")
        valid_lines += 1
        if isinstance(doc.get("plate_text"), str):
            observed.append(doc["plate_text"])

accuracy = None
if gt_path:
    gt_data = json.loads(Path(gt_path).read_text(encoding="utf-8"))
    gt_list = gt_data["plates"] if isinstance(gt_data, dict) else gt_data
    gt_plates = [str(p) for p in gt_list]
    obs_set = set(observed)
    matched = sum(1 for p in gt_plates if p in obs_set)
    total = len(gt_plates)
    accuracy = {
        "matched": matched,
        "total": total,
        "rate": round((matched / total), 4) if total > 0 else 0.0,
        "observed_plates": sorted(obs_set),
    }

lat_src = engine["latency_us"]
alpr = engine["alpr"]
out_doc = {
    "schema_type": "benchmark_run",
    "schema_version": "1.0.0",
    "host_name": host_name,
    "cpu_arch": cpu_arch,
    "backend": backend,
    "gating_mode": gating_mode,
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
    "clip": {
        "path": video_path,
        "name": Path(video_path).name,
        "ground_truth_path": gt_path or None,
    },
    "warmup": {
        "warmup_sec": int(warmup_sec),
        "method": "untimed_warmup_pass_discarded" if int(warmup_sec) > 0 else "none",
    },
    "metrics": {
        "frames_produced": int(frames["produced"]),
        "frames_processed": int(frames["processed"]),
        "sustained_fps": round(sustained_fps, 2),
        "wall_time_sec": round(wall_sec, 4),
        "cpu_time_sec": round(cpu_time_sec, 4),
        "process_cpu_pct": round(process_cpu_pct, 2),
        "host_cpu_total_pct": host_cpu_total,
        "cpu_per_core_pct": per_core,
        "peak_rss_kb": peak_rss_kb,
        "peak_rss_source": peak_rss_source,
        "latency_ms": {
            "end_to_end": to_ms(lat_src["end_to_end"]),
            "stage1_capture": to_ms(lat_src["stage1_capture"]),
            "stage2_inference": to_ms(lat_src["stage2_inference"]),
            "stage3_output": to_ms(lat_src["stage3_output"]),
        },
        "drops": {
            "total": int(frames["dropped_total"]),
            "pool_exhausted": int(frames["dropped_pool_exhausted"]),
            "q1_overflow": int(frames["dropped_q1_overflow"]),
            "infer_error": int(frames["dropped_infer_error"]),
            "q2_overflow": int(frames["dropped_q2_overflow"]),
            "output_error": int(frames["dropped_output_error"]),
            "shutdown": int(frames["dropped_shutdown"]),
            "tracks_capacity": int(alpr["tracks_dropped_capacity"]),
            "log_queue": int(engine["log_writer"]["records_dropped"]),
        },
        "ocr": {
            "calls": int(alpr["ocr_calls"]),
            "frames_processed": int(frames["processed"]),
            "calls_per_frame": round(float(alpr["ocr_calls_per_frame"]), 6),
        },
        "accuracy": accuracy,
        "jsonl_valid_lines": valid_lines,
    },
}
Path(out_json_path).write_text(json.dumps(out_doc, indent=2) + "\n", encoding="utf-8")
e2e_p50 = out_doc["metrics"]["latency_ms"]["end_to_end"]["p50"]
print(
    f"[bench] host={host_name} backend={backend} gating={gating_mode} "
    f"fps={sustained_fps:.2f} e2e_p50={e2e_p50:.3f}ms "
    f"ocr={alpr['ocr_calls']}/{frames['processed']} rss={peak_rss_kb}kB ({peak_rss_source}) -> {out_json_path}"
)
PY
done

#!/usr/bin/env bash
# Keep gpu-burn-light (~75% SM) alive on idle L40S GPUs; yield to real jobs.
#
# No PAUSE file — burn restarts whenever it dies and the GPU is not busy with
# foreign work. Optional idle streak before first start (default 60s).
#
# Usage (gl054 / wrap node):
#   nohup bash scripts/watch_gpu_util_gpu_burn.sh \
#     >> logs/local/gpu_util_watchdog.log 2>&1 &
#   echo $! > logs/local/gpu_util_watchdog.pid
#
# Environment:
#   BURN_ROOT            default ${SCRATCH}/cofolding-boltzmann
#   GPU_BURN_GPUS        default 0,1
#   POLL_SEC             default 30
#   IDLE_DURATION_SEC    default 60 (first start after this much idle)
#   IDLE_UTIL_MAX        default 5
#   BUSY_UTIL_MIN        default 20  (foreign job; do not start/restart burn)
#   GPU_BURN_TARGET_UTIL default 75
#   GPU_BURN_MAX_VRAM_MB default 512
#   GPU_BURN_PIXI_ENV    default gpu-light
#   START_IMMEDIATE=1    skip idle timer on first boot (default 1)
#   DRY_RUN=1
#   --once

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TPS_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

SCRATCH="${SCRATCH:-/scratch/${USER}}"
BURN_ROOT="${BURN_ROOT:-${SCRATCH}/cofolding-boltzmann}"
POLL_SEC="${POLL_SEC:-30}"
IDLE_DURATION_SEC="${IDLE_DURATION_SEC:-60}"
IDLE_UTIL_MAX="${IDLE_UTIL_MAX:-5}"
BUSY_UTIL_MIN="${BUSY_UTIL_MIN:-20}"
GPU_BURN_GPUS="${GPU_BURN_GPUS:-0,1}"
GPU_BURN_TARGET_UTIL="${GPU_BURN_TARGET_UTIL:-75}"
GPU_BURN_MAX_VRAM_MB="${GPU_BURN_MAX_VRAM_MB:-512}"
GPU_BURN_PIXI_ENV="${GPU_BURN_PIXI_ENV:-gpu-light}"
START_IMMEDIATE="${START_IMMEDIATE:-1}"
DRY_RUN="${DRY_RUN:-0}"
ONCE="${ONCE:-0}"

LOG_DIR="${TPS_ROOT}/logs/local"
WATCH_LOG="${LOG_DIR}/gpu_util_watchdog.log"
LOCK_FILE="${LOG_DIR}/gpu_util_watchdog.lock"
STATE_FILE="${LOG_DIR}/gpu_util_watchdog_state.json"

mkdir -p "${LOG_DIR}"

if [[ ! -f "${BURN_ROOT}/scripts/lib/gpu_burn.sh" ]]; then
  echo "ERROR: missing ${BURN_ROOT}/scripts/lib/gpu_burn.sh" >&2
  exit 1
fi

export ROOT="${BURN_ROOT}"
export GPU_BURN_LOG_DIR="${BURN_ROOT}/logs/gpu_burn"
mkdir -p "${GPU_BURN_LOG_DIR}"
# Never block burn on this node.
rm -f "${GPU_BURN_LOG_DIR}/PAUSE"

# shellcheck source=/dev/null
source "${BURN_ROOT}/scripts/lib/gpu_burn.sh"

log() {
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') [gpu-util-watch] $*"
}

acquire_lock() {
  if [[ -f "${LOCK_FILE}" ]]; then
    local old_pid
    old_pid="$(cat "${LOCK_FILE}" 2>/dev/null || true)"
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
      log "already running (pid=${old_pid}); exiting"
      exit 0
    fi
  fi
  echo $$ > "${LOCK_FILE}"
}

release_lock() {
  rm -f "${LOCK_FILE}"
}

parse_gpu_list() {
  local raw="$1"
  GPU_LIST=()
  local gpu
  IFS=',' read -r -a _parts <<< "${raw}"
  for gpu in "${_parts[@]}"; do
    gpu="${gpu// /}"
    [[ -n "${gpu}" ]] && GPU_LIST+=("${gpu}")
  done
}

idle_seconds_get() {
  local gpu="$1"
  python3 - "${STATE_FILE}" "${gpu}" <<'PY'
import json, sys
from pathlib import Path

path, gpu = sys.argv[1:3]
try:
    data = json.loads(Path(path).read_text())
except FileNotFoundError:
    print("0")
    raise SystemExit(0)
print(int(data.get("gpus", {}).get(gpu, {}).get("idle_seconds", 0)))
PY
}

idle_seconds_set() {
  local gpu="$1"
  local seconds="$2"
  local status="${3:-idle}"
  python3 - "${STATE_FILE}" "${gpu}" "${seconds}" "${status}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

path, gpu, seconds, status = sys.argv[1:5]
p = Path(path)
data = {}
if p.is_file():
    data = json.loads(p.read_text())
gpus = data.setdefault("gpus", {})
entry = gpus.setdefault(gpu, {})
entry["idle_seconds"] = int(seconds)
entry["status"] = status
entry["updated_utc"] = datetime.now(timezone.utc).isoformat()
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(data, indent=2) + "\n")
PY
}

_burn_alive() {
  local gpu="$1"
  local pid
  pid="$(gpu_burn_find_pid "${gpu}" 2>/dev/null || true)"
  [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null && gpu_burn_cmdline_ok "${pid}" "${gpu}"
}

_gpu_compute_pids() {
  local gpu="$1"
  nvidia-smi --query-compute-apps=pid --format=csv,noheader -i "${gpu}" 2>/dev/null \
    | sed '/^$/d' | tr -d ' ' || true
}

_has_foreign_work() {
  local gpu="$1"
  local pid cmdline
  for pid in $(_gpu_compute_pids "${gpu}"); do
    [[ -z "${pid}" ]] && continue
    cmdline="$(_gpu_burn_read_cmdline "${pid}")"
    [[ "${cmdline}" == *"gpu_burn.py"* ]] && continue
    return 0
  done
  return 1
}

_start_burn() {
  local gpu="$1"
  local reason="$2"
  log "[gpu${gpu}] ${reason} — starting gpu-burn-light target=${GPU_BURN_TARGET_UTIL}%"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "[gpu${gpu}] DRY_RUN: would start gpu-burn"
    return 0
  fi
  # Science jobs often export CUDA_VISIBLE_DEVICES; gpu-burn needs the real index.
  unset CUDA_VISIBLE_DEVICES
  local pid
  pid="$(gpu_burn_start_device "${gpu}" "util_watch" || true)"
  if [[ -n "${pid}" ]]; then
    log "[gpu${gpu}] started pid=${pid}"
    idle_seconds_set "${gpu}" 0 "burn_active"
  else
    log "[gpu${gpu}] ERROR: gpu_burn_start_device failed (see ${GPU_BURN_LOG_DIR}/gpu_burn_device${gpu}.log)"
    idle_seconds_set "${gpu}" 0 "start_failed"
  fi
}

watch_tick() {
  local gpu_line
  gpu_line="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo "n/a")"
  log "tick host=$(hostname) gpus=${GPU_BURN_GPUS} | ${gpu_line}"

  parse_gpu_list "${GPU_BURN_GPUS}"
  local gpu util pid idle_sec foreign_busy
  for gpu in "${GPU_LIST[@]}"; do
    if _has_foreign_work "${gpu}"; then
      pid="$(gpu_burn_find_pid "${gpu}" 2>/dev/null || true)"
      idle_seconds_set "${gpu}" 0 "science"
      if [[ -n "${pid}" ]]; then
        log "[gpu${gpu}] science job on GPU — stopping burn pid=${pid}"
        [[ "${DRY_RUN}" != "1" ]] && gpu_burn_stop_device "${gpu}"
      else
        log "[gpu${gpu}] science job on GPU (no burn)"
      fi
      continue
    fi

    util="$(gpu_burn_query_util "${gpu}")"
    [[ -z "${util}" ]] && util=0
    util="${util// /}"

    pid="$(gpu_burn_find_pid "${gpu}" 2>/dev/null || true)"
    foreign_busy=0
    if (( util > BUSY_UTIL_MIN )); then
      if [[ -n "${pid}" ]] && gpu_burn_cmdline_ok "${pid}" "${gpu}"; then
        idle_seconds_set "${gpu}" 0 "burn_active"
        log "[gpu${gpu}] burn active pid=${pid} sm=${util}%"
        continue
      fi
      foreign_busy=1
      idle_seconds_set "${gpu}" 0 "busy"
      if [[ -n "${pid}" ]]; then
        log "[gpu${gpu}] foreign sm=${util}% — stopping stray burn pid=${pid}"
        [[ "${DRY_RUN}" != "1" ]] && gpu_burn_stop_device "${gpu}"
      else
        log "[gpu${gpu}] foreign sm=${util}% (no burn)"
      fi
      continue
    fi

    if _burn_alive "${gpu}"; then
      idle_seconds_set "${gpu}" 0 "burn_active"
      log "[gpu${gpu}] burn ok pid=${pid} sm=${util}%"
      continue
    fi

    if [[ -n "${pid}" ]]; then
      log "[gpu${gpu}] dead/stale burn pid=${pid} sm=${util}% — restarting"
      [[ "${DRY_RUN}" != "1" ]] && gpu_burn_stop_device "${gpu}"
      _start_burn "${gpu}" "restart"
      continue
    fi

    if (( util <= IDLE_UTIL_MAX )); then
      idle_sec="$(idle_seconds_get "${gpu}")"
      idle_sec=$((idle_sec + POLL_SEC))
      idle_seconds_set "${gpu}" "${idle_sec}" "idle"
    else
      idle_sec=0
      idle_seconds_set "${gpu}" 0 "warm"
    fi

    if [[ "${START_IMMEDIATE}" == "1" ]] || (( idle_sec >= IDLE_DURATION_SEC )); then
      _start_burn "${gpu}" "idle ${idle_sec}s sm=${util}%"
    else
      log "[gpu${gpu}] idle sm=${util}% streak=${idle_sec}/${IDLE_DURATION_SEC}s"
    fi
  done
}

main() {
  if [[ "${1:-}" == "-h" || "${1:-}" == "--help" ]]; then
    echo "Usage: bash scripts/watch_gpu_util_gpu_burn.sh [--once]"
    exit 0
  fi
  if [[ "${1:-}" == "--once" ]]; then
    ONCE=1
  fi

  exec >> "${WATCH_LOG}" 2>&1
  log "starting burn_root=${BURN_ROOT} poll=${POLL_SEC}s idle=${IDLE_DURATION_SEC}s immediate=${START_IMMEDIATE}"
  acquire_lock
  trap release_lock EXIT

  if [[ "${ONCE}" == "1" ]]; then
    watch_tick
    exit 0
  fi

  while true; do
    watch_tick || log "tick failed (continuing)"
    sleep "${POLL_SEC}"
  done
}

main "$@"

#!/usr/bin/env bash
# Keep gpu-burn alive on configured GPUs (watchdog + low-util restart).
#
# Usage (from repo root):
#   nohup bash scripts/monitor_gpu_burn.sh >> logs/gpu_burn/monitor.log 2>&1 &
#
# One-shot health check:
#   bash scripts/monitor_gpu_burn.sh --once
#
# Pause is opt-in only (wrap jobs never create PAUSE files):
#   GPU_BURN_ALLOW_PAUSE=1 touch logs/gpu_burn/PAUSE
#
# Environment:
#   GPU_BURN_GPUS=0,1
#   GPU_BURN_TARGET_UTIL=100
#   GPU_BURN_MAX_VRAM_MB=0
#   GPU_BURN_PIXI_ENV=default
#   GPU_BURN_ALLOW_PAUSE=0
#   GPU_BURN_MONITOR_PAUSE=logs/gpu_burn/PAUSE
#   GPU_BURN_SKIP_GPUS=1
#   INTERVAL_SEC=60
#   MAX_RESTARTS_PER_HOUR=5
#   LOW_UTIL_THRESHOLD=50
#   LOW_UTIL_STREAK=3
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

source "${ROOT}/scripts/lib/gpu_burn.sh"

INTERVAL_SEC="${INTERVAL_SEC:-60}"
MAX_RESTARTS_PER_HOUR="${MAX_RESTARTS_PER_HOUR:-5}"
LOW_UTIL_THRESHOLD="${LOW_UTIL_THRESHOLD:-50}"
LOW_UTIL_STREAK="${LOW_UTIL_STREAK:-3}"
GPU_BURN_GPUS="${GPU_BURN_GPUS:-0,1}"
GPU_BURN_ALLOW_PAUSE="${GPU_BURN_ALLOW_PAUSE:-0}"
GPU_BURN_MONITOR_PAUSE="${GPU_BURN_MONITOR_PAUSE:-${ROOT}/logs/gpu_burn/PAUSE}"
GPU_BURN_SKIP_GPUS="${GPU_BURN_SKIP_GPUS:-}"

MON_LOG="${ROOT}/logs/gpu_burn/monitor.log"
STATE_FILE="${ROOT}/logs/gpu_burn/monitor_state.json"
LOCK_FILE="${ROOT}/logs/gpu_burn/monitor.lock"
mkdir -p "$(dirname "${MON_LOG}")"

acquire_monitor_lock() {
  if [[ -f "${LOCK_FILE}" ]]; then
    local old_pid
    old_pid="$(cat "${LOCK_FILE}" 2>/dev/null || true)"
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
      echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') monitor already running (pid=${old_pid}); exiting" | tee -a "${MON_LOG}"
      exit 0
    fi
  fi
  echo $$ > "${LOCK_FILE}"
}

release_monitor_lock() {
  rm -f "${LOCK_FILE}"
}

log() {
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') $*" | tee -a "${MON_LOG}"
}

parse_gpu_list() {
  local raw="$1"
  local gpu
  GPU_LIST=()
  IFS=',' read -r -a _parts <<< "${raw}"
  for gpu in "${_parts[@]}"; do
    gpu="${gpu// /}"
    [[ -n "${gpu}" ]] && GPU_LIST+=("${gpu}")
  done
}

gpu_is_skipped() {
  local gpu="$1"
  if [[ -n "${GPU_BURN_SKIP_GPUS}" ]]; then
    local skip
    IFS=',' read -r -a _skip_parts <<< "${GPU_BURN_SKIP_GPUS}"
    for skip in "${_skip_parts[@]}"; do
      skip="${skip// /}"
      [[ "${skip}" == "${gpu}" ]] && return 0
    done
  fi
  return 1
}

monitor_paused() {
  if [[ "${GPU_BURN_ALLOW_PAUSE}" != "1" ]]; then
    return 1
  fi
  [[ -f "${GPU_BURN_MONITOR_PAUSE}" ]]
}

state_get() {
  local gpu="$1"
  local field="$2"
  python3 - "${STATE_FILE}" "${gpu}" "${field}" <<'PY'
import json, sys
path, gpu, field = sys.argv[1:4]
try:
    with open(path) as f:
        data = json.load(f)
except FileNotFoundError:
    print("")
    raise SystemExit(0)
entry = data.get("gpus", {}).get(gpu, {})
print(entry.get(field, ""))
PY
}

state_set() {
  local gpu="$1"
  local field="$2"
  local value="$3"
  python3 - "${STATE_FILE}" "${gpu}" "${field}" "${value}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

path, gpu, field, value = sys.argv[1:5]
data = {}
p = Path(path)
if p.is_file():
    data = json.loads(p.read_text())
gpus = data.setdefault("gpus", {})
entry = gpus.setdefault(gpu, {})
entry[field] = value
entry["updated_utc"] = datetime.now(timezone.utc).isoformat()
p.parent.mkdir(parents=True, exist_ok=True)
p.write_text(json.dumps(data, indent=2) + "\n")
PY
}

restart_count_for_hour() {
  local gpu="$1"
  local hour_key count last_hour
  hour_key="$(date -u '+%Y%m%d%H')"
  last_hour="$(state_get "${gpu}" "restart_hour")"
  count="$(state_get "${gpu}" "restart_count_hour")"
  [[ -z "${count}" ]] && count=0
  if [[ "${last_hour}" != "${hour_key}" ]]; then
    count=0
  fi
  printf '%s' "${count}"
}

restart_limit_reached() {
  local gpu="$1"
  local count
  count="$(restart_count_for_hour "${gpu}")"
  (( count >= MAX_RESTARTS_PER_HOUR ))
}

record_restart_attempt() {
  local gpu="$1"
  local now hour_key count
  now="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  hour_key="$(date -u '+%Y%m%d%H')"
  count="$(restart_count_for_hour "${gpu}")"
  count=$((count + 1))
  state_set "${gpu}" "restart_hour" "${hour_key}"
  state_set "${gpu}" "restart_count_hour" "${count}"
  state_set "${gpu}" "last_restart_utc" "${now}"
}

ensure_gpu_burn() {
  local gpu="$1"
  local reason="$2"
  local pid util streak

  pid="$(gpu_burn_find_pid "${gpu}" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && gpu_burn_cmdline_ok "${pid}" "${gpu}"; then
    util="$(gpu_burn_query_util "${gpu}")"
    streak="$(state_get "${gpu}" "low_util_streak")"
    [[ -z "${streak}" ]] && streak=0
    if [[ -n "${util}" ]] && (( $(printf '%.0f' "${util}") < LOW_UTIL_THRESHOLD )); then
      streak=$((streak + 1))
    else
      streak=0
    fi
    state_set "${gpu}" "low_util_streak" "${streak}"
    state_set "${gpu}" "status" "active"
    state_set "${gpu}" "pid" "${pid}"
    log "[gpu${gpu}] alive pid=${pid} sm=${util:-n/a}% low_util_streak=${streak}"
    if (( streak >= LOW_UTIL_STREAK )); then
      log "[gpu${gpu}] low SM util ${streak}x below ${LOW_UTIL_THRESHOLD}% — restarting (${reason}: hung?)"
      gpu_burn_stop_device "${gpu}"
      state_set "${gpu}" "low_util_streak" "0"
    else
      return 0
    fi
  elif [[ -n "${pid}" ]]; then
    log "[gpu${gpu}] mismatched cmdline pid=${pid} — restarting"
    gpu_burn_stop_device "${gpu}"
  else
    log "[gpu${gpu}] NOT RUNNING — starting (${reason})"
  fi

  if restart_limit_reached "${gpu}"; then
    local count
    count="$(restart_count_for_hour "${gpu}")"
    log "[gpu${gpu}] BLOCKED restart: ${count} restarts this hour (max ${MAX_RESTARTS_PER_HOUR}) — run --reset-block ${gpu}"
    state_set "${gpu}" "status" "blocked"
    return 1
  fi
  record_restart_attempt "${gpu}"

  pid="$(gpu_burn_start_device "${gpu}" "monitor" || true)"
  if [[ -z "${pid}" ]]; then
    log "[gpu${gpu}] ERROR: failed to start gpu-burn"
    state_set "${gpu}" "status" "start_failed"
    return 1
  fi
  log "[gpu${gpu}] started pid=${pid} (target ${GPU_BURN_TARGET_UTIL}%, max_vram_mb=${GPU_BURN_MAX_VRAM_MB})"
  state_set "${gpu}" "status" "restarted"
  state_set "${gpu}" "pid" "${pid}"
  state_set "${gpu}" "low_util_streak" "0"
  return 0
}

monitor_tick() {
  log "=== monitor tick (gpus=${GPU_BURN_GPUS}, target=${GPU_BURN_TARGET_UTIL}%, max_vram_mb=${GPU_BURN_MAX_VRAM_MB}) ==="
  local gpu_line
  gpu_line="$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null || echo "n/a")"
  log "GPU: ${gpu_line}"

  if monitor_paused; then
    log "monitor PAUSED (${GPU_BURN_MONITOR_PAUSE}); skipping ensure/restart"
    return 0
  fi

  parse_gpu_list "${GPU_BURN_GPUS}"
  local gpu
  for gpu in "${GPU_LIST[@]}"; do
    if gpu_is_skipped "${gpu}"; then
      log "[gpu${gpu}] skipped (GPU_BURN_SKIP_GPUS)"
      continue
    fi
    if [[ "$(state_get "${gpu}" "status")" == "blocked" ]]; then
      if restart_limit_reached "${gpu}"; then
        log "[gpu${gpu}] still BLOCKED — run: bash scripts/monitor_gpu_burn.sh --reset-block ${gpu}"
        continue
      fi
      state_set "${gpu}" "status" "reset"
      log "[gpu${gpu}] hourly restart budget cleared; resuming ensure"
    fi
    ensure_gpu_burn "${gpu}" "watchdog" || true
  done
}

stop_monitor() {
  local stop_burn="${1:-0}"
  if [[ -f "${LOCK_FILE}" ]]; then
    local mon_pid
    mon_pid="$(cat "${LOCK_FILE}" 2>/dev/null || true)"
    if [[ -n "${mon_pid}" ]] && kill -0 "${mon_pid}" 2>/dev/null; then
      kill "${mon_pid}" 2>/dev/null || true
      log "stopped monitor pid=${mon_pid}"
    fi
    rm -f "${LOCK_FILE}"
  fi
  if [[ "${stop_burn}" == "1" ]]; then
    parse_gpu_list "${GPU_BURN_GPUS}"
    local gpu
    for gpu in "${GPU_LIST[@]}"; do
      gpu_burn_stop_device "${gpu}"
      log "[gpu${gpu}] stopped gpu-burn"
    done
  fi
}

if [[ "${1:-}" == "--reset-block" ]]; then
  gpu="${2:-}"
  if [[ -z "${gpu}" ]]; then
    parse_gpu_list "${GPU_BURN_GPUS}"
    for gpu in "${GPU_LIST[@]}"; do
      state_set "${gpu}" "status" "reset"
      state_set "${gpu}" "restart_count_hour" "0"
      state_set "${gpu}" "restart_hour" ""
      state_set "${gpu}" "low_util_streak" "0"
      log "[gpu${gpu}] monitor block cleared"
    done
  else
    state_set "${gpu}" "status" "reset"
    state_set "${gpu}" "restart_count_hour" "0"
    state_set "${gpu}" "restart_hour" ""
    state_set "${gpu}" "low_util_streak" "0"
    log "[gpu${gpu}] monitor block cleared"
  fi
  exit 0
fi

if [[ "${1:-}" == "--stop" ]]; then
  stop_burn=0
  if [[ "${2:-}" == "--stop-burn" ]]; then
    stop_burn=1
  fi
  stop_monitor "${stop_burn}"
  exit 0
fi

if [[ "${1:-}" == "--once" ]]; then
  monitor_tick
  exit 0
fi

log "starting gpu-burn monitor (interval=${INTERVAL_SEC}s, gpus=${GPU_BURN_GPUS}, max_restarts/h=${MAX_RESTARTS_PER_HOUR})"
acquire_monitor_lock
trap release_monitor_lock EXIT
while true; do
  monitor_tick || log "monitor tick failed (continuing)"
  sleep "${INTERVAL_SEC}"
done

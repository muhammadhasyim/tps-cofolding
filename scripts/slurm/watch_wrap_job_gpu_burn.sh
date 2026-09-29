#!/usr/bin/env bash
# Wait for a SLURM wrap job (sleep infinity + in-job gpu-burn monitor), then verify health.
#
# Do NOT start the monitor from srun — Slurm kills it when the step exits.
#
# Usage:
#   JOB_ID=12345 nohup bash scripts/slurm/watch_wrap_job_gpu_burn.sh >> logs/gpu_burn/wrap_watch.log 2>&1 &

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

JOB_ID="${JOB_ID:-}"
POLL_SEC="${POLL_SEC:-120}"
GPU_BURN_GPUS="${GPU_BURN_GPUS:-0,1}"
GPU_BURN_TARGET_UTIL="${GPU_BURN_TARGET_UTIL:-100}"
GPU_BURN_MAX_VRAM_MB="${GPU_BURN_MAX_VRAM_MB:-0}"
GPU_BURN_PIXI_ENV="${GPU_BURN_PIXI_ENV:-default}"
DRY_RUN="${DRY_RUN:-0}"

LOG_DIR="${ROOT}/logs/gpu_burn"
WATCH_LOG="${LOG_DIR}/wrap_watch.log"
STATE_FILE="${LOG_DIR}/wrap_watch_state.json"
LOCK_FILE="${LOG_DIR}/wrap_watch.lock"

mkdir -p "${LOG_DIR}"

log() {
  echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') [watch job=${JOB_ID:-?}] $*" | tee -a "${WATCH_LOG}"
}

if [[ -z "${JOB_ID}" ]]; then
  echo "JOB_ID is required (e.g. JOB_ID=15746728)" >&2
  exit 1
fi

acquire_lock() {
  if [[ -f "${LOCK_FILE}" ]]; then
    local old_pid
    old_pid="$(cat "${LOCK_FILE}" 2>/dev/null || true)"
    if [[ -n "${old_pid}" ]] && kill -0 "${old_pid}" 2>/dev/null; then
      log "watcher already running (pid=${old_pid}); exiting"
      exit 0
    fi
  fi
  echo $$ > "${LOCK_FILE}"
}

release_lock() {
  rm -f "${LOCK_FILE}"
}

write_state() {
  local state="$1"
  local node="$2"
  local detail="${3:-}"
  python3 - "${STATE_FILE}" "${JOB_ID}" "${state}" "${node}" "${detail}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

path, job_id, state, node, detail = sys.argv[1:6]
data = {
    "job_id": job_id,
    "state": state,
    "node": node,
    "detail": detail,
    "updated_utc": datetime.now(timezone.utc).isoformat(),
}
Path(path).write_text(json.dumps(data, indent=2) + "\n")
PY
}

job_state_and_node() {
  squeue -h -j "${JOB_ID}" -o "%T %N" 2>/dev/null | head -1 || true
}

verify_gpu_burn_on_node() {
  local node="$1"
  local remote_cmd
  remote_cmd=$(cat <<EOF
set -euo pipefail
cd '${ROOT}'
export ROOT='${ROOT}'
export GPU_BURN_GPUS='${GPU_BURN_GPUS}'
export GPU_BURN_TARGET_UTIL='${GPU_BURN_TARGET_UTIL}'
export GPU_BURN_MAX_VRAM_MB='${GPU_BURN_MAX_VRAM_MB}'
export GPU_BURN_PIXI_ENV='${GPU_BURN_PIXI_ENV}'
echo "=== wrap gpu-burn verify on \$(hostname) job=${JOB_ID} ==="
echo "GPUs=${GPU_BURN_GPUS} target_util=${GPU_BURN_TARGET_UTIL}% max_vram_mb=${GPU_BURN_MAX_VRAM_MB}"
monitor_pid=""
if [[ -f logs/gpu_burn/monitor.lock ]]; then
  monitor_pid="\$(cat logs/gpu_burn/monitor.lock 2>/dev/null || true)"
fi
if [[ -n "\${monitor_pid}" ]] && kill -0 "\${monitor_pid}" 2>/dev/null; then
  echo "batch monitor alive pid=\${monitor_pid}"
else
  echo "ERROR: batch monitor NOT running (lock=\${monitor_pid:-missing})"
  echo "  Re-submit: bash scripts/slurm/submit_wrap_l40s_gpu_burn.sh"
fi
if [[ -f logs/gpu_burn/PAUSE ]]; then
  echo "NOTE: stale PAUSE file present (ignored unless GPU_BURN_ALLOW_PAUSE=1 on monitor)"
fi
nvidia-smi --query-gpu=index,name,utilization.gpu,memory.used --format=csv 2>/dev/null || true
pgrep -af "scripts/gpu_burn.py" || echo "no gpu_burn.py processes"
pgrep -af "scripts/monitor_gpu_burn.sh" || echo "no monitor_gpu_burn.sh processes"
tail -5 logs/gpu_burn/wrap_sbatch.log 2>/dev/null || true
EOF
)

  log "verifying gpu-burn on node=${node} via srun --jobid=${JOB_ID} --overlap (read-only)"
  if [[ "${DRY_RUN}" == "1" ]]; then
    log "DRY_RUN remote command:"
    printf '%s\n' "${remote_cmd}"
    return 0
  fi

  srun --jobid="${JOB_ID}" --overlap --nodes=1 --ntasks=1 --nodelist="${node}" \
    bash -lc "${remote_cmd}" >> "${WATCH_LOG}" 2>&1
}

log "starting wrap-job verify watcher (poll=${POLL_SEC}s, gpus=${GPU_BURN_GPUS}, target=${GPU_BURN_TARGET_UTIL}%)"
acquire_lock
trap release_lock EXIT

while true; do
  line="$(job_state_and_node)"
  state="$(echo "${line}" | awk '{print $1}')"
  node="$(echo "${line}" | awk '{print $2}')"

  if [[ -z "${state}" ]]; then
    log "job ${JOB_ID} no longer in queue (finished/cancelled?)"
    write_state "gone" "" ""
    exit 0
  fi

  if [[ "${state}" == "RUNNING" && -n "${node}" ]]; then
    log "job ${JOB_ID} RUNNING on ${node}"
    write_state "running" "${node}" ""
    verify_gpu_burn_on_node "${node}"
    write_state "verified" "${node}" "see wrap_watch.log"
    log "gpu-burn verify complete for job ${JOB_ID} on ${node}"
    exit 0
  fi

  reason="$(squeue -h -j "${JOB_ID}" -o "%r" 2>/dev/null | head -1 || true)"
  start_est="$(scontrol show job "${JOB_ID}" 2>/dev/null | awk -F= '/StartTime=/{print $2}' | awk '{print $1}')"
  log "state=${state:-unknown} reason=${reason:-n/a} est_start=${start_est:-n/a}"
  write_state "${state:-unknown}" "${node:-}" ""
  sleep "${POLL_SEC}"
done

#!/usr/bin/env bash
# Sidecar: if either L40S drops below 75% SM, start gpu-burn immediately.
# Does not touch the cofolding-boltzmann PAUSE file.
set -euo pipefail

BURN_ROOT="${BURN_ROOT:-/scratch/mh7373/cofolding-boltzmann}"
LOG="${LOG:-/scratch/mh7373/tps-cofolding/logs/local/confornet_vram_sweep/keepalive.log}"
POLL_SEC="${POLL_SEC:-20}"
MIN_UTIL="${MIN_UTIL:-75}"
mkdir -p "$(dirname "${LOG}")"

log() { echo "$(date -Is) $*" | tee -a "${LOG}"; }

_has_burn() {
  local gpu="$1"
  pgrep -af "scripts/gpu_burn.py --device ${gpu}" >/dev/null 2>&1
}

_start_burn() {
  local gpu="$1"
  log "util low on GPU ${gpu}; starting gpu_burn target=100"
  (
    cd "${BURN_ROOT}"
    # shellcheck source=/dev/null
    source scripts/pixi/env.sh
    env -u CUDA_VISIBLE_DEVICES nohup pixi run --frozen -e gpu-light python \
      scripts/gpu_burn.py --device "${gpu}" --max-vram-mb 512 --target-util 100 \
      >> "${BURN_ROOT}/logs/gpu_burn/gpu_burn_device${gpu}.log" 2>&1 &
  )
}

log "keepalive start poll=${POLL_SEC}s floor=${MIN_UTIL}%"
while true; do
  mapfile -t utils < <(nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits)
  for gpu in 0 1; do
    util="${utils[${gpu}]:-0}"
    util="${util// /}"
    if [[ ! "${util}" =~ ^[0-9]+$ ]]; then
      util=0
    fi
    if (( util < MIN_UTIL )); then
      if ! _has_burn "${gpu}"; then
        _start_burn "${gpu}"
      else
        log "GPU ${gpu} util=${util}% (burn already present)"
      fi
    fi
  done
  sleep "${POLL_SEC}"
done

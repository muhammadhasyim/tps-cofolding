#!/usr/bin/env bash
# Poll gl054 gate jobs every 5 minutes; restart or launch follow-ups.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG="${ROOT}/logs/local/gate_monitor.log"
INTERVAL_SEC="${INTERVAL_SEC:-300}"

mkdir -p "${ROOT}/logs/local"

log() { echo "$(date -u '+%Y-%m-%d %H:%M:%S UTC') [gate-monitor] $*" | tee -a "${LOG}"; }

_launch_of3p_bench() {
  if pgrep -f 'sweep_of3p_shoot_batch.py sweep' >/dev/null 2>&1; then
    return 0
  fi
  log "starting of3p_bench sweep on GPU0"
  cd "${ROOT}"
  export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
  export PYTHONUNBUFFERED=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
  export TPS_PHASE_TIMING=1
  nohup env CUDA_VISIBLE_DEVICES=0 pixi run --frozen -e of3p python scripts/sweep_of3p_shoot_batch.py sweep \
    --yaml data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_opes_composite_pt_metad.yaml \
    --batches 8 16 32 74 148 --rounds 5 --warmup 3 \
    --report-dir outputs/profile/of3p_pf0708 \
    >> logs/local/of3p_bench_sweep.log 2>&1 &
  echo $! > "${ROOT}/logs/local/of3p_bench.pid"
}

_check_of3p_bench() {
  local pidfile="${ROOT}/logs/local/of3p_bench.pid"
  if [[ ! -f "${pidfile}" ]]; then
    return 0
  fi
  local pid
  pid="$(cat "${pidfile}")"
  if kill -0 "${pid}" 2>/dev/null; then
    log "of3p_bench running pid=${pid}"
    return 0
  fi
  if grep -q 'Finished of3p bench sweep\|sweep complete' "${ROOT}/logs/local/of3p_bench_sweep.log" 2>/dev/null; then
    log "of3p_bench SUCCESS"
    rm -f "${pidfile}"
    return 0
  fi
  if tail -20 "${ROOT}/logs/local/of3p_bench_sweep.log" 2>/dev/null | grep -q 'failed (rc='; then
    log "of3p_bench ERROR — see logs/local/of3p_bench_sweep.log"
  fi
}

_check_sde_chignolin() {
  if [[ -f "${ROOT}/outputs/gates/sde_convergence/chignolin/verdict.json" ]]; then
    local verdict
    verdict="$(python3 -c "import json; print(json.load(open('${ROOT}/outputs/gates/sde_convergence/chignolin/verdict.json')).get('verdict','?'))" 2>/dev/null || echo '?')"
    log "chignolin sde gate verdict=${verdict}"
  fi
}

_tick() {
  log "tick host=$(hostname)"
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | while read -r line; do
    log "  gpu ${line}"
  done
  pgrep -af 'gpu_burn.py|check_sde|sweep_of3p|watch_gpu_util' 2>/dev/null | head -8 | while read -r line; do
    log "  proc ${line}"
  done || true
  _ensure_watchdog
  _check_sde_chignolin
  _check_of3p_bench
  if [[ -f "${ROOT}/outputs/profile/of3p_pf0708/summary.json" ]]; then
    log "of3p_bench summary.json present — gate complete"
  elif [[ ! -f "${ROOT}/logs/local/of3p_bench.pid" ]] \
      && ! pgrep -f 'sweep_of3p_shoot_batch.py sweep' >/dev/null 2>&1; then
    _launch_of3p_bench
  fi
}

_ensure_watchdog() {
  if pgrep -f 'watch_gpu_util_gpu_burn.sh' >/dev/null 2>&1; then
    return 0
  fi
  log "watchdog missing — restarting"
  cd "${ROOT}"
  rm -f logs/local/gpu_util_watchdog.lock
  nohup env -u CUDA_VISIBLE_DEVICES START_IMMEDIATE=1 IDLE_DURATION_SEC=0 \
    bash scripts/watch_gpu_util_gpu_burn.sh >> logs/local/gpu_util_watchdog.log 2>&1 &
  echo $! > logs/local/gpu_util_watchdog.pid
}

log "starting interval=${INTERVAL_SEC}s log=${LOG}"
while true; do
  _tick || log "tick failed (continuing)"
  sleep "${INTERVAL_SEC}"
done

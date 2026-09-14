#!/usr/bin/env bash
# Chain the three remaining local gates without an interactive monitor.
#
# GPU 0: PF0708 s100 (already running) → s400 → ablation_smoke if still pending
# GPU 1: PF0708 s200 (already running) → chignolin s256
# CPU:   PF0708 verdict after the two largest finished rungs have cv_samples.json
#        chignolin verdict after s256 writes its samples
#
# Does not relaunch of3p_bench or the old gate_monitor sweep.
set -u
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs/local/locks outputs/gates/sde_convergence/{pf0708,chignolin} outputs/ablation_smoke

LOG="${ROOT}/logs/local/local_remaining_gates.log"
STATE="${ROOT}/logs/local/local_remaining_gates.state"
SHOOT_BATCH="$(tr -d '[:space:]' < logs/local/pf0708_shoot_batch.txt 2>/dev/null || echo 32)"
S100_LAUNCH="${S100_LAUNCH_PID:-$(cat logs/local/pf0708_sde_s100.pid 2>/dev/null || true)}"
S200_LAUNCH="${S200_LAUNCH_PID:-$(cat logs/local/pf0708_sde_s200.pid 2>/dev/null || true)}"

log() { echo "$(date -Is) $*" | tee -a "${LOG}"; }
state() { echo "$*" >> "${STATE}"; echo "$*" >> "${LOG}"; }

wait_pid() {
  local pid="${1:-}"
  local label="${2:-pid}"
  if [[ -z "${pid}" ]]; then
    log "wait_pid ${label}: no pid, continuing"
    return 0
  fi
  if ! kill -0 "${pid}" 2>/dev/null; then
    log "wait_pid ${label}: ${pid} already gone"
    return 0
  fi
  log "wait_pid ${label}: ${pid}"
  while kill -0 "${pid}" 2>/dev/null; do
    sleep 30
  done
  log "wait_pid ${label}: ${pid} exited"
}

wait_no_match() {
  local pattern="$1"
  local label="$2"
  while pgrep -f "${pattern}" >/dev/null 2>&1; do
    sleep 30
  done
  log "wait_no_match ${label}: no process matches ${pattern}"
}

gpu_has_of3p() {
  local gpu="$1"
  nvidia-smi -i "${gpu}" --query-compute-apps=process_name --format=csv,noheader 2>/dev/null \
    | grep -q python
}

wait_gpu_idle() {
  local gpu="$1"
  local n=0
  while gpu_has_of3p "${gpu}"; do
    n=$((n + 1))
    if (( n % 20 == 0 )); then
      log "GPU ${gpu} still busy"
    fi
    sleep 15
  done
  log "GPU ${gpu} idle"
}

common_env() {
  export OMP_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export NUMEXPR_MAX_THREADS=1
  export PYTHONUNBUFFERED=1
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export TPS_PHASE_TIMING=1
  export SHOOT_BATCH
}

start_pf0708_s400() {
  if [[ -f outputs/gates/sde_convergence/pf0708/steps_400/cv_samples.json ]]; then
    log "s400 samples already present; skip"
    return 0
  fi
  if pgrep -f 'check_sde_convergence.py run .*--n-sde-steps 400' >/dev/null; then
    log "s400 already running; skip launch"
    return 0
  fi
  wait_gpu_idle 0
  common_env
  export CELL_INDEX=5
  export CUDA_VISIBLE_DEVICES=0
  log "starting PF0708 s400 SHOOT_BATCH=${SHOOT_BATCH}"
  state "s400_start $(date -Is)"
  bash scripts/slurm/run_sde_convergence_gate.slurm >> logs/local/pf0708_sde_s400.log 2>&1
  local rc=$?
  echo $rc > logs/local/pf0708_sde_s400.rc
  state "s400_exit rc=${rc} $(date -Is)"
  log "s400 exited rc=${rc}"
  return 0
}

start_chignolin_s256() {
  if [[ -f outputs/gates/sde_convergence/chignolin/steps_256/cv_samples.json ]]; then
    log "chignolin s256 samples already present; skip"
    return 0
  fi
  if pgrep -f 'check_sde_convergence.py run .*--n-sde-steps 256' >/dev/null; then
    log "chignolin s256 already running; skip launch"
    return 0
  fi
  wait_gpu_idle 1
  common_env
  export CUDA_VISIBLE_DEVICES=1
  export TPS_COFOLDING_PIXI_ENV=default
  export TPS_CROSS_REPLICA_SHOOT_BATCH=148
  log "starting chignolin s256"
  state "chignolin_s256_start $(date -Is)"
  pixi run --frozen python scripts/check_sde_convergence.py run \
    --yaml data/campaigns/studies/ablation_5x11/oneopes_chignolin_iid.yaml \
    --n-sde-steps 256 \
    --report-dir outputs/gates/sde_convergence/chignolin \
    --n-rounds 150 \
    --seed 20260911 \
    --resume auto \
    --device cuda:0 \
    >> logs/local/chignolin_sde_s256.log 2>&1
  local rc=$?
  echo $rc > logs/local/chignolin_sde_s256.rc
  state "chignolin_s256_exit rc=${rc} $(date -Is)"
  log "chignolin s256 exited rc=${rc}"
  pixi run --frozen python scripts/check_sde_convergence.py report \
    --report-dir outputs/gates/sde_convergence/chignolin \
    --seed 20260911 \
    --report-json outputs/gates/sde_convergence/chignolin/verdict.json \
    >> logs/local/chignolin_sde_s256.log 2>&1 || true
  log "chignolin verdict refresh attempted"
  return 0
}

start_ablation_smoke() {
  local lock="logs/local/locks/ablation_smoke.lock"
  exec 9>"${lock}"
  if ! flock -n 9; then
    log "ablation_smoke already claimed"
    return 0
  fi
  if [[ -f outputs/ablation_smoke/.chain_done ]]; then
    log "ablation_smoke already marked done"
    return 0
  fi
  common_env
  export MODE=smoke
  export OUT_ROOT=outputs/ablation_smoke
  export RESUME=never
  export N_ROUNDS=20
  export CHECKPOINT_INTERVAL=2
  export STRUCTURE_DUMP_INTERVAL=2
  # CELL_INDEX 0-4 = chignolin × five methods
  local gpu="${1:?gpu}"
  export CUDA_VISIBLE_DEVICES="${gpu}"
  log "starting ablation_smoke on GPU ${gpu}"
  state "ablation_smoke_start gpu=${gpu} $(date -Is)"
  local rc=0
  local i
  for i in 0 1 2 3 4; do
    export CELL_INDEX="${i}"
    log "ablation_smoke cell ${i}"
    if ! bash scripts/slurm/run_oneopes_ablation_array.slurm \
        >> "logs/local/ablation_smoke_cell_${i}.log" 2>&1; then
      rc=1
      log "ablation_smoke cell ${i} FAILED"
    fi
  done
  pixi run --frozen python scripts/check_ablation_artifacts.py \
    --root outputs/ablation_smoke --target chignolin --min-snapshots 2 \
    >> logs/local/ablation_smoke_check.log 2>&1 || rc=1
  if [[ $rc -eq 0 ]]; then
    date -Is > outputs/ablation_smoke/.chain_done
  fi
  state "ablation_smoke_exit rc=${rc} $(date -Is)"
  log "ablation_smoke exited rc=${rc}"
  return 0
}

run_pf0708_verdict() {
  local s100="outputs/gates/sde_convergence/pf0708/steps_100/cv_samples.json"
  local s200="outputs/gates/sde_convergence/pf0708/steps_200/cv_samples.json"
  local s400="outputs/gates/sde_convergence/pf0708/steps_400/cv_samples.json"
  log "waiting for PF0708 cv_samples"
  while true; do
    if [[ -f "${s200}" && -f "${s400}" ]]; then
      break
    fi
    if [[ -f "${s100}" && -f "${s200}" && -f logs/local/pf0708_sde_s400.rc ]]; then
      local rc
      rc="$(cat logs/local/pf0708_sde_s400.rc)"
      if [[ "${rc}" != 0 ]]; then
        log "s400 failed; reporting 100 vs 200"
        break
      fi
    fi
    sleep 60
  done
  if [[ ! -f "${s200}" ]]; then
    log "ERROR: no steps_200/cv_samples.json; cannot verdict"
    return 1
  fi
  log "running PF0708 sde_conv report"
  pixi run --frozen python scripts/check_sde_convergence.py report \
    --report-dir outputs/gates/sde_convergence/pf0708 \
    --seed 20260911 \
    --report-json outputs/gates/sde_convergence/pf0708/verdict.json \
    >> logs/local/pf0708_sde_verdict.log 2>&1
  state "pf0708_verdict $(date -Is)"
  log "wrote outputs/gates/sde_convergence/pf0708/verdict.json"
}

gpu0_chain() {
  wait_pid "${S100_LAUNCH}" s100_launcher
  wait_no_match 'check_sde_convergence.py run .*--n-sde-steps 100' s100_python
  start_pf0708_s400
  if [[ ! -f outputs/ablation_smoke/.chain_done ]]; then
    start_ablation_smoke 0
  fi
}

gpu1_chain() {
  wait_pid "${S200_LAUNCH}" s200_launcher
  wait_no_match 'check_sde_convergence.py run .*--n-sde-steps 200' s200_python
  start_chignolin_s256
  if [[ ! -f outputs/ablation_smoke/.chain_done ]]; then
    # Only take smoke if GPU 0 is still on s400.
    if gpu_has_of3p 0; then
      start_ablation_smoke 1
    fi
  fi
}

log "chain start host=$(hostname) shoot_batch=${SHOOT_BATCH} s100=${S100_LAUNCH} s200=${S200_LAUNCH}"
state "chain_start $(date -Is)"

gpu0_chain >> "${LOG}" 2>&1 &
echo $! > logs/local/local_remaining_gates_gpu0.pid
gpu1_chain >> "${LOG}" 2>&1 &
echo $! > logs/local/local_remaining_gates_gpu1.pid
run_pf0708_verdict >> "${LOG}" 2>&1 &
echo $! > logs/local/local_remaining_gates_verdict.pid

wait || true
state "chain_all_workers_exited $(date -Is)"
log "chain workers finished"

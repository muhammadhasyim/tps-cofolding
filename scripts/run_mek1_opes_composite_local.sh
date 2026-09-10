#!/usr/bin/env bash
# Launch MEK1 paper-faithful OneOPES composite (local per-group kernels +
# path-weight multithermal): Metad on GPU0, Explore on GPU1.
# Fresh root — do not resume old global score-PT composite checkpoints.
# Kill gpu_burn.py on the target GPUs so SM util is the OPES study alone.
#
# FES reconstruction artifacts (written every checkpoint):
#   deposit_journal.jsonl, multithermal_journal.jsonl,
#   all_replicas_cv_dump.json, replica0_cv_dump.json,
#   all_replicas_score_reweight_fes.json (per_replica + _opes + _mbar),
#   composite_journal_reweight_fes.json, bias STATE in checkpoints.
#
# Usage:
#   bash scripts/run_mek1_opes_composite_local.sh
#   GPU_METAD=0 GPU_EXPLORE=1 N_ROUNDS=100000 bash scripts/run_mek1_opes_composite_local.sh
#   STEER=1 bash scripts/run_mek1_opes_composite_local.sh   # FKC λ=0.1, fresh root
#   GIBBS=1 bash scripts/run_mek1_opes_composite_local.sh   # cSMC r0=8/hot=2, λ=1.0, no reshuffle
#   MULTICV=1 bash scripts/run_mek1_opes_composite_local.sh # GIBBS + hot-rung MultiCV, fresh root
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

N_ROUNDS="${N_ROUNDS:-100000}"
SEED_METAD="${SEED_METAD:-20260725}"
SEED_EXPLORE="${SEED_EXPLORE:-20260724}"
GPU_METAD="${GPU_METAD:-0}"
GPU_EXPLORE="${GPU_EXPLORE:-1}"
RESUME="${RESUME:-never}"
GIBBS="${GIBBS:-0}"
STEER="${STEER:-0}"
MULTICV="${MULTICV:-0}"
if [[ "${MULTICV}" == "1" || "${MULTICV}" == "true" ]]; then
  RESHUFFLE_PROB="${RESHUFFLE_PROB:-0}"
  SHOOT_BATCH="${SHOOT_BATCH:-448}"
  OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_opes_composite_pt_pg_multicv_v1}"
  LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/mek1_opes_composite_pt_pg_multicv_v1}"
  declare -A YAML_FOR=(
    [metad]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg_multicv.yaml"
    [explore]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg_multicv.yaml"
  )
elif [[ "${GIBBS}" == "1" || "${GIBBS}" == "true" ]]; then
  # r0 n=8 + hot n=2 → 80+276 rows; 448 still covers each cohort in one launch.
  # Default reshuffle off so a leftover RESHUFFLE_PROB=0.5 cannot restore MH.
  RESHUFFLE_PROB="${RESHUFFLE_PROB:-0}"
  SHOOT_BATCH="${SHOOT_BATCH:-448}"
  OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_opes_composite_pt_pg_split_v1}"
  LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/mek1_opes_composite_pt_pg_split_v1}"
  declare -A YAML_FOR=(
    [metad]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad_steer_pg.yaml"
    [explore]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore_steer_pg.yaml"
  )
elif [[ "${STEER}" == "1" || "${STEER}" == "true" ]]; then
  RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"
  SHOOT_BATCH="${SHOOT_BATCH:-148}"
  OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_opes_composite_pt_steer_v1}"
  LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/mek1_opes_composite_pt_steer_v1}"
  declare -A YAML_FOR=(
    [metad]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad_steer.yaml"
    [explore]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore_steer.yaml"
  )
else
  RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"
  SHOOT_BATCH="${SHOOT_BATCH:-148}"
  OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_opes_composite_pt_v1}"
  LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/mek1_opes_composite_pt_v1}"
  declare -A YAML_FOR=(
    [metad]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad.yaml"
    [explore]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore.yaml"
  )
fi
declare -A GPU_FOR=(
  [metad]="${GPU_METAD}"
  [explore]="${GPU_EXPLORE}"
)
declare -A SEED_FOR=(
  [metad]="${SEED_METAD}"
  [explore]="${SEED_EXPLORE}"
)

_kill_gpu_burn() {
  local gpu="$1"
  local uuid line pid args
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -n "${uuid}" ]] || return 0
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${args}" == *gpu_burn.py* ]]; then
      echo "Stopping gpu_burn.py pid=${pid} on GPU ${gpu}"
      kill "${pid}" 2>/dev/null || true
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
}

_kill_gpu_burn_monitor() {
  local mon_pid_file="${COFOLDING_BOLTZMANN_ROOT:-/scratch/mh7373/cofolding-boltzmann}/logs/gpu_burn/monitor.pid"
  local mon_pid=""
  if [[ -f "${mon_pid_file}" ]]; then
    mon_pid="$(cat "${mon_pid_file}" 2>/dev/null || true)"
  fi
  if [[ -n "${mon_pid}" ]] && kill -0 "${mon_pid}" 2>/dev/null; then
    echo "Stopping monitor_gpu_burn.sh pid=${mon_pid}"
    kill "${mon_pid}" 2>/dev/null || true
  fi
  local live
  live="$(pgrep -f 'monitor_gpu_burn.sh' || true)"
  if [[ -n "${live}" ]]; then
    echo "Stopping leftover monitor_gpu_burn.sh pids=${live}"
    # shellcheck disable=SC2086
    kill ${live} 2>/dev/null || true
  fi
}

_launch_cell() {
  local cell="$1"
  local gpu="${GPU_FOR[${cell}]}"
  local yaml="${YAML_FOR[${cell}]}"
  local seed="${SEED_FOR[${cell}]}"
  local output="${OUT_ROOT}/${cell}"
  local log_dir="${LOG_ROOT}/${cell}"
  local log_file="${log_dir}/study.log"
  local pid_file="${log_dir}/study.pid"

  if [[ ! -f "${yaml}" ]]; then
    echo "ERROR: missing ${yaml} — run scripts/generate_opes_composite_score_pt_yamls.py --systems mek1" >&2
    exit 1
  fi
  mkdir -p "${output}" "${log_dir}"
  if [[ -f "${pid_file}" ]]; then
    local old_pid
    old_pid="$(cat "${pid_file}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
      echo "ERROR: ${cell} already running pid=${old_pid}" >&2
      exit 1
    fi
  fi
  : > "${log_file}"
  echo "$(date -Is) launching ${cell} on cuda:${gpu} batch=${SHOOT_BATCH} reshuffle=${RESHUFFLE_PROB}" | tee -a "${log_file}"

  env CUDA_VISIBLE_DEVICES="${gpu}" \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
    MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" \
    OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" \
    NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}" \
    PYTHONUNBUFFERED=1 \
    TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}" \
    TPS_COMPILE_BATCH_PAD="${SHOOT_BATCH}" \
    TPS_PHASE_TIMING=1 \
    TPS_PHASE_TIMING_PATH="${output}/phase_timing.jsonl" \
    PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    nohup pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
      --yaml "${yaml}" \
      --output "${output}" \
      --n-rounds "${N_ROUNDS}" \
      --device cuda:0 \
      --integrator stochastic_heun \
      --seed "${seed}" \
      --n-walkers 1 \
      --collect-replica0-interval 1 \
      --checkpoint-interval 50 \
      --checkpoint-keep-last 8 \
      --resume "${RESUME}" \
      --reshuffle-prob "${RESHUFFLE_PROB}" \
      >> "${log_file}" 2>&1 &

  echo $! > "${pid_file}"
  echo "  ${cell} PID=$(cat "${pid_file}") GPU=${gpu} log=${log_file}"
}

echo "MEK1 OneOPES composite local  host=$(hostname -s)  steer=${STEER} gibbs=${GIBBS} multicv=${MULTICV}"
echo "  GPU${GPU_METAD}=metad  GPU${GPU_EXPLORE}=explore  shoot_batch=${SHOOT_BATCH}"
echo "  out=${OUT_ROOT}"
echo "  stopping gpu_burn.py + monitor_gpu_burn.sh so util is OPES-only"
# The wrap-node watchdog in cofolding-boltzmann respawns burn unless paused.
# Do not scancel the wrap SLURM allocation — only stop local burn/monitor.
BURN_PAUSE="${COFOLDING_BOLTZMANN_ROOT:-/scratch/mh7373/cofolding-boltzmann}/logs/gpu_burn/PAUSE"
if [[ -d "$(dirname "${BURN_PAUSE}")" ]]; then
  touch "${BURN_PAUSE}"
  echo "  paused burn watchdog (${BURN_PAUSE})"
fi
_kill_gpu_burn_monitor
for gpu in "${GPU_METAD}" "${GPU_EXPLORE}"; do
  _kill_gpu_burn "${gpu}"
done

_launch_cell metad
_launch_cell explore

echo "Monitor: nvidia-smi; tail -f ${LOG_ROOT}/metad/study.log ${LOG_ROOT}/explore/study.log"

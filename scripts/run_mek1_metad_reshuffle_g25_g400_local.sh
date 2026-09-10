#!/usr/bin/env bash
# Launch MEK1 TPS-OPES-PT METAD + unguided Heun shooting + reshuffle.
# GPU0: γ=25. GPU1: γ=400. Both cells: BARRIER = 500 kBT, r0×10 per_group.
# No composite, no MultiCV, no FKC, no Particle Gibbs, no terminal-BE.
#
# Does not resume FES-survey / composite / MultiCV / cv_be checkpoints.
# Does not kill gpu_burn.py keepers. Does not evict unrelated jobs.
# Refuses the target GPU if any non-keeper job is present.
#
# Usage:
#   bash scripts/run_mek1_metad_reshuffle_g25_g400_local.sh
#   GPU_G25=0 GPU_G400=1 N_ROUNDS=2000 bash scripts/run_mek1_metad_reshuffle_g25_g400_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

N_ROUNDS="${N_ROUNDS:-2000}"
SEED="${SEED:-20260724}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
GPU_G25="${GPU_G25:-0}"
GPU_G400="${GPU_G400:-1}"
RESUME="${RESUME:-never}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_metad_reshuffle_g25_g400_r0x10}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/mek1_metad_reshuffle_g25_g400_r0x10}"

declare -A YAML_FOR=(
  [g25]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_metad_reshuffle_g25_r0x10.yaml"
  [g400]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_metad_reshuffle_g400_r0x10.yaml"
)
declare -A GPU_FOR=(
  [g25]="${GPU_G25}"
  [g400]="${GPU_G400}"
)

_gpu_apps() {
  local gpu="$1"
  local uuid
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -n "${uuid}" ]] || return 1
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true
}

_gpu_burn_alive() {
  local gpu="$1"
  local line pid args
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${args}" == *gpu_burn.py* ]]; then
      return 0
    fi
  done < <(_gpu_apps "${gpu}")
  return 1
}

_gpu_has_non_keeper() {
  local gpu="$1"
  local line pid args
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ -n "${args}" && "${args}" != *gpu_burn.py* ]]; then
      echo "${pid} ${args}"
      return 0
    fi
  done < <(_gpu_apps "${gpu}")
  return 1
}

_refuse_if_busy() {
  local cell="$1"
  local gpu="$2"
  local occupant
  if occupant="$(_gpu_has_non_keeper "${gpu}")"; then
    echo "ERROR: refuse ${cell} on GPU${gpu}: non-keeper job present." >&2
    echo "  ${occupant}" >&2
    if [[ "${occupant}" == *multicv* || "${occupant}" == *opes_composite_pt_* ]]; then
      echo "  live MultiCV pair must be left running; do not reuse these GPUs." >&2
    fi
    exit 1
  fi
}

_launch_cell() {
  local cell="$1"
  local gpu="${GPU_FOR[${cell}]}"
  local yaml="${YAML_FOR[${cell}]}"
  local output="${OUT_ROOT}/${cell}"
  local log_dir="${LOG_ROOT}/${cell}"
  local log_file="${log_dir}/study.log"
  local pid_file="${log_dir}/study.pid"

  if [[ ! -f "${yaml}" ]]; then
    echo "ERROR: missing ${yaml}" >&2
    exit 1
  fi
  _refuse_if_busy "${cell}" "${gpu}"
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
      --seed "${SEED}" \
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

echo "MEK1 metad reshuffle local  host=$(hostname -s)"
echo "  BARRIER=500 kBT  GPU${GPU_G25}=g25  GPU${GPU_G400}=g400  reshuffle=${RESHUFFLE_PROB}"
echo "  do not kill gpu_burn.py keepers; do not touch unrelated jobs"
for gpu in "${GPU_G25}" "${GPU_G400}"; do
  if _gpu_burn_alive "${gpu}"; then
    echo "  gpu${gpu}: gpu_burn.py present"
  fi
done

_launch_cell g25
_launch_cell g400

echo "Monitor: nvidia-smi; tail -f ${LOG_ROOT}/g25/study.log ${LOG_ROOT}/g400/study.log"

#!/usr/bin/env bash
# Launch Phase A (Explore replay) and Phase B (Metad) on the two local L40S
# GPUs. Coexists with gpu_burn.py keepers — do not kill them. Combined load
# must keep SM util near 100% or the wrap node is reclaimed.
#
# Usage:
#   bash scripts/run_mek1_blog_recovery_local.sh
#   GPU_REPLAY=0 GPU_METAD=1 N_ROUNDS=10000 bash scripts/run_mek1_blog_recovery_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

N_ROUNDS="${N_ROUNDS:-10000}"
SEED="${SEED:-20260724}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
GPU_REPLAY="${GPU_REPLAY:-0}"
GPU_METAD="${GPU_METAD:-1}"
RESUME="${RESUME:-never}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_blog_recovery}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/mek1_blog_recovery}"

declare -A YAML_FOR=(
  [replay]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_blog_replay.yaml"
  [metad]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_metad_rmsd_reshuffle.yaml"
)
declare -A GPU_FOR=(
  [replay]="${GPU_REPLAY}"
  [metad]="${GPU_METAD}"
)

_gpu_burn_alive() {
  local gpu="$1"
  local uuid line pid args
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -n "${uuid}" ]] || return 1
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${args}" == *gpu_burn.py* ]]; then
      return 0
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
  return 1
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

echo "MEK1 blog recovery local  host=$(hostname -s)"
echo "  do not kill gpu_burn.py keepers (75% floor until OneOPES saturates)"
for gpu in "${GPU_REPLAY}" "${GPU_METAD}"; do
  if _gpu_burn_alive "${gpu}"; then
    echo "  gpu${gpu}: gpu_burn.py present"
  else
    echo "WARN: gpu${gpu} has no gpu_burn.py — SM util may drop during load" >&2
  fi
done

_launch_cell replay
_launch_cell metad

echo "Monitor: nvidia-smi; tail -f ${LOG_ROOT}/replay/study.log ${LOG_ROOT}/metad/study.log"

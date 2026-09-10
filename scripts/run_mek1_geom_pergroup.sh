#!/usr/bin/env bash
# Launch the Phase A per_group MEK1 geom cell when a local GPU is free.
#
# Does not resume the global a05_pace1_geom checkpoint. Waits rather than
# evicting the live 10k global baselines.
#
# Usage:
#   N_ROUNDS=10000 GPU=auto bash scripts/run_mek1_geom_pergroup.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

YAML="${YAML:-${ROOT}/outputs/tube_mw_mek1_alpha_scan/mek1_a05_pace1_geom_pergroup.yaml}"
OUTPUT="${OUTPUT:-${ROOT}/outputs/tube_mw_mek1_alpha_scan/a05_pace1_geom_pergroup}"
LOG_DIR="${LOG_DIR:-${ROOT}/logs/tube_mw_mek1_alpha_scan/a05_pace1_geom_pergroup}"
N_ROUNDS="${N_ROUNDS:-10000}"
SEED="${SEED:-20260724}"
GPU="${GPU:-auto}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
POLL_S="${POLL_S:-30}"

free_gpu() {
  local idx uuid line pid args
  for idx in 0 1; do
    uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${idx}" 2>/dev/null | head -1 | tr -d ' ')"
    [[ -n "${uuid}" ]] || continue
    local busy=0
    while IFS= read -r line; do
      [[ -z "${line}" ]] && continue
      pid="${line%%,*}"
      pid="${pid// /}"
      args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
      if [[ -n "${args}" && "${args}" != *gpu_burn.py* ]]; then
        busy=1
        break
      fi
    done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
    if [[ "${busy}" -eq 0 ]]; then
      echo "${idx}"
      return 0
    fi
  done
  return 1
}

mkdir -p "${LOG_DIR}" "${OUTPUT}"
watch_log="${LOG_DIR}/wait_for_gpu.log"
pid_file="${LOG_DIR}/study.pid"
log_file="${LOG_DIR}/study.log"

if [[ -f "${pid_file}" ]]; then
  old_pid="$(cat "${pid_file}")"
  if kill -0 "${old_pid}" 2>/dev/null; then
    echo "ERROR: pergroup run already pid=${old_pid}" >&2
    exit 1
  fi
fi

chosen="${GPU}"
if [[ "${chosen}" == "auto" ]]; then
  echo "$(date -Is) waiting for a free GPU" | tee -a "${watch_log}"
  while ! chosen="$(free_gpu)"; do
    sleep "${POLL_S}"
  done
fi

echo "$(date -Is) launching pergroup on cuda:${chosen}" | tee -a "${watch_log}"
: > "${log_file}"

env CUDA_VISIBLE_DEVICES="${chosen}" \
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" \
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" \
  NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}" \
  PYTHONUNBUFFERED=1 \
  TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}" \
  TPS_COMPILE_BATCH_PAD="${SHOOT_BATCH}" \
  TPS_PHASE_TIMING=1 \
  TPS_PHASE_TIMING_PATH="${OUTPUT}/phase_timing.jsonl" \
  PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
  nohup pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${YAML}" \
    --output "${OUTPUT}" \
    --n-rounds "${N_ROUNDS}" \
    --device cuda:0 \
    --integrator stochastic_heun \
    --seed "${SEED}" \
    --n-walkers 1 \
    --collect-replica0-interval 1 \
    --checkpoint-interval 50 \
    --checkpoint-keep-last 8 \
    --resume never \
    --reshuffle-prob 0.0 \
    >> "${log_file}" 2>&1 &

echo $! > "${pid_file}"
echo "$(date -Is) PID=$(cat "${pid_file}") GPU=${chosen} log=${log_file}" | tee -a "${watch_log}"

#!/usr/bin/env bash
# Ramp concurrent alanine OneOPES jobs on physical GPU 1 until memory budget.
# Leaves any already-running cuda:1 jobs untouched; only adds new processes.
#
# Usage:
#   bash scripts/ramp_alanine_cuda1_saturation.sh
#   N_MAX=6 MEM_BUDGET_MIB=70000 bash scripts/ramp_alanine_cuda1_saturation.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_MAX="${N_MAX:-8}"
N_ROUNDS="${N_ROUNDS:-1000000}"
MEM_BUDGET_MIB="${MEM_BUDGET_MIB:-72000}"
WARMUP_S="${WARMUP_S:-45}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_cv_tempering.yaml}"
OUT_ROOT="${OUT_ROOT:-outputs/oneopes/alanine_cuda1_sat}"
LOG_DIR="${LOG_DIR:-logs/oneopes/alanine_cuda1_sat}"
BASE_SEED="${BASE_SEED:-20260712}"

export CUDA_VISIBLE_DEVICES=1
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

mkdir -p "${LOG_DIR}" "${OUT_ROOT}"

gpu1_mem_mib() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | tr -d ' '
}

gpu1_util() {
  nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits -i 1 2>/dev/null | tr -d ' '
}

echo "cuda:1 saturation ramp"
echo "  YAML=${YAML}"
echo "  N_MAX=${N_MAX} N_ROUNDS=${N_ROUNDS} MEM_BUDGET_MIB=${MEM_BUDGET_MIB}"
echo "  OUT_ROOT=${OUT_ROOT}"
echo "  existing GPU1 mem=$(gpu1_mem_mib || echo ?) MiB util=$(gpu1_util || echo ?)%"

PIDS=()
for i in $(seq 1 "${N_MAX}"); do
  run_tag="$(printf 'sat_%02d' "${i}")"
  out_dir="${OUT_ROOT}/${run_tag}"
  log_file="${LOG_DIR}/${run_tag}.log"
  seed=$((BASE_SEED + i))

  nohup pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${YAML}" \
    --output "${out_dir}" \
    --n-rounds "${N_ROUNDS}" \
    --device cuda:0 \
    --seed "${seed}" \
    --collect-replica0-interval 1000 \
    --checkpoint-interval 10000 \
    --checkpoint-keep-last 2 \
    --resume never \
    >> "${log_file}" 2>&1 &

  pid=$!
  PIDS+=("${pid}")
  echo "Launched ${run_tag} PID=${pid} seed=${seed} -> ${out_dir}"

  if [[ "${i}" -eq "${N_MAX}" ]]; then
    break
  fi

  sleep "${WARMUP_S}"
  mem="$(gpu1_mem_mib || echo 0)"
  util="$(gpu1_util || echo 0)"
  echo "  GPU1 after launch ${i}: mem=${mem} MiB util=${util}%"
  if [[ -n "${mem}" ]] && [[ "${mem}" -ge "${MEM_BUDGET_MIB}" ]]; then
    echo "Memory budget reached after ${i} supplemental job(s)."
    break
  fi
done

echo "---"
echo "Supplemental PIDs: ${PIDS[*]}"
echo "Final GPU1: mem=$(gpu1_mem_mib || echo ?) MiB util=$(gpu1_util || echo ?)%"
echo "${PIDS[*]}" > "${LOG_DIR}/saturation.pids"

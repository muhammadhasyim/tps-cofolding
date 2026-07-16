#!/usr/bin/env bash
# Launch independent alanine OneOPES jobs on physical GPU 1 with adaptive ramp.
#
# Each job is a full 8-replica multithermal campaign (n_walkers=1). Multiple
# concurrent processes time-multiplex on one GPU to raise occupancy.
#
# Usage:
#   bash scripts/run_alanine_oneopes_cuda1.sh
#   N_ROUNDS=100 N_MAX=6 bash scripts/run_alanine_oneopes_cuda1.sh
#
# Env overrides:
#   N_ROUNDS      MC rounds per job (default: 200)
#   N_MAX         Max concurrent jobs to attempt (default: 8)
#   MEM_BUDGET_MIB  Stop launching when GPU1 used MiB >= this (default: 72000)
#   WARMUP_S      Seconds between launches (default: 90)
#   YAML          Campaign YAML (default: data/campaigns/studies/oneopes_alanine.yaml)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-200}"
N_MAX="${N_MAX:-8}"
MEM_BUDGET_MIB="${MEM_BUDGET_MIB:-72000}"
WARMUP_S="${WARMUP_S:-90}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine.yaml}"
LOG_DIR="logs/oneopes/alanine_cuda1"
OUT_ROOT="outputs/oneopes/alanine_cuda1"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

if [[ ! -d "cache/boltz_prep/alanine_capped" ]]; then
  echo "ERROR: missing cache/boltz_prep/alanine_capped; run scripts/prep_alanine_oneopes.py first" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUT_ROOT}"

export CUDA_VISIBLE_DEVICES=1
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

gpu1_mem_mib() {
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1 2>/dev/null | tr -d ' '
}

PIDS=()
LAUNCHED=0

echo "Alanine OneOPES cuda:1 ramp: N_MAX=${N_MAX} N_ROUNDS=${N_ROUNDS} MEM_BUDGET_MIB=${MEM_BUDGET_MIB} WARMUP_S=${WARMUP_S}"
echo "YAML=${YAML}"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (jobs use --device cuda:0)"

for i in $(seq 1 "${N_MAX}"); do
  run_tag="$(printf 'run_%02d' "${i}")"
  out_dir="${OUT_ROOT}/${run_tag}"
  log_file="${LOG_DIR}/${run_tag}.log"

  nohup pixi run tps-cofolding study oneopes \
    --yaml "${YAML}" \
    --output "${out_dir}" \
    --n-rounds "${N_ROUNDS}" \
    --device cuda:0 \
    >> "${log_file}" 2>&1 &
  pid=$!
  PIDS+=("${pid}")
  LAUNCHED=$((LAUNCHED + 1))
  echo "Launched ${run_tag} PID=${pid} -> ${out_dir} (log: ${log_file})"

  if [[ "${i}" -eq "${N_MAX}" ]]; then
    break
  fi

  sleep "${WARMUP_S}"
  mem="$(gpu1_mem_mib || echo 0)"
  echo "GPU1 memory.used=${mem} MiB (budget ${MEM_BUDGET_MIB} MiB)"
  if [[ -n "${mem}" ]] && [[ "${mem}" -ge "${MEM_BUDGET_MIB}" ]]; then
    echo "Memory budget reached after ${LAUNCHED} job(s); stopping ramp."
    break
  fi
done

echo "---"
echo "Launched ${LAUNCHED} job(s). PIDs: ${PIDS[*]}"
echo "Monitor: nvidia-smi -i 1"
echo "Logs:    tail -f ${LOG_DIR}/run_*.log"
echo "Outputs: ${OUT_ROOT}/run_*/oneopes_summary.json (on completion)"

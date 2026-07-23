#!/usr/bin/env bash
# Alanine model-only score-tempering OneOPES (consistent with trypsin/chignolin).
#
# Usage:
#   bash scripts/run_alanine_score_tempering_cuda0.sh
#   N_ROUNDS=200 bash scripts/run_alanine_score_tempering_cuda0.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-500000}"
SEED="${SEED:-20260722}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-50}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-10000}"
RESUME="${RESUME:-never}"
N_WALKERS="${N_WALKERS:-1}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.3}"
GPU="${GPU:-0}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_score_tempering.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/alanine_score_tempering_cuda${GPU}}"
LOG_DIR="${LOG_DIR:-logs/oneopes/alanine_score_tempering_cuda${GPU}}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi
if [[ ! -d cache/boltz_prep/alanine_capped ]]; then
  echo "ERROR: missing cache/boltz_prep/alanine_capped" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ROOT}/.cache/torch_extensions_${RUN_TAG}}"

echo "Alanine score-tempering OneOPES on cuda:${GPU}"
echo "  YAML=${YAML}  OUTPUT=${OUTPUT}  N_ROUNDS=${N_ROUNDS}"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing study PID ${OLD_PID} still running" >&2
    exit 1
  fi
fi

nohup pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --integrator euler \
  --seed "${SEED}" \
  --n-walkers "${N_WALKERS}" \
  --collect-replica0-interval "${COLLECT_INTERVAL}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --checkpoint-keep-last 3 \
  --resume "${RESUME}" \
  --reshuffle-prob "${RESHUFFLE_PROB}" \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: bash scripts/monitor_oneopes_study.sh ${LOG_DIR}"

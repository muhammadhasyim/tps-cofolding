#!/usr/bin/env bash
# Unbiased i.i.d. Boltz-2 alanine sampling on physical GPU 1 (parallel to OneOPES).
#
# Draws independent Boltz structures, histograms/GPR-smooths φ/ψ FES periodically.
# Intended to add GPU load alongside the OneOPES study without gpu-burn.
#
# Usage:
#   bash scripts/run_alanine_iid_cuda1.sh
#   BATCH_SIZE=8 FES_EVERY=500 bash scripts/run_alanine_iid_cuda1.sh
#   N_SAMPLES=10000 bash scripts/run_alanine_iid_cuda1.sh   # finite run
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

YAML="${YAML:-data/campaigns/eval/alanine_boltz_iid.yaml}"
OUTPUT="${OUTPUT:-outputs/boltz_iid/alanine_cuda1}"
LOG_DIR="${LOG_DIR:-logs/boltz_iid/alanine_cuda1}"
LOG_FILE="${LOG_DIR}/sample.log"
PID_FILE="${LOG_DIR}/sample.pid"
SEED="${SEED:-20260716}"
N_SAMPLES="${N_SAMPLES:-0}"
BATCH_SIZE="${BATCH_SIZE:-4}"
FES_EVERY="${FES_EVERY:-200}"
LOG_EVERY="${LOG_EVERY:-20}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

if [[ ! -d "cache/boltz_prep/alanine_capped" ]]; then
  echo "ERROR: missing cache/boltz_prep/alanine_capped; run scripts/prep_alanine_oneopes.py first" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=1
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

echo "Alanine Boltz i.i.d. sampling on cuda:1"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_SAMPLES=${N_SAMPLES} (0=until killed)  BATCH_SIZE=${BATCH_SIZE}"
echo "  FES_EVERY=${FES_EVERY}  SEED=${SEED}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (job uses --device cuda:0)"
echo "  LOG=${LOG_FILE}"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing sampler PID ${OLD_PID} still running (see ${PID_FILE})" >&2
    exit 1
  fi
fi

nohup pixi run python scripts/sample_alanine_boltz_iid.py \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --device cuda:0 \
  --seed "${SEED}" \
  --n-samples "${N_SAMPLES}" \
  --batch-size "${BATCH_SIZE}" \
  --fes-every "${FES_EVERY}" \
  --log-every "${LOG_EVERY}" \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: tail -f ${LOG_FILE}"
echo "         ls ${OUTPUT}/boltz_iid_fes_*.png"

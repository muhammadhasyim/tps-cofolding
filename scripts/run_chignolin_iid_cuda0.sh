#!/usr/bin/env bash
# Unbiased i.i.d. Boltz chignolin sampling on physical GPU 0 (alongside trypsin).
#
# Accumulates Hill-plane CVs (Asp3N–Gly7O × Asp3N–Thr8O) for comparison with
# OneOPES score-tempering on cuda:1. Resume-safe; default runs until killed.
#
# Usage:
#   bash scripts/run_chignolin_iid_cuda0.sh
#   N_SAMPLES=50000 BATCH_SIZE=2 bash scripts/run_chignolin_iid_cuda0.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

YAML="${YAML:-data/campaigns/studies/oneopes_chignolin_score_tempering_aggressive.yaml}"
OUTPUT="${OUTPUT:-outputs/boltz_iid/chignolin_hill_cuda0}"
LOG_DIR="${LOG_DIR:-logs/boltz_iid/chignolin_hill_cuda0}"
LOG_FILE="${LOG_DIR}/sample.log"
PID_FILE="${LOG_DIR}/sample.pid"
SEED="${SEED:-20260724}"
N_SAMPLES="${N_SAMPLES:-0}"
BATCH_SIZE="${BATCH_SIZE:-2}"
PHYSICAL_GPU="${PHYSICAL_GPU:-0}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${PHYSICAL_GPU}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-${ROOT}/.cache/boltz}"

echo "Chignolin Boltz i.i.d. sampling on physical GPU ${PHYSICAL_GPU}"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_SAMPLES=${N_SAMPLES} (0=until killed)  BATCH_SIZE=${BATCH_SIZE}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (job uses --device cuda:0)"
echo "  LOG=${LOG_FILE}"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing sampler PID ${OLD_PID} still running (see ${PID_FILE})" >&2
    exit 1
  fi
fi

nohup pixi run python scripts/sample_boltz_iid_cvs.py \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --device cuda:0 \
  --seed "${SEED}" \
  --n-samples "${N_SAMPLES}" \
  --batch-size "${BATCH_SIZE}" \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: tail -f ${LOG_FILE}"
echo "         ls -lh ${OUTPUT}/cv_samples.npy"
echo "Plot hill FES anytime:"
echo "  pixi run python scripts/plot_boltz_iid_hill_fes.py -i ${OUTPUT} -o ${OUTPUT}/hill_fes"

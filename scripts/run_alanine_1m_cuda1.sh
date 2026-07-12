#!/usr/bin/env bash
# OneOPES alanine dipeptide: 10^6 MC steps on physical GPU 1.
#
# Logs replica-0 samples every 1000 steps (~1000 FES points) and checkpoints
# every 10k rounds for resume. On completion writes:
#   outputs/oneopes/alanine_1m_cuda1/oneopes_summary.json
#   outputs/oneopes/alanine_1m_cuda1/replica0_reweight_fes.json
#   outputs/oneopes/alanine_1m_cuda1/checkpoints/
#
# Usage:
#   bash scripts/run_alanine_1m_cuda1.sh
#   N_ROUNDS=500000 bash scripts/run_alanine_1m_cuda1.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-1000000}"
SEED="${SEED:-20260711}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-1000}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-10000}"
RESUME="${RESUME:-never}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_cv_tempering.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/alanine_1m_cuda1}"
LOG_DIR="${LOG_DIR:-logs/oneopes/alanine_1m_cuda1}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

if [[ ! -d "cache/boltz_prep/alanine" ]]; then
  echo "ERROR: missing cache/boltz_prep/alanine; run scripts/prep_alanine_oneopes.py first" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT}"
export CUDA_VISIBLE_DEVICES=1
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

echo "Alanine OneOPES 1M on cuda:1"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_ROUNDS=${N_ROUNDS}  SEED=${SEED}"
echo "  COLLECT_INTERVAL=${COLLECT_INTERVAL}  CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL}"
echo "  RESUME=${RESUME}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (job uses --device cuda:0)"
echo "  LOG=${LOG_FILE}"

nohup pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --seed "${SEED}" \
  --collect-replica0-interval "${COLLECT_INTERVAL}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --checkpoint-keep-last 3 \
  --resume "${RESUME}" \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: tail -f ${LOG_FILE}"
echo "         nvidia-smi -i 1"

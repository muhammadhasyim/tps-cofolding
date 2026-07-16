#!/usr/bin/env bash
# Alanine multi-kBT OPES explore (Boltz-only, no force field) on physical GPU 1.
#
# One study = 8 replicas at different OPES bias temperatures (~300–600 K).
# No multithermal / OpenMM. Replica coordinate exchange is skipped automatically
# when replica kBT values differ.
#
# Usage:
#   bash scripts/run_alanine_multi_kbt_cuda1.sh
#   N_ROUNDS=100 bash scripts/run_alanine_multi_kbt_cuda1.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-200}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_multi_kbt.yaml}"
OUT_DIR="${OUT_DIR:-outputs/oneopes/alanine_multi_kbt}"
LOG_DIR="logs/oneopes/alanine_multi_kbt"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi
if [[ ! -d "cache/boltz_prep/alanine_capped" ]]; then
  echo "ERROR: missing cache/boltz_prep/alanine_capped; run scripts/prep_alanine_oneopes.py first" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUT_DIR}"

export CUDA_VISIBLE_DEVICES=1
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

echo "Alanine multi-kBT OPES on cuda:1: N_ROUNDS=${N_ROUNDS}"
echo "YAML=${YAML} -> ${OUT_DIR}"

nohup pixi run tps-cofolding study oneopes \
  --yaml "${YAML}" \
  --output "${OUT_DIR}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  >> "${LOG_DIR}/study.log" 2>&1 &

echo "PID=$! log=${LOG_DIR}/study.log"
echo "Monitor: tail -f ${LOG_DIR}/study.log && nvidia-smi -i 1"

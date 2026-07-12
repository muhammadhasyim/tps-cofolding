#!/usr/bin/env bash
# CV-space parallel tempering OneOPES (8 replicas, shared bias + bias_scale ladder).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

DEVICE="${DEVICE:-cuda:0}"
N_ROUNDS="${N_ROUNDS:-500}"
N_WALKERS="${N_WALKERS:-1}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_cv_tempering.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/alanine_cv_tempering_pt}"
LOG_DIR="${LOG_DIR:-logs/oneopes/alanine_cv_tempering_pt}"

mkdir -p "${LOG_DIR}" "${OUTPUT}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

echo "CV-tempering OneOPES: device=${DEVICE} n_rounds=${N_ROUNDS} n_walkers=${N_WALKERS} output=${OUTPUT}"

COLLECT_ARGS=()
if [ -n "${COLLECT_INTERVAL}" ]; then
  COLLECT_ARGS+=(--collect-replica0-interval "${COLLECT_INTERVAL}")
fi

pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --n-walkers "${N_WALKERS}" \
  --device "${DEVICE}" \
  "${COLLECT_ARGS[@]}" \
  2>&1 | tee -a "${LOG_DIR}/study.log"

if [ "${N_ROUNDS}" -le 10000 ]; then
  pixi run python scripts/plot_oneopes_replica0_fes.py \
    --study-dir "${OUTPUT}" \
    --cv-label psi \
    --output "${OUTPUT}/fes_replica0.png"
fi

echo "Done. Summary: ${OUTPUT}/oneopes_summary.json"

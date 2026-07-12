#!/usr/bin/env bash
# Compare 1-walker vs W-walker shared-bias alanine OPES on one GPU.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

DEVICE="${DEVICE:-cuda:0}"
N_ROUNDS="${N_ROUNDS:-200}"
N_WALKERS="${N_WALKERS:-8}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_walker_shared.yaml}"
LOG_DIR="logs/oneopes/alanine_walker_validation"

mkdir -p "${LOG_DIR}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

echo "Walker validation: device=${DEVICE} n_rounds=${N_ROUNDS}"

pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output outputs/oneopes/alanine_walker_w1 \
  --n-rounds "${N_ROUNDS}" \
  --n-walkers 1 \
  --device "${DEVICE}" \
  >> "${LOG_DIR}/w1.log" 2>&1 &
pid1=$!
echo "1-walker PID=${pid1}"

pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output outputs/oneopes/alanine_walker_w${N_WALKERS} \
  --n-rounds "${N_ROUNDS}" \
  --n-walkers "${N_WALKERS}" \
  --device "${DEVICE}" \
  >> "${LOG_DIR}/w${N_WALKERS}.log" 2>&1 &
pid2=$!
echo "${N_WALKERS}-walker shared-bias PID=${pid2}"

wait "${pid1}" "${pid2}"

pixi run python scripts/plot_oneopes_replica0_fes.py \
  --study-dir outputs/oneopes/alanine_walker_w1 \
  --cv-label psi \
  --output outputs/oneopes/alanine_walker_w1/fes_replica0.png

pixi run python scripts/plot_oneopes_replica0_fes.py \
  --study-dir outputs/oneopes/alanine_walker_w${N_WALKERS} \
  --cv-label psi \
  --output outputs/oneopes/alanine_walker_w${N_WALKERS}/fes_replica0.png

pixi run python scripts/compare_oneopes_walker_fes.py \
  --left outputs/oneopes/alanine_walker_w1/replica0_reweight_fes.json \
  --right outputs/oneopes/alanine_walker_w${N_WALKERS}/replica0_reweight_fes.json \
  --output outputs/oneopes/alanine_walker_validation/compare_w1_w${N_WALKERS}.png

echo "Done. See outputs/oneopes/alanine_walker_validation/"

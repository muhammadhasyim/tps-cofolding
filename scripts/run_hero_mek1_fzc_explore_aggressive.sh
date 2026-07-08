#!/usr/bin/env bash
# Relaunch MEK1/FZC OPES-explore with aggressive basin-crossing settings.
#
# References:
#   - Invernizzi et al., JCTC 2022 (OPES-explore vs OPES-METAD)
#   - PLUMED OPES_METAD_EXPLORE manual (BARRIER, BIASFACTOR/gamma, PACE)
#   - data/campaigns/eval/chignolin_hill_boltz_amaro_explore.yaml (TPS levers)
#
# Prereq: cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz (holo native)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

NATIVE_NPZ="cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz"
if [[ ! -e "${NATIVE_NPZ}" ]]; then
  echo "ERROR: missing native cache ${NATIVE_NPZ}" >&2
  exit 1
fi

mkdir -p logs/hero .mplconfig
export MPLCONFIGDIR="${ROOT}/.mplconfig"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

OUT="outputs/hero/mek1_fzc_7xlp/opes_explore_60k_aggressive"
LOG="logs/hero/mek1_fzc_opes_explore_60k_aggressive.log"

echo "Launching aggressive OPES-explore -> ${OUT}"
echo "  barrier=200 kJ/mol  biasfactor=80  reshuffle=0.75  shoot-min-frac=0.0"

nohup pixi run python scripts/eval_mdd_tps_fes.py \
  --yaml data/campaigns/eval/hero_mek1_fzc_opes_explore_aggressive.yaml \
  --target mek1_fzc_7xlp \
  --boltz-yaml data/boltz_yamls/hero/mek1_fzc_7xlp.yaml \
  --native-cache-dir cache/bm_targets/hero \
  --cache /scratch/mh7373/.boltz \
  --n-mc-steps 60000 \
  --cv-x ligand_rmsd \
  --cv-y ligand_pocket_dist \
  --min-kernels 1 \
  --fes-plot-interval 100 \
  --fes-reweight \
  --reshuffle-prob 0.75 \
  --shoot-min-frac 0.0 \
  --device cuda:0 \
  --output "${OUT}" \
  >> "${LOG}" 2>&1 &

echo "EXPLORE aggressive PID=$! (cuda:0)  log=${LOG}"

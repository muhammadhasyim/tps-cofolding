#!/usr/bin/env bash
# Launch 60k-step TPS+OPES for MEK1/FZC (MAP2K1 + FZC, 7XLP).
#   cuda:0 — OPES_METAD  (reproduce converged blog-style landscape)
#   cuda:1 — OPES_EXPLORE (aggressive basin scouting)
#
# Prereq: pixi run python scripts/prep_hero_mek1_fzc_7xlp.py
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

mkdir -p logs/hero .mplconfig
export MPLCONFIGDIR="${ROOT}/.mplconfig"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

COMMON=(
  --target mek1_fzc_7xlp
  --boltz-yaml data/boltz_yamls/hero/mek1_fzc_7xlp.yaml
  --native-cache-dir cache/bm_targets/hero
  --cache /scratch/mh7373/.boltz
  --n-mc-steps 60000
  --cv-x ligand_rmsd
  --cv-y ligand_pocket_dist
  --min-kernels 1
  --fes-plot-interval 100
  -v
)

nohup pixi run python scripts/eval_mdd_tps_fes.py \
  --yaml data/campaigns/eval/hero_mek1_fzc_opes_metad.yaml \
  "${COMMON[@]}" \
  --device cuda:0 \
  --output outputs/hero/mek1_fzc_7xlp/opes_metad_60k \
  >> logs/hero/mek1_fzc_opes_metad_60k.log 2>&1 &
echo "METAD PID=$! (cuda:0)"

nohup pixi run python scripts/eval_mdd_tps_fes.py \
  --yaml data/campaigns/eval/hero_mek1_fzc_opes_explore.yaml \
  "${COMMON[@]}" \
  --reshuffle-prob 0.5 \
  --device cuda:1 \
  --output outputs/hero/mek1_fzc_7xlp/opes_explore_60k \
  >> logs/hero/mek1_fzc_opes_explore_60k.log 2>&1 &
echo "EXPLORE PID=$! (cuda:1)"

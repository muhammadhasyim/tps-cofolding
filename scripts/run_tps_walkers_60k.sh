#!/usr/bin/env bash
# Launch 60k-step multi-walker TPS+OPES runs (future launches; opt-in batching).
#
# Multi-walker batching (system.tps_walkers / --n-walkers) runs several
# independent TPS chains in one batched Boltz rollout per MC step, raising GPU
# utilization and samples/step. These campaigns use the GPU-native OPES engine
# (bias.engine: torch, required for multi-walker) and denoiser torch.compile.
#
# Usage:
#   scripts/run_tps_walkers_60k.sh hero      # MEK1/FZC METAD (cuda:0) + EXPLORE (cuda:1)
#   scripts/run_tps_walkers_60k.sh ubiquitin # ubiquitin EXPLORE (cuda:0)
#   scripts/run_tps_walkers_60k.sh chignolin # chignolin EXPLORE (cuda:1)
#
# Override the walker count per run with WALKERS=<N> (else uses YAML tps_walkers):
#   WALKERS=6 scripts/run_tps_walkers_60k.sh hero
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

TARGET="${1:-hero}"
mkdir -p logs/hero logs/explore .mplconfig
export MPLCONFIGDIR="${ROOT}/.mplconfig"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

# Optional walker-count override (falls back to each YAML's system.tps_walkers).
WALKER_ARGS=()
if [[ -n "${WALKERS:-}" ]]; then
  WALKER_ARGS=(--n-walkers "${WALKERS}")
fi

case "${TARGET}" in
  hero)
    HERO_COMMON=(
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
      --yaml data/campaigns/eval/hero_mek1_fzc_opes_metad_walkers.yaml \
      "${HERO_COMMON[@]}" "${WALKER_ARGS[@]}" \
      --device cuda:0 \
      --output outputs/hero/mek1_fzc_7xlp/opes_metad_60k_walkers \
      >> logs/hero/mek1_fzc_opes_metad_60k_walkers.log 2>&1 &
    echo "HERO METAD walkers PID=$! (cuda:0)"

    nohup pixi run python scripts/eval_mdd_tps_fes.py \
      --yaml data/campaigns/eval/hero_mek1_fzc_opes_explore_walkers.yaml \
      "${HERO_COMMON[@]}" "${WALKER_ARGS[@]}" \
      --reshuffle-prob 0.5 \
      --device cuda:1 \
      --output outputs/hero/mek1_fzc_7xlp/opes_explore_60k_walkers \
      >> logs/hero/mek1_fzc_opes_explore_60k_walkers.log 2>&1 &
    echo "HERO EXPLORE walkers PID=$! (cuda:1)"
    ;;

  ubiquitin)
    nohup pixi run python scripts/eval_gb99dms_tps_fes.py \
      --yaml data/campaigns/eval/gb99dms_ubiquitin_boltz_amaro_sde64_explore_walkers.yaml \
      --target ubiquitin --backend boltz2 --energy-backend none \
      --n-mc-steps 60000 --reshuffle-prob 0.5 --min-kernels 1 \
      --cache /scratch/mh7373/.boltz \
      "${WALKER_ARGS[@]}" \
      --device "${DEVICE:-cuda:0}" \
      --output outputs/tps_fes/ubiquitin/explore_opesonly_60k_walkers \
      --reference-fes outputs/ref_fes/ubiquitin/fes_rg_rmsd.npz \
      -v >> logs/explore/ubiquitin_opesonly_60k_walkers.log 2>&1 &
    echo "UBIQUITIN EXPLORE walkers PID=$! (${DEVICE:-cuda:0})"
    ;;

  chignolin)
    nohup pixi run python scripts/eval_chignolin_hill_fes.py \
      --yaml data/campaigns/eval/chignolin_hill_boltz_amaro_explore_walkers.yaml \
      --energy-backend none \
      --n-mc-steps 60000 --reshuffle-prob 0.5 --shoot-min-frac 0.0 \
      --min-kernels 1 --fes-grid-max 30.0 --n-grid-points 120 \
      --cache /scratch/mh7373/.boltz \
      "${WALKER_ARGS[@]}" \
      --device "${DEVICE:-cuda:1}" \
      --output outputs/chignolin_hill_fes/explore_opesonly_60k_walkers \
      --reference-fes outputs/torchmd_fes/chignolin/fes_d_asp3n_gly7o_d_asp3n_thr8o.npz \
      -v >> logs/explore/chignolin_opesonly_60k_walkers.log 2>&1 &
    echo "CHIGNOLIN EXPLORE walkers PID=$! (${DEVICE:-cuda:1})"
    ;;

  *)
    echo "Unknown target '${TARGET}'; use one of: hero, ubiquitin, chignolin" >&2
    exit 1
    ;;
esac

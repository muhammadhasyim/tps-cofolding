#!/usr/bin/env bash
# Submit official TM_0287v2 two-state jobs.
# smoke: one H200 diversity seed + small OF3p baseline.
# memsave: L40S sequential k=1 Pairformer (same coord MSE).
# paper: Lee et al. 2026 Sec. 3.2 membrane protocol (20 seeds, R=1).
# paper-dist: same budget with dist_cdf_mse (best membrane objective).
# Batches must exist first (MODE=batches).
# Does not load TM_0287v2_6QV1_B.pt.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"

# Membrane Table R=1 beats R=11 for ConforNets (47.2 / 51.1 vs 41.8 / 42.7).
# 20 seeds x k=2 x 4 save-steps x 5 rollouts = 800 samples.
# OF3p baseline is 160 seeds x 5 = 800 samples.
submit_paper_diversity() {
  local objective="$1"
  local out="$2"
  sbatch --array=0-19 --export=ALL,MODE=diversity,NUM_RECYCLES=0,NUM_SAMPLES=5,NUM_STEPS=200,OBJECTIVE="${objective}",OUT="${out}" \
    "${WT}/scripts/slurm/run_tm0287v2_diversity.slurm"
}

submit_paper_baseline() {
  local out="$1"
  sbatch --export=ALL,MODE=baseline,NUM_SEEDS=160,NUM_SAMPLES=5,NUM_RECYCLES=0,OUT="${out}" \
    "${WT}/scripts/slurm/run_tm0287v2_baseline.slurm"
}

SCALE="${1:-smoke}"
case "${SCALE}" in
  smoke)
    sbatch --export=ALL,MODE=diversity,NUM_RUNS=1,SEED=0 \
      "${WT}/scripts/slurm/run_tm0287v2_diversity.slurm"
    sbatch --export=ALL,MODE=baseline,NUM_SEEDS=2,NUM_SAMPLES=5 \
      "${WT}/scripts/slurm/run_tm0287v2_baseline.slurm"
    ;;
  memsave)
    sbatch --export=ALL,MODE=diversity,MEM_SAVE=1,SEED=0 \
      "${WT}/scripts/slurm/run_tm0287v2_diversity_memsave.slurm"
    ;;
  paper)
    PAPER_OUT="${PAPER_OUT:-${WT}/outputs/tm0287v2_paper_colabfold}"
    submit_paper_diversity coord_mse "${PAPER_OUT}"
    submit_paper_baseline "${PAPER_OUT}"
    ;;
  paper-dist)
    PAPER_OUT="${PAPER_OUT:-${WT}/outputs/tm0287v2_paper_colabfold_dist}"
    submit_paper_diversity dist_cdf_mse "${PAPER_OUT}"
    ;;
  *)
    echo "usage: $0 smoke|memsave|paper|paper-dist" >&2
    exit 2
    ;;
esac

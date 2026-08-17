#!/usr/bin/env bash
# Submit official TM_0287v2 two-state jobs on H200/H100 (not L40S).
# Batches must exist first (MODE=batches).
set -euo pipefail

WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-tm0287v2-diversity}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"

SCALE="${1:-smoke}"
case "${SCALE}" in
  smoke)
    sbatch --export=ALL,MODE=diversity,NUM_RUNS=1,NUM_NODES=1,NODE_IDX=0 \
      "${WT}/scripts/slurm/run_tm0287v2_diversity.slurm"
    sbatch --export=ALL,MODE=baseline,NUM_SEEDS=2,NUM_SAMPLES=5 \
      "${WT}/scripts/slurm/run_tm0287v2_baseline.slurm"
    ;;
  paper)
    # 20 diversity seeds (800 samples) + 20×5 baseline (100 samples).
    sbatch --array=0-19 --export=ALL,MODE=diversity \
      "${WT}/scripts/slurm/run_tm0287v2_diversity.slurm"
    sbatch --export=ALL,MODE=baseline,NUM_SEEDS=20,NUM_SAMPLES=5 \
      "${WT}/scripts/slurm/run_tm0287v2_baseline.slurm"
    ;;
  *)
    echo "usage: $0 smoke|paper" >&2
    exit 2
    ;;
esac

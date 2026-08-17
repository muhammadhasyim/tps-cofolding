#!/usr/bin/env bash
#SBATCH --job-name=tm0287v2_eval
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/tm0287v2_eval_%j.out
#SBATCH --error=logs/slurm/tm0287v2_eval_%j.err
#
# Official evaluate.py + 2D FES for diversity and/or baseline CIF clouds.
set -euo pipefail

WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-tm0287v2-diversity}"
export MODE=eval
mkdir -p "${WT}/logs/slurm"
cd "${WT}"
bash "${WT}/scripts/run_tm0287v2_official_diversity.sh"

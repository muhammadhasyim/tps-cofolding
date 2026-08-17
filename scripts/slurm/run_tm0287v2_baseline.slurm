#!/usr/bin/env bash
#SBATCH --job-name=tm0287v2_base
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=h200_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/tm0287v2_base_%x_%j.out
#SBATCH --error=logs/slurm/tm0287v2_base_%x_%j.err
#
# Official unsteered OF3p baseline on TM_0287v2 (no ConforNet).
set -euo pipefail

ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-tm0287v2-diversity}"
export MODE=baseline
export NUM_SEEDS="${NUM_SEEDS:-20}"
export NUM_SAMPLES="${NUM_SAMPLES:-5}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"
bash "${WT}/scripts/run_tm0287v2_official_diversity.sh"

#!/usr/bin/env bash
#SBATCH --job-name=ladder_of3p_msa
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/ladder_of3p_msa_%j.out
#SBATCH --error=logs/slurm/ladder_of3p_msa_%j.err
#
# OpenFold3 align-msa-server for the five transfer-ladder rungs.
# CPU-only: ColabFold API, no GPU.
set -euo pipefail
ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
source "${ROOT}/scripts/pixi/env.sh"
export PYTHONPATH="${WT}/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
cd "${WT}"
mkdir -p logs/slurm
"${ROOT}/.pixi/envs/of3p/bin/python" -u scripts/prep_confornet_transfer_ladder_of3p_msa.py "$@"

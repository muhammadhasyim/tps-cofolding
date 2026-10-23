#!/bin/bash
#SBATCH --job-name=basin_physics
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=a100_chemistry,h200_public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/basin_physics_%j.out
#
# Geometry checks and implicit-solvent minimisation of basin structures (scripts/energetics/basin_physics.py,
# amber_ff env, OpenMM CUDA). Writes outputs/analysis/energetics/physics/physics_protein.json; resumes a partial file.
#
#   sbatch scripts/slurm/run_basin_physics.slurm
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
export OMP_NUM_THREADS=4
OUT=outputs/analysis/energetics/physics
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
/scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python scripts/energetics/basin_physics.py \
    "${OUT}/jobs_protein.json" "${OUT}/physics_protein.json" --platform CUDA

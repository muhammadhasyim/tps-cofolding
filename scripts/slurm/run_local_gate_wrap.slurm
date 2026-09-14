#!/usr/bin/env bash
#SBATCH --job-name=gate-wrap
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public
#SBATCH --qos=gpu168
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:2
#SBATCH --time=6-23:00:00
#SBATCH --output=logs/slurm/gate_wrap_%j.out
#SBATCH --error=logs/slurm/gate_wrap_%j.err

# Persistent local allocation for gate profiling. Science processes and the
# watchdog are launched interactively on the allocated node.
set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p logs/slurm

echo "gate-wrap host=$(hostname) job=${SLURM_JOB_ID} mem=128G gpus=2"
nvidia-smi
sleep infinity

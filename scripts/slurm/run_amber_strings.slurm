#!/bin/bash
#SBATCH --job-name=amber_strings
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --requeue
#SBATCH --output=logs/slurm/amber_strings/%x_%A_%a.out
# Restrained AMBER (OBC2, CUDA) on one shard of a condition's string/AMARO frame list.
# Env: COND (required), N_SHARDS (required), TAG (optional output-file tag), LIMIT (optional, timing tests), RESCORE
# (optional assembly_protocol tag: re-score the assembly scope of frames not yet scored under it). Array index = shard.
set -euo pipefail
cd /scratch/mh7373/tps-cofolding
export PYTHONPATH=src:. OMP_NUM_THREADS=2 OPENMM_CPU_THREADS=2
# OpenMM 8.6.1 in the AMBER env compiles kernels with NVRTC 13.4; drivers reporting CUDA 13.3 reject that PTX
# (CUDA_ERROR_UNSUPPORTED_PTX_VERSION). Preload NVRTC 13.3 there, as scripts/slurm/run_energetics_amber.slurm does.
if [[ "$(nvidia-smi)" =~ CUDA\ (UMD\ )?Version:\ 13\.3 ]]; then  # no pipe: grep -q under pipefail is always false
  export LD_PRELOAD=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13
fi
.pixi/envs/default/bin/python -W ignore -m scripts.analysis.eftu_pooled_mbar.amber_strings_job \
  --cond "${COND}" --shard "${SLURM_ARRAY_TASK_ID}" --n-shards "${N_SHARDS}" --platform CUDA ${TAG:+--tag ${TAG}} ${LIMIT:+--limit ${LIMIT}} ${RESCORE:+--rescore-assembly ${RESCORE}}

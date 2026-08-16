#!/usr/bin/env bash
#SBATCH --job-name=ladder_of3p_iid
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public,h200_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/ladder_of3p_iid_%x_%j.out
#SBATCH --error=logs/slurm/ladder_of3p_iid_%x_%j.err
#
# IID OF3p+ConforNet samples for one transfer-ladder rung (200 steps, 3 recycles).
# Requires a real MSA already wired into data/of3p_queries/confornets/<id>.json.
set -euo pipefail

ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"

export TMPDIR="${SCRATCH}/tmp/ladder-iid/${SLURM_JOB_ID:-local}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export TORCH_HOME="${ROOT}/.cache/torch"
export PYTHONPATH="${WT}/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset LD_PRELOAD

mkdir -p "${TMPDIR}" "${WT}/logs/slurm" "${TRITON_CACHE_DIR}"
cd "${WT}"

if [[ -z "${RUNG:-}" ]]; then
  echo "ERROR: set RUNG=..." >&2
  exit 2
fi

N_SAMPLES="${N_SAMPLES:-32}"
N_STEPS="${N_STEPS:-200}"
NUM_RECYCLES="${NUM_RECYCLES:-3}"
OUT="${OUT:-${WT}/outputs/confornet_transfer_ladder/of3p_confornet_tm0287v2_iid}"

echo "============================================================"
echo "ladder OF3p IID  RUNG=${RUNG}  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "  n_samples=${N_SAMPLES} n_steps=${N_STEPS} recycles=${NUM_RECYCLES}"
nvidia-smi || true
echo "============================================================"

"${ROOT}/.pixi/envs/of3p/bin/python" -u scripts/sample_confornet_transfer_ladder_of3p.py \
  --rungs "${RUNG}" \
  --n-samples "${N_SAMPLES}" \
  --n-steps "${N_STEPS}" \
  --num-recycles "${NUM_RECYCLES}" \
  --device cuda:0 \
  -o "${OUT}"

echo "Finished RUNG=${RUNG}: $(date)"

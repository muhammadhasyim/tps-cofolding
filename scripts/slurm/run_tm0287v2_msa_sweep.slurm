#!/usr/bin/env bash
#SBATCH --job-name=tm0287v2_msa
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=h200_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/tm0287v2_msa_%A_%a.out
#SBATCH --error=logs/slurm/tm0287v2_msa_%A_%a.err
#
# One array task = one (arm, MSA depth). Does not train ConforNets.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/../.." && pwd)}"
WT="${WT:-${ROOT}}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"
ASSETS="${ASSETS:-${SCRATCH}/confornet_assets}"
CKPT="${CKPT:-${ROOT}/.cache/openfold/of3-p2-155k.pt}"
OF3P_PY="${OF3P_PY:-${ROOT}/.pixi/envs/of3p/bin/python}"
OUT="${OUT:-${WT}/outputs/tm0287v2_msa_sweep}"
TRAIN_DIR="${TRAIN_DIR:-}"

export TMPDIR="${TMPDIR:-${SCRATCH}/tmp/tm0287v2-msa/${SLURM_JOB_ID:-local}}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export TORCH_HOME="${ROOT}/.cache/torch"
export PYTHONPATH="${WT}/third_party/confornets${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
unset LD_PRELOAD

mkdir -p "${TMPDIR}" "${OUT}" "${WT}/logs/slurm" "${TRITON_CACHE_DIR}"
cd "${WT}"

extra=()
if [[ -n "${TRAIN_DIR}" ]]; then
  extra+=(--train-dir "${TRAIN_DIR}")
fi

"${OF3P_PY}" -u "${WT}/scripts/sweep_tm0287v2_msa.py" \
  --checkpoint "${CKPT}" \
  --assets-dir "${ASSETS}" \
  --output-dir "${OUT}" \
  --job-index "${SLURM_ARRAY_TASK_ID}" \
  --num-recycles 0 \
  "${extra[@]}"

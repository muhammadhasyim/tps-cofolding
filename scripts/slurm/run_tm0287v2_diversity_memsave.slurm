#!/usr/bin/env bash
#SBATCH --job-name=tm0287v2_memsave
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:l40s:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/tm0287v2_memsave_%A_%a.out
#SBATCH --error=logs/slurm/tm0287v2_memsave_%A_%a.err
#
# Sequential k=1 Pairformer + checkpointing (MEM_SAVE=1). Same pairwise
# coord MSE as official k=2, for L40S when H200 is blocked.
# Mark outputs coord_mse_mem_save. Do not mix with official batched numbers.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/../.." && pwd)}"
WT="${WT:-${ROOT}}"
export MODE="${MODE:-diversity}"
export MEM_SAVE=1
export NUM_RUNS="${NUM_RUNS:-1}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${SEED:-}" ]]; then
  export SEED="${SLURM_ARRAY_TASK_ID}"
fi
if [[ -z "${SEED:-}" ]]; then
  export SEED=0
fi
mkdir -p "${WT}/logs/slurm"
cd "${WT}"
bash "${WT}/scripts/run_tm0287v2_official_diversity.sh"

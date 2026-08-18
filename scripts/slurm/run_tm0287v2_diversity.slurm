#!/usr/bin/env bash
#SBATCH --job-name=tm0287v2_div
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=h200_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/tm0287v2_div_%A_%a.out
#SBATCH --error=logs/slurm/tm0287v2_div_%A_%a.err
#
# Official k=2 ConforNet diversity on TM_0287v2.
# H200 (141 GiB). L40S is too small for official batched k=2 Pairformer.
# This account cannot submit to h100 / h100_plus.
# Array jobs set SEED=$SLURM_ARRAY_TASK_ID (one official seed directory each).
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/../.." && pwd)}"
WT="${WT:-${ROOT}}"
export MODE="${MODE:-diversity}"
export NUM_RUNS="${NUM_RUNS:-1}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${SEED:-}" ]]; then
  export SEED="${SLURM_ARRAY_TASK_ID}"
fi
mkdir -p "${WT}/logs/slurm"
cd "${WT}"
bash "${WT}/scripts/run_tm0287v2_official_diversity.sh"

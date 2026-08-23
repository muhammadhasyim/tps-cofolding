#!/usr/bin/env bash
#SBATCH --job-name=memb_div
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=h200_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:h200:1
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/memb_div_%x_%A_%a.out
#SBATCH --error=logs/slurm/memb_div_%x_%A_%a.err
#
# Official k=2 ConforNet diversity, one seed per array task.
set -euo pipefail

# Greene copies this file to /opt/slurm/data; do not source via BASH_SOURCE.
_MEMB_LIB=""
for _cand in "${SLURM_SUBMIT_DIR:-}" "${ROOT:-}" "${WT:-}"; do
  if [[ -f "${_cand}/scripts/slurm/lib/resolve_membrane_job_root.sh" ]]; then
    _MEMB_LIB="${_cand}/scripts/slurm/lib/resolve_membrane_job_root.sh"
    break
  fi
done
if [[ -z "${_MEMB_LIB}" ]]; then
  echo "ERROR: cannot find scripts/slurm/lib/resolve_membrane_job_root.sh (SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset} ROOT=${ROOT:-unset})" >&2
  exit 2
fi
# shellcheck source=scripts/slurm/lib/resolve_membrane_job_root.sh
source "${_MEMB_LIB}"
unset _MEMB_LIB _cand
export MODE="${MODE:-diversity}"
if [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -z "${SEED:-}" ]]; then
  export SEED="${SLURM_ARRAY_TASK_ID}"
fi
mkdir -p "${WT}/logs/slurm"
cd "${WT}"
bash "${WT}/scripts/run_membrane_official_diversity.sh"

#!/usr/bin/env bash
#SBATCH --job-name=memb_eval
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/memb_eval_%x_%j.out
#SBATCH --error=logs/slurm/memb_eval_%x_%j.err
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
export MODE=eval
mkdir -p "${WT}/logs/slurm"
cd "${WT}"
bash "${WT}/scripts/run_membrane_official_diversity.sh"

#!/usr/bin/env bash
#SBATCH --job-name=memb_msa
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=8:00:00
#SBATCH --output=logs/slurm/memb_msa_%x_%j.out
#SBATCH --error=logs/slurm/memb_msa_%x_%j.err
#
# ColabFold MSA + OF3 batch for one membrane test case.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/../.." && pwd)}"
WT="${WT:-${ROOT}}"
export MODE=batches
mkdir -p "${WT}/logs/slurm"
cd "${WT}"
bash "${WT}/scripts/run_membrane_official_diversity.sh"

#!/usr/bin/env bash
#SBATCH --job-name=tm0287v2_msa_eval
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/tm0287v2_msa_eval_%j.out
#SBATCH --error=logs/slurm/tm0287v2_msa_eval_%j.err
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/../.." && pwd)}"
WT="${WT:-${ROOT}}"
cd "${WT}"
bash "${WT}/scripts/eval_tm0287v2_msa_sweep.sh"

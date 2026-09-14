#!/usr/bin/env bash
#SBATCH --job-name=of3p_ddp
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:2
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/of3p_ddp_%j.out
#SBATCH --error=logs/slurm/of3p_ddp_%j.err
#
# 2-GPU DDP shoot confirmation for PF0708 composite. Compare
# phase_timing.jsonl against a 1-GPU sweep cell of the same batch.
#
#   sbatch scripts/slurm/run_of3p_ddp_bench.slurm

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p logs/slurm

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

export NPROC="${NPROC:-2}"
export YAML="${YAML:-data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_opes_composite_pt_metad.yaml}"
export REPORT_DIR="${REPORT_DIR:-outputs/profile/of3p_pf0708_ddp2}"

bash scripts/run_of3p_ddp_bench.sh

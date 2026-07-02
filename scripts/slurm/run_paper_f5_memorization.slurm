#!/usr/bin/env bash
#SBATCH --job-name=paper_f5
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=a100_chemistry
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=24:00:00
#SBATCH --array=0-5
#SBATCH --mail-type=BEGIN,FAIL
#SBATCH --mail-user=mh7373@nyu.edu
#SBATCH --output=logs/paper_f5_%A_%a.out
#SBATCH --error=logs/paper_f5_%A_%a.err
#
# F5 memorization panel: one GPU job per memorization case (enhanced TPS+OPES).
#
# Submit from repo root:
#   sbatch scripts/slurm/run_paper_f5_memorization.slurm
#
# Chain after F2 array:
#   sbatch --dependency=afterok:<f2_jobid> scripts/slurm/run_paper_f5_memorization.slurm

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"

MEM_CASES=(
    mem_mdd_1a9u_low_sucos
    mem_mdd_1br5_mid_sucos
    mem_mdd_1std_mid_sucos
    mem_mdd_2nq6_low_sucos
    mem_mdd_4dgm_high_sucos
    mem_mdd_4huo_high_sucos
)

if [[ -n "${CASE_ID:-}" ]]; then
    TARGET="${CASE_ID}"
else
    TARGET="${MEM_CASES[${SLURM_ARRAY_TASK_ID:?}]}"
fi

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

PIXI="pixi run --frozen -e ${TPS_COFOLDING_PIXI_ENV}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/paper/memorization}"
N_MC_STEPS="${N_MC_STEPS:-200}"

echo "F5 memorization job: target=${TARGET} output_root=${OUTPUT_ROOT}"

set -x
${PIXI} python "${ROOT}/scripts/paper_run_memorization_panel.py" \
    --only "${TARGET}" \
    --output-root "${OUTPUT_ROOT}" \
    --n-mc-steps "${N_MC_STEPS}" \
    --device cuda:0
set +x

echo "F5 memorization finished for ${TARGET}: $(date)"

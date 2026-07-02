#!/usr/bin/env bash
#SBATCH --job-name=paper_f2
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=a100_chemistry
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:a100:1
#SBATCH --time=24:00:00
#SBATCH --array=0-9
#SBATCH --mail-type=BEGIN,FAIL
#SBATCH --mail-user=mh7373@nyu.edu
#SBATCH --output=logs/paper_f2_%A_%a.out
#SBATCH --error=logs/paper_f2_%A_%a.err
#
# F2 MDD panel: one GPU job per target, all three baseline modes (iid/plain-tps/enhanced).
#
# Submit from repo root:
#   sbatch scripts/slurm/run_paper_f2_panel.slurm
#
# Override a single target (no array):
#   sbatch --export=ALL,CASE_ID=1a9u --array=0 scripts/slurm/run_paper_f2_panel.slurm
#
# Retry missing modes only:
#   sbatch --export=ALL,CASE_ID=1br5,MODES=plain-tps,enhanced --array=0 \
#     scripts/slurm/run_paper_f2_panel.slurm

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"

PANEL_CASES=(
    1a9u 1br5 1dzm 1qy1 1std
    1sv3 2nq6 3nwb 4dgm 4huo
)

if [[ -n "${CASE_ID:-}" ]]; then
    TARGET="${CASE_ID}"
else
    TARGET="${PANEL_CASES[${SLURM_ARRAY_TASK_ID:?}]}"
fi

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

PIXI="pixi run --frozen -e ${TPS_COFOLDING_PIXI_ENV}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/paper/benchmarks}"
N_MC_STEPS="${N_MC_STEPS:-200}"
N_SAMPLES_IID="${N_SAMPLES_IID:-50}"
MODES="${MODES:-iid,plain-tps,enhanced}"

echo "F2 panel job: target=${TARGET} modes=${MODES} output_root=${OUTPUT_ROOT}"

set -x
${PIXI} python "${ROOT}/scripts/paper_run_benchmarks.py" \
    --manifest-set panel \
    --only "${TARGET}" \
    --output-root "${OUTPUT_ROOT}" \
    --n-mc-steps "${N_MC_STEPS}" \
    --n-samples-iid "${N_SAMPLES_IID}" \
    --modes "${MODES}" \
    --device cuda:0
set +x

echo "F2 panel finished for ${TARGET}: $(date)"

#!/bin/bash
#SBATCH --job-name=progress_page
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=96G
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/progress_page_%j.out
#
# Build the progress page on a compute node (CPU only). The composite
# estimators replay each cell's bias, which takes hours on a loaded login node.
#
#   sbatch scripts/slurm/run_progress_page_build.slurm
#
# Env: OUT_DIR (outputs/analysis/progress_report_build; must be on shared
# storage), BUILD_ARGS (extra flags, e.g. "--skip-convergence --skip-fes").

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=
OUT_DIR="${OUT_DIR:-outputs/analysis/progress_report_build}"
# shellcheck disable=SC2086
pixi run --frozen -e default python scripts/progress_report/build_progress_report.py --out-dir "${OUT_DIR}" ${BUILD_ARGS:-}

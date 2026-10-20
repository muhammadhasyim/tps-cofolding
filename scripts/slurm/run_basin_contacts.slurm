#!/bin/bash
#SBATCH --job-name=basin_contacts
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cpu_short
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=03:00:00
#SBATCH --output=logs/slurm/basin_contacts_%j.out
#
# Molecular mechanism of every basin (hydrogen bonds, contacts, salt bridges, named geometry; reweighted) for
# every target of the basin map, plus the configured targets missing from it (their maps are built with
# basin_structures.select_target and written beside the output). CPU only; read-only on the run data and on
# outputs/analysis/basin_structures. Writes outputs/analysis/basin_contacts/<target>/{<method>.json,summary.md}.
#
#   sbatch scripts/slurm/run_basin_contacts.slurm
#
# Env: TARGETS (space-separated, default all), METHODS (default all), OUT (output directory),
#      SELECTION (basin map, default outputs/analysis/basin_structures/selection.json),
#      EXTRA (more flags, e.g. "--hbond-angle 90" or "--members selection").

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
# The default env's python directly (`pixi run` re-points the shared editable install that live jobs import).
PY="${ROOT}/.pixi/envs/default/bin/python"
[ -x "${PY}" ] || PY=/scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python
export PYTHONPATH="${ROOT}/src:${ROOT}"
OUT="${OUT:-outputs/analysis/basin_contacts}"
SELECTION="${SELECTION:-outputs/analysis/basin_structures/selection.json}"
# shellcheck disable=SC2206
TGT=(${TARGETS:+--targets ${TARGETS}})
# shellcheck disable=SC2206
MTH=(${METHODS:+--methods ${METHODS}})
# shellcheck disable=SC2206
XTR=(${EXTRA:-})
echo "== basin_contacts $(date +%T) on $(hostname)"
"${PY}" scripts/progress_report/basin_contacts.py --build-missing --out "${OUT}" --selection "${SELECTION}" \
  "${TGT[@]}" "${MTH[@]}" "${XTR[@]}"
echo "== done $(date +%T)"

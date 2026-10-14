#!/bin/bash
#SBATCH --job-name=basin_structs
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=06:00:00
#SBATCH --output=logs/slurm/basin_structures_%j.out
#
# Structures behind the basins of each target's FES, for the progress page (CPU only):
#   select -> AMBER ff14SB/GAFF energies (amber_ff env) -> render (PyMOL) -> walker drift -> export3d (viewer data) -> assemble (basins.json).
# Read-only on the run data. Writes outputs/analysis/basin_structures/ (the page build picks up basins.json).
#
#   sbatch scripts/slurm/run_basin_structures.slurm
#
# Env: SET (run-set key, af3), WORK (output directory), TARGETS (space-separated, default all).

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
SET="${SET:-af3}"
WORK="${WORK:-outputs/analysis/basin_structures}"
NPROC="${SLURM_CPUS_PER_TASK:-32}"
AMBER_PY=/scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python
# shellcheck disable=SC2206
TGT=(${TARGETS:+--targets ${TARGETS}})
STAMP="$(date +%Y%m%d_%H%M)"
mkdir -p "${WORK}"
[ -f "${WORK}/basins.json" ] && cp -f "${WORK}/basins.json" "${WORK}/basins_prev_${STAMP}.json"
# The default env's python directly: `pixi run` cannot solve the CUDA virtual package on a CPU node.
PY="${ROOT}/.pixi/envs/default/bin/python"
[ -x "${PY}" ] || PY=/scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python
run() { PYTHONPATH="${ROOT}/src:${ROOT}" "${PY}" scripts/progress_report/basin_structures.py "$@" --work "${WORK}" --set "${SET}"; }

echo "== select $(date +%T)"
run select "${TGT[@]}"
echo "== amber energies $(date +%T)"
"${AMBER_PY}" scripts/progress_report/amber_energy.py "${WORK}/jobs.json" "${WORK}/energy.json" --procs "${NPROC}"
echo "== render $(date +%T)"
run render "${TGT[@]}"
echo "== drift $(date +%T)"
run drift "${TGT[@]}" | tee "${WORK}/drift.log"
echo "== export3d $(date +%T)"
run export3d
echo "== assemble $(date +%T)"
run assemble
echo "== done $(date +%T)"

#!/bin/bash
#SBATCH --job-name=tp_analysis
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public,h200_public,a100_chemistry
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --gres=gpu:1
#SBATCH --time=02:00:00
#SBATCH --output=logs/slurm/tp_analysis_%j.out
#
# Thermometers and gate table of tempering pilot cells.
#
# For every cell of CELLS under OUT_ROOT that has a checkpoint:
#   shell and structure thermometers (no model),
#   the Stein-ratio thermometer (loads the model, float32, uncompiled),
#   AMARO force norms, Laplacians and virials of every dumped round,
# then the gate table of OUT_ROOT. A step that fails is reported and the rest
# still run: a missing report leaves its gate "not measured".
#
# Env: OUT_ROOT, CELLS (space separated cell names; required), RUN_ROOT,
# CODE_ROOT (see run_oneopes_campaign.slurm), PIXI_ENV (default),
# SIGMA_PROBES ("0.3 1 3 10"), MAX_SAMPLES (64), STEIN_BATCH (8),
# BETA_HOT (0.7), TARGET_KL (1.0), AMARO (1).

set -uo pipefail
ROOT="${RUN_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${ROOT}" || exit 1
mkdir -p "${ROOT}/logs/slurm"
# shellcheck source=scripts/slurm/lib/pixi_env.sh
source "${ROOT}/scripts/slurm/lib/pixi_env.sh"

: "${OUT_ROOT:?set OUT_ROOT to the directory holding the cell outputs}"
: "${CELLS:?set CELLS to the cell names to analyse}"
CODE="${CODE_ROOT:-${ROOT}}"
PIXI_ENV="${PIXI_ENV:-default}"
PIXI="pixi run --frozen -e ${PIXI_ENV}"
export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"
# shellcheck disable=SC2206
PROBES=(${SIGMA_PROBES:-0.3 1 3 10})
CAMPAIGNS="${CODE}/data/campaigns/studies/tempering_pilot"

export OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 PYTHONUNBUFFERED=1
# The AMARO checkpoint and torchmd-net live with the caches, not with the code.
ENVV=(
  env
  PYTHONPATH="${CODE}/src:${ROOT}/third_party/torchmd-net${PYTHONPATH:+:${PYTHONPATH}}"
  TPS_AMARO_CKPT="${TPS_AMARO_CKPT:-${ROOT}/.cache/amaro/amaro_v1.0.ckpt}"
)

echo "============================================================"
echo "tempering pilot analysis  job=${SLURM_JOB_ID:-local}  host=$(hostname)  $(date)"
echo "  OUT_ROOT=${OUT_ROOT}"
echo "  CELLS=${CELLS}"
echo "  ROOT=${ROOT}  CODE_ROOT=${CODE}"
nvidia-smi || true
echo "============================================================"

failed=0
_step() {
  echo "--- $*"
  if ! "$@"; then
    echo "FAILED: $*" >&2
    failed=$((failed + 1))
  fi
}

for cell in ${CELLS}; do
  dir="${OUT_ROOT}/${cell}"
  if [[ ! -d "${dir}/checkpoints" ]]; then
    echo "skip ${cell}: no checkpoints under ${dir}" >&2
    continue
  fi
  _step ${PIXI} "${ENVV[@]}" python "${CODE}/scripts/tempering_thermometer.py" shell "${dir}" \
    --beta-hot "${BETA_HOT:-0.7}" --target-kl "${TARGET_KL:-1.0}"
  _step ${PIXI} "${ENVV[@]}" python "${CODE}/scripts/tempering_thermometer.py" structure "${dir}"
  _step ${PIXI} "${ENVV[@]}" python "${CODE}/scripts/tempering_thermometer.py" model "${dir}" \
    --yaml "${CAMPAIGNS}/${cell}.yaml" --sigma-probe "${PROBES[@]}" \
    --max-samples "${MAX_SAMPLES:-64}" --batch "${STEIN_BATCH:-8}" --device cuda:0
  if [[ "${AMARO:-1}" == "1" ]]; then
    _step ${PIXI} "${ENVV[@]}" python "${CODE}/scripts/eval_cvs_on_checkpoints.py" "${dir}" \
      --cvs amaro_energy amaro_force_sq amaro_laplacian amaro_virial --device cuda
    # One band per rung: a pilot rung holds as many walkers as its neighbours.
    _step ${PIXI} "${ENVV[@]}" python "${CODE}/scripts/amaro_boltzmann_report.py" "${dir}" \
      --beta-bands 16
  fi
done

_step ${PIXI} "${ENVV[@]}" python "${CODE}/scripts/tempering_pilot_report.py" "${OUT_ROOT}"
echo "Finished: $(date) failed_steps=${failed}"
exit "$(( failed > 0 ? 1 : 0 ))"

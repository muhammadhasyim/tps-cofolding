#!/usr/bin/env bash
# Submit short calibrated OneOPES validation cells (25k rounds) for gate check.
#
# After jobs finish:
#   pixi run python scripts/check_calibration_validation_gate.py \
#     --run-dir outputs/calibration_validation/boltz2/chignolin
#
# Usage (from repo root):
#   bash scripts/slurm/submit_calibration_validation.sh
#   DRY_RUN=1 bash scripts/slurm/submit_calibration_validation.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-48:00:00}"
if [[ "${QOS}" == "gpu168" && "${TIME_LIMIT}" == "48:00:00" ]]; then
  # gpu168 rejects walltime <= 48h; validation runs need only ~1 day but must exceed 48h.
  TIME_LIMIT="48:01:00"
fi
N_ROUNDS="${N_ROUNDS:-25000}"
RESUME="${RESUME:-auto}"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/calibration_validation/boltz2}"

# shellcheck disable=SC2206
TARGETS=(${TARGETS:-chignolin P79345})

_submit() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch $*" >&2
    printf '%s\n' "DRY_RUN_JOBID"
  else
    sbatch --parsable "$@"
  fi
}

echo "Submitting calibration validation cells"
echo "  qos=${QOS}  n_rounds=${N_ROUNDS}  resume=${RESUME}  out_root=${OUT_ROOT}"
echo ""

for target in "${TARGETS[@]}"; do
  out="${OUT_ROOT}/${target}"
  jobid="$(_submit \
    --job-name="pl_boltz2_${target}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres="${GRES}" \
    --qos="${QOS}" \
    --time="${TIME_LIMIT}" \
    --export=ALL,TARGET="${target}",MODEL=boltz2,MODE=prod,N_ROUNDS="${N_ROUNDS}",OUTPUT="${out}",RESUME="${RESUME}",SKIP_PREP=0 \
    "${SBATCH_FILE}")"
  echo "  ${target} -> ${jobid}  OUTPUT=${out}"
done

echo ""
echo "Gate check after completion:"
echo "  pixi run python scripts/check_calibration_validation_gate.py --run-dir ${OUT_ROOT}/TARGET"

#!/usr/bin/env bash
# Submit official k=2 diversity for membrane proteins other than TM_0287v2.
# Each protein is its own ColabFold MSA + 20-seed H200 array (800 samples).
# paper: coord_mse, R=1. Does not submit the already-running TM_0287v2 jobs.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
if [[ -z "${OF3P_PY:-}" || ! -x "${OF3P_PY}" ]]; then
  OF3P_PY="${ROOT}/.pixi/envs/of3p/bin/python"
fi
if [[ ! -x "${OF3P_PY}" ]]; then
  echo "ERROR: of3p python missing: ${OF3P_PY}" >&2
  exit 2
fi
OBJECTIVE="${OBJECTIVE:-coord_mse}"
OUT_ROOT="${OUT_ROOT:-${WT}/outputs/membrane_paper_colabfold}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"

mapfile -t CASES < <(
  PYTHONPATH="${WT}${PYTHONPATH:+:$PYTHONPATH}" "${OF3P_PY}" - <<'PY'
from scripts.membrane_targets import other_membrane_test_cases
print("\n".join(other_membrane_test_cases()))
PY
)

if [[ "${#CASES[@]}" -eq 0 ]]; then
  echo "ERROR: no membrane test cases besides TM_0287v2" >&2
  exit 2
fi

echo "submitting ${#CASES[@]} proteins (${OBJECTIVE}, R=1, 20 seeds each)"
for TEST_CASE in "${CASES[@]}"; do
  out="${OUT_ROOT}/${TEST_CASE}"
  mkdir -p "${out}"
  bid="$(sbatch --parsable --job-name="msa_${TEST_CASE}" \
    --export=ALL,MODE=batches,TEST_CASE="${TEST_CASE}",OUT="${out}" \
    "${WT}/scripts/slurm/run_membrane_batches.slurm")"
  did="$(sbatch --parsable --job-name="div_${TEST_CASE}" \
    --dependency=afterok:"${bid}" \
    --array=0-19 \
    --export=ALL,MODE=diversity,NUM_RECYCLES=0,NUM_SAMPLES=5,NUM_STEPS=200,OBJECTIVE="${OBJECTIVE}",TEST_CASE="${TEST_CASE}",OUT="${out}" \
    "${WT}/scripts/slurm/run_membrane_diversity.slurm")"
  eid="$(sbatch --parsable --job-name="eval_${TEST_CASE}" \
    --dependency=afterok:"${did}" \
    --export=ALL,MODE=eval,TEST_CASE="${TEST_CASE}",OUT="${out}" \
    "${WT}/scripts/slurm/run_membrane_eval.slurm")"
  echo "${TEST_CASE}  batches=${bid}  diversity=${did}  eval=${eid}  out=${out}"
done

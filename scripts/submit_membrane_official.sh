#!/usr/bin/env bash
# Submit official k=2 diversity for membrane proteins other than TM_0287v2.
# Each protein is its own ColabFold MSA + 20-seed H200 array (800 samples).
# paper: coord_mse, R=1. Does not submit the already-running TM_0287v2 jobs.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# Pin to this checkout so a leaked ROOT from tps-cofolding-git-ops cannot win.
ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"
WT="${ROOT}"
OF3P_PY="${ROOT}/.pixi/envs/of3p/bin/python"
if [[ ! -x "${OF3P_PY}" ]]; then
  echo "ERROR: of3p python missing: ${OF3P_PY}" >&2
  exit 2
fi
OBJECTIVE="${OBJECTIVE:-coord_mse}"
NUM_RECYCLES="${NUM_RECYCLES:-0}"
NUM_SAMPLES="${NUM_SAMPLES:-5}"
NUM_STEPS="${NUM_STEPS:-200}"
ASSETS="${ASSETS:-/scratch/mh7373/confornet_assets}"
OUT_ROOT="${OUT_ROOT:-${WT}/outputs/membrane_paper_colabfold}"
SKIP_MSA="${SKIP_MSA:-0}"
FORCE_MSA="${FORCE_MSA:-0}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"

# Job knobs only. Do not export the full submitter environment.
# ROOT must be listed: Greene copies the #SBATCH file to /opt/slurm/data,
# so the job cannot infer the checkout from BASH_SOURCE.
_export_job() {
  local mode="$1"
  printf 'MODE=%s,TEST_CASE=%s,OUT=%s,OBJECTIVE=%s,NUM_RECYCLES=%s,NUM_SAMPLES=%s,NUM_STEPS=%s,ROOT=%s,WT=%s' \
    "${mode}" "${TEST_CASE}" "${out}" "${OBJECTIVE}" "${NUM_RECYCLES}" \
    "${NUM_SAMPLES}" "${NUM_STEPS}" "${ROOT}" "${WT}"
}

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
  batch="${ASSETS}/membrane/batch/${TEST_CASE}.pt"
  if [[ "${FORCE_MSA}" != "1" && ( "${SKIP_MSA}" == "1" || -f "${batch}" ) ]]; then
    if [[ ! -f "${batch}" ]]; then
      echo "ERROR: SKIP_MSA=1 but missing ${batch}" >&2
      exit 2
    fi
    did="$(sbatch --parsable --job-name="div_${TEST_CASE}" \
      --array=0-19 \
      --export="$(_export_job diversity)" \
      "${WT}/scripts/slurm/run_membrane_diversity.slurm")"
    eid="$(sbatch --parsable --job-name="eval_${TEST_CASE}" \
      --dependency=afterok:"${did}" \
      --export="$(_export_job eval)" \
      "${WT}/scripts/slurm/run_membrane_eval.slurm")"
    echo "${TEST_CASE}  batches=local  diversity=${did}  eval=${eid}  out=${out}"
  else
    bid="$(sbatch --parsable --job-name="msa_${TEST_CASE}" \
      --export="$(_export_job batches)" \
      "${WT}/scripts/slurm/run_membrane_batches.slurm")"
    did="$(sbatch --parsable --job-name="div_${TEST_CASE}" \
      --dependency=afterok:"${bid}" \
      --array=0-19 \
      --export="$(_export_job diversity)" \
      "${WT}/scripts/slurm/run_membrane_diversity.slurm")"
    eid="$(sbatch --parsable --job-name="eval_${TEST_CASE}" \
      --dependency=afterok:"${did}" \
      --export="$(_export_job eval)" \
      "${WT}/scripts/slurm/run_membrane_eval.slurm")"
    echo "${TEST_CASE}  batches=${bid}  diversity=${did}  eval=${eid}  out=${out}"
  fi
done

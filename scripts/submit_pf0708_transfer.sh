#!/usr/bin/env bash
# Rank membrane cases vs PF0708 and submit IID / transfer / eval jobs.
# Transfer-ladder extras (INCLUDE_LADDER=1): OCC_13226 TSIB_1728 TM_1701
# LADDER_ONLY=1 skips the official five and submits only those three.
# Do not export the submitter environment. SKIP if step-20 adapters are missing.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"
WT="${ROOT}"
DEFAULT_PY="${DEFAULT_PY:-${ROOT}/.pixi/envs/default/bin/python}"
ASSETS="${ASSETS:-/scratch/mh7373/confornet_assets}"
OUT_ROOT="${OUT_ROOT:-${WT}/outputs/membrane_pf0708_transfer}"
DIV_ROOT="${DIV_ROOT:-${WT}/outputs/membrane_paper_colabfold_dist/PF0708/diversity/membrane/PF0708}"
RANK_JSON="${RANK_JSON:-${OUT_ROOT}/target_rank.json}"
DRY_RUN="${DRY_RUN:-0}"
mkdir -p "${WT}/logs/slurm" "${OUT_ROOT}"
cd "${WT}"

if [[ ! -x "${DEFAULT_PY}" ]]; then
  echo "ERROR: default python missing: ${DEFAULT_PY}" >&2
  exit 2
fi

_export_job() {
  local mode="$1"
  local arm="$2"
  local out="$3"
  local extra=""
  if [[ "${mode}" == "xfer" ]]; then
    extra=",DIV_ROOT=${DIV_ROOT},SAVE_STEP=${4:-20},NUM_SAMPLES=${5:-25}"
  elif [[ "${mode}" == "baseline" ]]; then
    extra=",NUM_SEEDS=${NUM_SEEDS:-20},NUM_SAMPLES=${NUM_SAMPLES:-5}"
  fi
  printf 'MODE=%s,ARM=%s,TEST_CASE=%s,OUT=%s,ASSETS=%s,NUM_STEPS=%s,NUM_RECYCLES=%s,ROOT=%s,WT=%s%s' \
    "${mode}" "${arm}" "${TEST_CASE}" "${out}" "${ASSETS}" \
    "${NUM_STEPS:-200}" "${NUM_RECYCLES:-0}" "${ROOT}" "${WT}" "${extra}"
}

_count_adapters() {
  local step="$1"
  local n=0
  local seed idx
  for seed in 0 1; do
    for idx in 0 1; do
      if [[ -f "${DIV_ROOT}/seed_${seed}/PF0708_step_${step}_confornet_${idx}.pt" ]]; then
        n=$((n + 1))
      fi
    done
  done
  printf '%s' "${n}"
}

n20="$(_count_adapters 20)"
if [[ "${n20}" -lt 4 ]]; then
  echo "SKIP: need 4 PF0708 step-20 adapters under ${DIV_ROOT} (found ${n20})"
  exit 0
fi

"${DEFAULT_PY}" -u "${WT}/scripts/rank_membrane_vs_pf0708.py" \
  --output "${RANK_JSON}"

mapfile -t SELECTED < <(
  "${DEFAULT_PY}" - <<PY
import json
from pathlib import Path
payload = json.loads(Path("${RANK_JSON}").read_text(encoding="utf-8"))
print("\\n".join(payload["selected"]))
PY
)

if [[ "${#SELECTED[@]}" -ne 5 ]]; then
  echo "ERROR: expected 5 selected targets in ${RANK_JSON}" >&2
  exit 2
fi

NEAR=("${SELECTED[0]}" "${SELECTED[1]}" "${SELECTED[2]}")
INCLUDE_LADDER="${INCLUDE_LADDER:-1}"
LADDER=()
if [[ "${INCLUDE_LADDER}" == "1" ]]; then
  mapfile -t LADDER < <(
    "${DEFAULT_PY}" -c "import sys; sys.path.insert(0, '${WT}'); from scripts.pf0708_transfer_ladder import ladder_names; print('\\n'.join(ladder_names()))"
  )
  for _ladder in "${LADDER[@]}"; do
    NEAR+=("${_ladder}")
  done
fi

_sbatch() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY sbatch $*" >&2
    echo "dry"
    return 0
  fi
  sbatch --parsable "$@"
}

LADDER_ONLY="${LADDER_ONLY:-0}"
if [[ "${LADDER_ONLY}" == "1" ]]; then
  if [[ "${#LADDER[@]}" -eq 0 ]]; then
    echo "ERROR: LADDER_ONLY=1 but INCLUDE_LADDER did not produce cases" >&2
    exit 2
  fi
  SUBMIT_CASES=("${LADDER[@]}")
else
  SUBMIT_CASES=("${SELECTED[@]}")
  if [[ "${#LADDER[@]}" -gt 0 ]]; then
    SUBMIT_CASES+=("${LADDER[@]}")
  fi
fi
if [[ -n "${TEST_CASES:-}" ]]; then
  read -r -a SUBMIT_CASES <<< "${TEST_CASES}"
  NEAR=("${SUBMIT_CASES[@]}")
fi
echo "selected: ${SELECTED[*]}"
echo "ladder: ${LADDER[*]}"
echo "submit: ${SUBMIT_CASES[*]}"
echo "step-5 arms: ${NEAR[*]}"

for TEST_CASE in "${SUBMIT_CASES[@]}"; do
  out="${OUT_ROOT}/${TEST_CASE}"
  mkdir -p "${out}"
  batch="${ASSETS}/membrane/batch/${TEST_CASE}.pt"
  if [[ ! -f "${batch}" ]]; then
    echo "ERROR: missing ${batch}" >&2
    exit 2
  fi
  iid="$(_sbatch --job-name="iid_${TEST_CASE}" \
    --export="$(_export_job baseline iid "${out}")" \
    "${WT}/scripts/slurm/run_pf0708_transfer.slurm")"
  x20="$(_sbatch --job-name="x20_${TEST_CASE}" \
    --export="$(_export_job xfer xfer_step20 "${out}" 20 25)" \
    "${WT}/scripts/slurm/run_pf0708_transfer.slurm")"
  deps="afterok:${iid}:${x20}"
  x5=""
  do_step5=0
  for _n in "${NEAR[@]}"; do
    if [[ "${TEST_CASE}" == "${_n}" ]]; then
      do_step5=1
      break
    fi
  done
  if [[ "${do_step5}" -eq 1 ]]; then
    n5="$(_count_adapters 5)"
    if [[ "${n5}" -lt 4 ]]; then
      echo "ERROR: step-5 arm requested for ${TEST_CASE} but found ${n5} adapters" >&2
      exit 2
    fi
    x5="$(_sbatch --job-name="x5_${TEST_CASE}" \
      --export="$(_export_job xfer xfer_step5 "${out}" 5 25)" \
      "${WT}/scripts/slurm/run_pf0708_transfer.slurm")"
    deps="${deps}:${x5}"
  fi
  eid="$(_sbatch --job-name="eval_${TEST_CASE}" \
    --dependency="${deps}" \
    --export="$(_export_job eval eval "${out}")" \
    "${WT}/scripts/slurm/run_pf0708_transfer_eval.slurm")"
  echo "${TEST_CASE}  iid=${iid}  xfer20=${x20}  xfer5=${x5:-skip}  eval=${eid}  out=${out}"
done

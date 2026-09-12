#!/usr/bin/env bash
# Official USAlign eval + apo/holo RMSD FES for one PF0708-transfer protein.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
ASSETS="${ASSETS:-/scratch/mh7373/confornet_assets}"
TEST_CASE="${TEST_CASE:?TEST_CASE is required}"
OUT="${OUT:?OUT is required}"
OF3P_PY="${OF3P_PY:-${ROOT}/.pixi/envs/of3p/bin/python}"
DEFAULT_PY="${DEFAULT_PY:-${ROOT}/.pixi/envs/default/bin/python}"
USALIGN="${WT}/third_party/confornets/packages/USalign"

export PYTHONPATH="${WT}:${WT}/third_party/confornets${PYTHONPATH:+:$PYTHONPATH}"
cd "${WT}/third_party/confornets"

if [[ ! -x "${OF3P_PY}" ]]; then
  echo "ERROR: of3p python missing: ${OF3P_PY}" >&2
  exit 2
fi
if [[ ! -x "${USALIGN}" ]]; then
  echo "ERROR: USalign binary missing at ${USALIGN}" >&2
  exit 2
fi

mkdir -p "${OUT}/eval"

_eval_arm() {
  local arm="$1"
  local mode="$2"
  local samples="${OUT}/${arm}/membrane"
  if [[ ! -d "${samples}" ]]; then
    echo "skip ${arm}: missing ${samples}"
    return 0
  fi
  "${OF3P_PY}" -u -m scripts.evaluate \
    --samples-dir "${samples}" \
    --benchmark membrane \
    --mode "${mode}" \
    --assets-dir "${ASSETS}" \
    --test-cases "${TEST_CASE}" \
    --n-jobs "${N_JOBS:-8}" \
    --output "${OUT}/eval/${arm}.pkl"
  "${DEFAULT_PY}" -u "${WT}/scripts/plot_tm0287v2_official_fes.py" \
    --eval-pkl "${OUT}/eval/${arm}.pkl" \
    --target-id "${TEST_CASE}" \
    --label "${arm}" \
    --output-dir "${OUT}/eval/${arm}_fes"
}

_eval_arm iid of3p
_eval_arm xfer_step20 transfer
_eval_arm xfer_step5 transfer

if [[ -f "${OUT}/eval/xfer_step20_fes/rmsd_by_state.npz" && -f "${OUT}/eval/iid_fes/rmsd_by_state.npz" ]]; then
  "${DEFAULT_PY}" -u "${WT}/scripts/plot_tm0287v2_official_fes.py" \
    --eval-pkl "${OUT}/eval/xfer_step20.pkl" \
    --target-id "${TEST_CASE}" \
    --label "xfer_step20_vs_iid" \
    --control-rmsd "${OUT}/eval/iid_fes/rmsd_by_state.npz" \
    --output-dir "${OUT}/eval/overlay_step20"
fi

if [[ -f "${OUT}/eval/xfer_step5_fes/rmsd_by_state.npz" && -f "${OUT}/eval/iid_fes/rmsd_by_state.npz" ]]; then
  "${DEFAULT_PY}" -u "${WT}/scripts/plot_tm0287v2_official_fes.py" \
    --eval-pkl "${OUT}/eval/xfer_step5.pkl" \
    --target-id "${TEST_CASE}" \
    --label "xfer_step5_vs_iid" \
    --control-rmsd "${OUT}/eval/iid_fes/rmsd_by_state.npz" \
    --output-dir "${OUT}/eval/overlay_step5"
fi

"${DEFAULT_PY}" -u "${WT}/scripts/compare_pf0708_transfer_fes.py" \
  --root "${OUT}/.." \
  --test-case "${TEST_CASE}" \
  --output "${OUT}/eval/transfer_vs_iid.json"

echo "Finished eval ${TEST_CASE}: $(date)"

#!/usr/bin/env bash
# Score every MSA-sweep arm with official evaluate.py + the 2D FES plotter.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"
ASSETS="${ASSETS:-${SCRATCH}/confornet_assets}"
OUT="${OUT:-${WT}/outputs/tm0287v2_msa_sweep}"
OF3P_PY="${OF3P_PY:-${ROOT}/.pixi/envs/of3p/bin/python}"
DEFAULT_PY="${DEFAULT_PY:-${ROOT}/.pixi/envs/default/bin/python}"

export PYTHONPATH="${WT}/third_party/confornets${PYTHONPATH:+:$PYTHONPATH}"
cd "${WT}/third_party/confornets"

for arm in baseline confornet; do
  for depth in 1024 256 64 8; do
    label="${arm}_msa${depth}"
    samples="${OUT}/${label}/membrane"
    if [[ ! -d "${samples}" ]]; then
      echo "skip missing ${samples}"
      continue
    fi
    "${OF3P_PY}" -u -m scripts.evaluate \
      --samples-dir "${samples}" \
      --benchmark membrane \
      --mode of3p \
      --assets-dir "${ASSETS}" \
      --test-cases TM_0287v2 \
      --output "${OUT}/${label}/eval.pkl"
  done
done

"${DEFAULT_PY}" -u "${WT}/scripts/plot_tm0287v2_msa_sweep.py" \
  --sweep-root "${OUT}" \
  --output-dir "${OUT}/fes"

#!/usr/bin/env bash
#SBATCH --job-name=tm0287v2_cfmsa
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=32G
#SBATCH --time=4:00:00
#SBATCH --output=logs/slurm/tm0287v2_cfmsa_%j.out
#SBATCH --error=logs/slurm/tm0287v2_cfmsa_%j.err
#
# Official ColabFold MSA for TM_0287v2 via align-msa-server, then rebuild
# the OF3 batch so diversity training can redraw 1024 MSA rows each step.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/../.." && pwd)}"
WT="${WT:-${ROOT}}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"
ASSETS="${ASSETS:-${SCRATCH}/confornet_assets}"
OF3P_PY="${OF3P_PY:-${ROOT}/.pixi/envs/of3p/bin/python}"
export PYTHONPATH="${WT}:${WT}/third_party/openfold-3:${WT}/third_party/confornets${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TMPDIR="${TMPDIR:-${SCRATCH}/tmp/tm0287v2-colabfold/${SLURM_JOB_ID:-local}}"
unset LD_PRELOAD

mkdir -p "${TMPDIR}" "${WT}/logs/slurm"
cd "${WT}"

if [[ ! -x "${OF3P_PY}" ]]; then
  echo "ERROR: of3p python missing: ${OF3P_PY}" >&2
  exit 2
fi

echo "============================================================"
echo "TM_0287v2 ColabFold MSA  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "============================================================"

FORCE_FLAG=()
if [[ "${FORCE:-0}" == "1" ]]; then
  FORCE_FLAG+=(--force)
fi

"${OF3P_PY}" -u "${WT}/scripts/fetch_tm0287v2_colabfold_msa.py" \
  --root "${WT}" \
  --min-rows 1024 \
  "${FORCE_FLAG[@]}"

"${OF3P_PY}" -u "${WT}/scripts/prep_tm0287v2_official_batches.py" \
  --root "${WT}" \
  --assets-dir "${ASSETS}" \
  --msa-source colabfold \
  --min-msa-rows 1024

echo "Finished: $(date)"

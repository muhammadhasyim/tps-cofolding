#!/usr/bin/env bash
# Submit the TM_0287v2 MSA-depth sweep on H200.
# Jobs 0-3: OF3p baseline at 1024/256/64/8 rows.
# Jobs 4-7: 1024-trained ConforNets sampled at those same depths.
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"

# Frozen affines trained at default 1024-row MSA (completed official seed_0).
export TRAIN_DIR="${TRAIN_DIR:-${WT}/outputs/tm0287v2_official/diversity/membrane/TM_0287v2}"
if ! compgen -G "${TRAIN_DIR}/seed_*/*confornet_*.pt" > /dev/null; then
  echo "ERROR: no 1024-trained ConforNet checkpoints in ${TRAIN_DIR}" >&2
  exit 2
fi

SWEEP_ID="$(sbatch --parsable --array=0-7 --export=ALL \
  "${WT}/scripts/slurm/run_tm0287v2_msa_sweep.slurm")"
sbatch --dependency=afterok:"${SWEEP_ID}" --export=ALL \
  "${WT}/scripts/slurm/run_tm0287v2_msa_eval.slurm"
echo "msa sweep ${SWEEP_ID}"

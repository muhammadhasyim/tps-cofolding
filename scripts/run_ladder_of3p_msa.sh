#!/usr/bin/env bash
# OpenFold3 ColabFold MSA server for the five transfer-ladder rungs.
set -euo pipefail
ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
source "${ROOT}/scripts/pixi/env.sh"
export PYTHONPATH="${WT}/src${PYTHONPATH:+:$PYTHONPATH}"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
cd "${WT}"
mkdir -p logs
OF3P="${ROOT}/.pixi/envs/of3p/bin/python"
exec "$OF3P" -u scripts/prep_confornet_transfer_ladder_of3p_msa.py "$@"

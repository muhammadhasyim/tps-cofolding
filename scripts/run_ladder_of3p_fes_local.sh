#!/usr/bin/env bash
# Local L40S runner for the OF3p+ConforNet transfer-ladder FES smoke.
set -euo pipefail
ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
source "${ROOT}/scripts/pixi/env.sh"
export PYTHONPATH="${WT}/src${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export PATH="${ROOT}/.pixi/envs/of3p/bin:${PATH}"
cd "${WT}"
mkdir -p logs
OF3P="${ROOT}/.pixi/envs/of3p/bin/python"
exec "$OF3P" -u scripts/sample_confornet_transfer_ladder_of3p.py "$@"

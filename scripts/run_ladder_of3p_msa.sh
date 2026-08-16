#!/usr/bin/env bash
# Scratch-only AF2 MSA search for the five transfer-ladder rungs.
set -euo pipefail
ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"
source "${ROOT}/scripts/pixi/env.sh"
export PYTHONPATH="${WT}/src:${WT}${PYTHONPATH:+:$PYTHONPATH}"
export TMPDIR="${TMPDIR:-${SCRATCH}/tmp/ladder-msa}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${ROOT}/.cache/xdg}"
export SINGULARITY_CACHEDIR="${SINGULARITY_CACHEDIR:-${SCRATCH}/.singularity}"
export APPTAINER_CACHEDIR="${APPTAINER_CACHEDIR:-${SCRATCH}/.singularity}"
unset LD_PRELOAD
mkdir -p "${TMPDIR}" "${SINGULARITY_CACHEDIR}" logs
cd "${WT}"
PY="${ROOT}/.pixi/envs/default/bin/python"
exec "$PY" -u scripts/search_ladder_of3p_msa_af2.py "$@"

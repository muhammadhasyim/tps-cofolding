#!/usr/bin/env bash
# Chignolin under OPES MetaD on one GPU, from the repository root:
#
#   examples/chignolin/run.sh                 1,000 rounds into runs/example_chignolin
#   ROUNDS=3000 examples/chignolin/run.sh     continue the same run to round 3,000
#   DRY_RUN=1 examples/chignolin/run.sh       check the campaign on the CPU and print the replica layout
#
# The first call fetches the prepared Boltz-2 input of chignolin and, if they are not there yet, the Boltz-2 weights
# (4.1 GB, into BOLTZ_CACHE or ~/.boltz). A run started again resumes from its newest checkpoint.
set -euo pipefail

ROUNDS="${ROUNDS:-1000}"
OUT="${OUT:-runs/example_chignolin}"
CAMPAIGN=examples/chignolin/campaign.yaml

if [[ ! -f "${CAMPAIGN}" ]]; then
  echo "run this script from the repository root" >&2
  exit 2
fi

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exec tps-cofolding run "${CAMPAIGN}" --output "${OUT}" --rounds "${ROUNDS}" --dry-run
fi

tps-cofolding fetch --cells matrix/chignolin/opes_metad --tier data

# As in the paper's runs: one thread for the numerical libraries (the GPU does the work), expandable CUDA memory
# segments, and checkpoints written in the background.
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"

# All 32 walkers of the replica go through the model in one call.
tps-cofolding run "${CAMPAIGN}" --output "${OUT}" --rounds "${ROUNDS}" --walkers-per-call 32

#!/usr/bin/env bash
# Run one cell of the paper on one GPU, as the paper's runs were started.
#
#   reproduce/launch/run_cell.sh <case> <target> <method>        (from the repository root)
#   reproduce/launch/run_cell.sh matrix chignolin iid
#
# The campaign, the walkers per model call and the round ceiling come from reproduce/launch/cells/<case>.tsv, the
# seed from reproduce/index.yaml (python reproduce/launch/cell.py prints them). A run resumes from its newest
# checkpoint when started again.
#
# Environment (all optional):
#   ROUNDS          round ceiling in place of the cell list's (ANALYSED_ROUND of `cell.py` is the round the paper
#                   analysed)
#   OUTPUT_ROOT     folder of the run folders, default runs; the run goes to $OUTPUT_ROOT/<case>/<target>/<method>
#   BOLTZ_CACHE     folder of the Boltz-2 weights (default ~/.boltz; tps-cofolding fetch puts them there)
#   TPS_AMARO_CKPT  the AMARO weights, for the three Runs N' Poses cells
#   PYTHON          the Python that has tps-cofolding installed (default python)
#   DRY_RUN=1       check the campaign and print its replica layout on the CPU; sample nothing
#
# Settings carried over from the paper's runs: one thread for the numerical libraries (the GPU does the work),
# expandable CUDA memory segments, four compiled batch sizes, checkpoints written in the background, and a
# per-job Triton cache. SIGUSR1 (sent by submit.sh 30 minutes before the time limit) makes the run write a
# checkpoint after the round in flight and stop.
set -euo pipefail

if [[ $# -ne 3 ]]; then
  echo "usage: $0 <case> <target> <method>   (python reproduce/launch/cell.py --list shows the cells)" >&2
  exit 2
fi
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python}"
if [[ "${PYTHON}" == */* && -x "${PYTHON}" ]]; then
  _PY_BIN_DIR="$(cd "$(dirname "${PYTHON}")" && pwd)"
  export PATH="${_PY_BIN_DIR}:${PATH}"
  export CONDA_PREFIX="${CONDA_PREFIX:-$(cd "${_PY_BIN_DIR}/.." && pwd)}"
fi
if [[ -n "${LD_PRELOAD:-}" && ! -f "${LD_PRELOAD}" ]]; then
  unset LD_PRELOAD
fi

declare -A CELL
while IFS='=' read -r key value; do
  CELL["${key}"]="${value}"
done < <("${PYTHON}" -B "${HERE}/cell.py" "$1" "$2" "$3" --output-root "${OUTPUT_ROOT:-runs}" ${ROUNDS:+--rounds "${ROUNDS}"} ${CAMPAIGNS_DIR:+--campaigns-dir "${CAMPAIGNS_DIR}"})

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TPS_COMPILE_BATCH_BUCKETS="${TPS_COMPILE_BATCH_BUCKETS:-4}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"

ARGS=(run "${CELL[CAMPAIGN]}" --output "${CELL[OUTPUT]}" --rounds "${CELL[ROUNDS]}" --seed "${CELL[SEED]}"
      --walkers-per-call "${CELL[WALKERS_PER_CALL]}")
echo "cell ${CELL[CASE]}/${CELL[TARGET]}/${CELL[METHOD]}: tps-cofolding ${ARGS[*]}"
echo "  (the paper analysed round ${CELL[ANALYSED_ROUND]:-none})"

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  exec "${PYTHON}" -m tps_cofolding.cli.main "${ARGS[@]}" --dry-run
fi

if [[ -n "${PREFLIGHT_CMD:-}" ]]; then
  eval "${PREFLIGHT_CMD}"
fi

if [[ -z "${TRITON_CACHE_DIR:-}" ]]; then
  export TRITON_CACHE_DIR="${TMPDIR:-/tmp}/tps_triton_${SLURM_JOB_ID:-$$}"
  mkdir -p "${TRITON_CACHE_DIR}"
  trap 'rm -rf "${TRITON_CACHE_DIR}"' EXIT
else
  mkdir -p "${TRITON_CACHE_DIR}"
fi
if [[ -n "${TORCHINDUCTOR_CACHE_DIR:-}" ]]; then
  mkdir -p "${TORCHINDUCTOR_CACHE_DIR}"
fi
mkdir -p "${CELL[OUTPUT]}"

"${PYTHON}" -m tps_cofolding.cli.main "${ARGS[@]}" &
run_pid=$!
got_wall_signal=0
trap 'got_wall_signal=1; kill -TERM "${run_pid}" 2>/dev/null || true' USR1
trap 'kill -TERM "${run_pid}" 2>/dev/null || true' TERM INT
rc=""
while [[ -z "${rc}" ]]; do
  code=0
  wait "${run_pid}" || code=$?   # a trapped USR1 interrupts wait; keep waiting while the run lives
  if kill -0 "${run_pid}" 2>/dev/null; then continue; fi
  rc="${code}"
done
if [[ "${got_wall_signal}" == "1" && "${rc}" == "130" && -n "${SLURM_JOB_ID:-}" ]]; then
  echo "walltime signal USR1 handled cleanly (checkpoint saved); requeuing Slurm job ${SLURM_JOB_ID}"
  scontrol requeue "${SLURM_JOB_ID}" && exit 0
fi
exit "${rc}"

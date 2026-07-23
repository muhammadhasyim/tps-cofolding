#!/usr/bin/env bash
# Trypsin score-tempering OneOPES (reverse-SDE, cross-gamma RE) on GPU 0.
#
# Requires: python scripts/prep_trypsin_benzamidine.py
#
# Usage:
#   bash scripts/run_trypsin_score_tempering_cuda0.sh
#   N_ROUNDS=200 bash scripts/run_trypsin_score_tempering_cuda0.sh   # smoke
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-500000}"
SEED="${SEED:-20260718}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-50}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-10000}"
RESUME="${RESUME:-never}"
N_WALKERS="${N_WALKERS:-1}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.35}"
GPU="${GPU:-0}"
# Default: aggressive γ ladder (1.0→0.6) that can drive unbinding; override YAML=
# for the timid 0.98 smoke ladder (oneopes_trypsin_score_tempering.yaml).
YAML="${YAML:-data/campaigns/studies/oneopes_trypsin_score_tempering_aggressive.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/trypsin_score_tempering_cuda${GPU}}"
LOG_DIR="${LOG_DIR:-logs/oneopes/trypsin_score_tempering_cuda${GPU}}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

for cache_dir in cache/boltz_prep/trypsin cache/bm_targets/trypsin; do
  if [[ ! -d "${cache_dir}" ]]; then
    echo "ERROR: missing ${cache_dir}; run scripts/prep_trypsin_benzamidine.py first" >&2
    exit 1
  fi
done

mkdir -p "${LOG_DIR}" "${OUTPUT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ROOT}/.cache/torch_extensions_${RUN_TAG}}"

NPROC="$(nproc 2>/dev/null || echo 1)"
echo "Trypsin score-tempering OneOPES on cuda:${GPU}"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_ROUNDS=${N_ROUNDS}  SEED=${SEED}  N_WALKERS=${N_WALKERS}"
echo "  RESHUFFLE_PROB=${RESHUFFLE_PROB}"
echo "  COLLECT_INTERVAL=${COLLECT_INTERVAL}  CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL}"
echo "  RESUME=${RESUME}"
echo "  LOG=${LOG_FILE}"
if [[ "${NPROC}" -lt 8 ]]; then
  echo "WARNING: nproc=${NPROC} < 8 replicas; request more CPUs for throughput" >&2
fi

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing study PID ${OLD_PID} still running (see ${PID_FILE})" >&2
    exit 1
  fi
fi

nohup pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --integrator euler \
  --seed "${SEED}" \
  --n-walkers "${N_WALKERS}" \
  --collect-replica0-interval "${COLLECT_INTERVAL}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --checkpoint-keep-last 3 \
  --resume "${RESUME}" \
  --reshuffle-prob "${RESHUFFLE_PROB}" \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: bash scripts/monitor_oneopes_study.sh ${LOG_DIR}"

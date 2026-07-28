#!/usr/bin/env bash
# MEK1/FZC score-tempering OneOPES (reverse-SDE, cross-gamma RE) on GPU 0.
#
# Requires:
#   pixi run python scripts/prep_hero_mek1_fzc_7xlp.py
#   pixi run python scripts/prep_mek1_heavy_native.py
#
# Usage:
#   bash scripts/run_mek1_score_tempering_cuda0.sh
#   N_ROUNDS=200 bash scripts/run_mek1_score_tempering_cuda0.sh   # smoke
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-500000}"
SEED="${SEED:-20260724}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-50}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-5000}"
RESUME="${RESUME:-auto}"
N_WALKERS="${N_WALKERS:-1}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.35}"
GPU="${GPU:-0}"
YAML="${YAML:-data/campaigns/studies/oneopes_mek1_fzc_score_tempering_aggressive.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/mek1_fzc_score_tempering_cuda${GPU}}"
LOG_DIR="${LOG_DIR:-logs/oneopes/mek1_fzc_score_tempering_cuda${GPU}}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi
if [[ ! -d cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp ]]; then
  echo "ERROR: missing Boltz prep; run scripts/prep_hero_mek1_fzc_7xlp.py" >&2
  exit 1
fi
for native in cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz \
              cache/bm_targets/hero/mek1_fzc_7xlp_bound_heavy_native_x1.npz; do
  if [[ ! -f "${native}" ]]; then
    echo "ERROR: missing ${native}; run scripts/prep_mek1_heavy_native.py" >&2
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

echo "MEK1/FZC score-tempering OneOPES on cuda:${GPU}"
echo "  YAML=${YAML}  OUTPUT=${OUTPUT}  N_ROUNDS=${N_ROUNDS}"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing study PID ${OLD_PID} still running" >&2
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
  --checkpoint-keep-last 4 \
  --resume "${RESUME}" \
  --reshuffle-prob "${RESHUFFLE_PROB}" \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: bash scripts/monitor_oneopes_study.sh ${LOG_DIR}"

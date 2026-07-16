#!/usr/bin/env bash
# Aggressive OPES-dump alanine OneOPES on physical GPU 0 (alongside other jobs).
#
# Differs from run_alanine_1m_cuda1.sh:
#   - YAML: higher biasfactor/barrier + reshuffle_prob=0.01
#   - CUDA_VISIBLE_DEVICES=0 (does not stop the cuda:1 baseline run)
#   - Separate OUTPUT / LOG / PID paths
#
# Usage:
#   bash scripts/run_alanine_aggressive_cuda0.sh
#   GPU=1 bash scripts/run_alanine_aggressive_cuda0.sh   # pin to physical GPU 1 instead
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-500000}"
SEED="${SEED:-20260715}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-50}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-10000}"
RESUME="${RESUME:-never}"
N_WALKERS="${N_WALKERS:-1}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.2}"
GPU="${GPU:-0}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_cv_tempering_aggressive.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/alanine_aggressive_cuda${GPU}}"
LOG_DIR="${LOG_DIR:-logs/oneopes/alanine_aggressive_cuda${GPU}}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

if [[ ! -d "cache/boltz_prep/alanine_capped" ]]; then
  echo "ERROR: missing cache/boltz_prep/alanine_capped; run scripts/prep_alanine_oneopes.py first" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ROOT}/.cache/torch_extensions_agg_${RUN_TAG}}"

NPROC="$(nproc 2>/dev/null || echo 1)"
CPU_AFFINITY="$(awk -F': ' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null || true)"
echo "Alanine OneOPES AGGRESSIVE on physical GPU ${GPU}"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_ROUNDS=${N_ROUNDS}  SEED=${SEED}  N_WALKERS=${N_WALKERS}"
echo "  RESHUFFLE_PROB=${RESHUFFLE_PROB}"
echo "  COLLECT_INTERVAL=${COLLECT_INTERVAL}  CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL}"
echo "  RESUME=${RESUME}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (job uses --device cuda:0)"
echo "  nproc=${NPROC}  Cpus_allowed_list=${CPU_AFFINITY:-unknown}"
echo "  LOG=${LOG_FILE}"
if [[ "${NPROC}" -lt 8 ]]; then
  echo "WARNING: nproc=${NPROC} < 8 replicas; host-side stalls more likely with multiple jobs." >&2
fi

if command -v nvidia-smi >/dev/null 2>&1; then
  OTHER="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader -i "${GPU}" 2>/dev/null || true)"
  if [[ -n "${OTHER}" ]]; then
    echo "WARNING: GPU ${GPU} already has compute processes (launching alongside, not cancelling):" >&2
    echo "${OTHER}" >&2
  fi
fi

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: this aggressive study PID ${OLD_PID} still running (see ${PID_FILE})" >&2
    exit 1
  fi
fi

nohup pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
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
echo "Monitor: tail -f ${LOG_FILE}"
echo "         nvidia-smi -i ${GPU}"

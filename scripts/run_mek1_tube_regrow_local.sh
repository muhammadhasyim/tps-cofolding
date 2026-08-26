#!/usr/bin/env bash
# MEK1 Brownian-tube + guided-regrow local test on one GPU.
#
# Move set: tube local proposals only (no reshuffle/shoot) + guided regrow
# on (0,-1) + neighbour PT. Kills gpu-burn on the chosen device first.
#
# Usage:
#   bash scripts/run_mek1_tube_regrow_local.sh
#   GPU=0 N_ROUNDS=500 SHOOT_BATCH=64 bash scripts/run_mek1_tube_regrow_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

GPU="${GPU:-0}"
N_ROUNDS="${N_ROUNDS:-500}"
SEED="${SEED:-20260825}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-100}"
RESUME="${RESUME:-never}"
SHOOT_BATCH="${SHOOT_BATCH:-64}"
YAML="${YAML:-data/campaigns/studies/oneopes_mek1_fzc_tube_regrow_test.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/mek1_tube_regrow_test}"
LOG_DIR="${LOG_DIR:-logs/oneopes/mek1_tube_regrow_test}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"
KILL_BURN="${KILL_BURN:-1}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing ${YAML}" >&2
  exit 1
fi
for native in cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz \
              cache/bm_targets/hero/mek1_fzc_7xlp_bound_heavy_native_x1.npz; do
  if [[ ! -f "${native}" ]]; then
    echo "ERROR: missing ${native}" >&2
    exit 1
  fi
done

mkdir -p "${LOG_DIR}" "${OUTPUT}"

_stop_gpu_burn_on_device() {
  local gpu="$1"
  local uuid line pid args
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -z "${uuid}" ]] && return 0
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${args}" == *gpu_burn.py* ]]; then
      echo "Stopping gpu_burn pid=${pid} on GPU ${gpu}"
      kill "${pid}" 2>/dev/null || true
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
}

if [[ "${KILL_BURN}" == "1" ]]; then
  echo "Stopping gpu-burn on GPU ${GPU} (and monitor if sole child)..."
  _stop_gpu_burn_on_device "${GPU}"
  sleep 2
  if pgrep -af '[g]pu_burn.py' | grep -q -- "--device ${GPU}"; then
    echo "WARN: gpu_burn still present on GPU ${GPU}; sending SIGKILL"
    pkill -f "gpu_burn.py --device ${GPU}" || true
    sleep 1
  fi
fi

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing study PID ${OLD_PID} still running" >&2
    exit 1
  fi
fi

echo "MEK1 tube+regrow test on cuda:${GPU} ($(hostname -s))"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}  N_ROUNDS=${N_ROUNDS}  SHOOT_BATCH=${SHOOT_BATCH}"
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ROOT}/.cache/torch_extensions_${RUN_TAG}}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
export PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

: > "${LOG_FILE}"
nohup pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --integrator stochastic_heun \
  --seed "${SEED}" \
  --n-walkers 1 \
  --collect-replica0-interval "${COLLECT_INTERVAL}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --checkpoint-keep-last 8 \
  --resume "${RESUME}" \
  --reshuffle-prob 0.0 \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: bash scripts/monitor_oneopes_study.sh ${LOG_DIR}"
echo "Tail: tail -f ${LOG_FILE}"

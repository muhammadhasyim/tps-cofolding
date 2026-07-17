#!/usr/bin/env bash
# Brute-force AMARO Langevin MD for alanine dipeptide Ramachandran FES.
#
# Default: 200,000 frames at 50 fs spacing (10 ns) on GPU 0.
# Uses torchmd-net + ASE (pixi feature amaro).
#
# Usage:
#   bash scripts/run_alanine_amaro_md_cuda0.sh
#   SMOKE=1 bash scripts/run_alanine_amaro_md_cuda0.sh
#   GPU=1 N_FRAMES=50000 bash scripts/run_alanine_amaro_md_cuda0.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

GPU="${GPU:-0}"
N_FRAMES="${N_FRAMES:-200000}"
FRAME_STRIDE_FS="${FRAME_STRIDE_FS:-50}"
DT_FS="${DT_FS:-1.0}"
TEMPERATURE_K="${TEMPERATURE_K:-300}"
SEED="${SEED:-20260716}"
CHECKPOINT_EVERY_FRAMES="${CHECKPOINT_EVERY_FRAMES:-500}"
OUTPUT="${OUTPUT:-outputs/amaro_md/alanine_${N_FRAMES}_stride${FRAME_STRIDE_FS}fs_cuda${GPU}}"
LOG_DIR="${LOG_DIR:-logs/amaro_md/alanine_cuda${GPU}}"
LOG_FILE="${LOG_DIR}/md.log"
PID_FILE="${LOG_DIR}/md.pid"

mkdir -p "${LOG_DIR}" "$(dirname "${OUTPUT}")"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"

CMD=(
  pixi run python scripts/run_alanine_amaro_md.py
  --device "cuda:0"
  --output "${OUTPUT}"
  --n-frames "${N_FRAMES}"
  --frame-stride-fs "${FRAME_STRIDE_FS}"
  --dt-fs "${DT_FS}"
  --temperature-k "${TEMPERATURE_K}"
  --seed "${SEED}"
  --checkpoint-every-frames "${CHECKPOINT_EVERY_FRAMES}"
  -v
)

if [[ "${SMOKE:-0}" == "1" ]]; then
  CMD+=(--smoke)
fi

echo "Launching AMARO MD: ${CMD[*]}"
nohup "${CMD[@]}" > "${LOG_FILE}" 2>&1 &
echo $! > "${PID_FILE}"
echo "PID $(cat "${PID_FILE}")"
echo "Log: ${LOG_FILE}"
echo "Output: ${OUTPUT}"

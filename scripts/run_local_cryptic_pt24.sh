#!/usr/bin/env bash
# Launch cryptic apo/holo PT24 OneOPES locally: Boltz-2 on GPU0, ConforNet on GPU1.
#
# Uses the 24-rung score-tempering ladder with full cross-replica shoot batching.
# Checkpoints every 100 rounds so the MBAR monitor can refresh r0–r2 FES on the
# same cadence.
#
# Usage:
#   bash scripts/run_local_cryptic_pt24.sh
#   MODEL=boltz2 GPU=0 bash scripts/run_local_cryptic_pt24.sh   # one cell only
#   N_ROUNDS=500 bash scripts/run_local_cryptic_pt24.sh         # smoke
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

YAML="${YAML:-${ROOT}/data/campaigns/studies/oneopes_cryptic_score_tempering_pt24.yaml}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/cryptic_pt24_local}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/cryptic_pt24_local}"
N_ROUNDS="${N_ROUNDS:-50000}"
SEED="${SEED:-20260724}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-100}"
RESUME="${RESUME:-never}"
INTEGRATOR="${INTEGRATOR:-heun}"
SHOOT_BATCH="${SHOOT_BATCH:-24}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi
if [[ ! -d cache/boltz_prep/pilot/boltz_prep_eftu_cryptic ]]; then
  echo "ERROR: missing boltz prep; run scripts/prep_pilot_cryptic_apo_holo.py" >&2
  exit 1
fi
for native in cache/bm_targets/pilot/cryptic_apo_native_x1.npz \
              cache/bm_targets/pilot/cryptic_holo_native_x1.npz; do
  if [[ ! -f "${native}" ]]; then
    echo "ERROR: missing ${native}; run scripts/prep_pilot_cryptic_apo_holo.py" >&2
    exit 1
  fi
done

_launch() {
  local model="$1"
  local gpu="$2"
  local output="${OUT_ROOT}/${model}/cryptic/opes_pt"
  local log_dir="${LOG_ROOT}/${model}_cryptic"
  local log_file="${log_dir}/study.log"
  local pid_file="${log_dir}/study.pid"

  mkdir -p "${log_dir}" "${output}"

  if [[ -f "${pid_file}" ]]; then
    local old_pid
    old_pid="$(cat "${pid_file}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
      echo "SKIP ${model}: PID ${old_pid} still running" >&2
      return 0
    fi
  fi

  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
  export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
  export PYTHONUNBUFFERED=1
  export CUDA_VISIBLE_DEVICES="${gpu}"
  export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
  export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"

  echo "START ${model}/cryptic gpu=${gpu} $(date -Is)"
  echo "  YAML=${YAML}"
  echo "  OUTPUT=${output}"
  echo "  LOG=${log_file}"

  nohup pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${YAML}" \
    --output "${output}" \
    --n-rounds "${N_ROUNDS}" \
    --device cuda:0 \
    --integrator "${INTEGRATOR}" \
    --seed "${SEED}" \
    --n-walkers 1 \
    --collect-replica0-interval "${COLLECT_INTERVAL}" \
    --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
    --checkpoint-keep-last 12 \
    --resume "${RESUME}" \
    --reshuffle-prob 0.35 \
    --model-id "${model}" \
    >> "${log_file}" 2>&1 &

  echo $! > "${pid_file}"
  echo "Launched ${model} PID=$(cat "${pid_file}")"
}

if [[ -n "${MODEL:-}" ]]; then
  _launch "${MODEL}" "${GPU:-0}"
else
  _launch boltz2 0
  _launch confornet_phi 1
fi

echo "Monitor MBAR: bash scripts/monitor_cryptic_pt24_mbar_fes.sh"

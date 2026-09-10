#!/usr/bin/env bash
# Launch MW r0×10 tube-only + replica exchange on one local GPU.
#
# Same recipe as MEK1 tube_mw_exchange_test: tube_prob=1, exchange_interval=1,
# bias_sharing=per_group, no shoot/regrow. Batch pad saturates the L40S.
#
# Usage:
#   SYSTEM=1a9u GPU=0 FRESH=1 N_ROUNDS=10000 bash scripts/run_tube_mw_local.sh
#   SYSTEM=mek1 GPU=1 FRESH=1 N_ROUNDS=10000 bash scripts/run_tube_mw_local.sh
#   HOST=$(hostname -s) VARIANT=pocket_plddt SYSTEM=mek1 GPU=0 FRESH=1 \
#     bash scripts/run_tube_mw_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

HOST="${HOST:-gl005}"
SYSTEM="${SYSTEM:?set SYSTEM=mek1|1a9u|cryptic|chignolin|kinase}"
VARIANT="${VARIANT:-exchange_test}"
GPU="${GPU:-0}"
N_ROUNDS="${N_ROUNDS:-10000}"
SEED="${SEED:-20260724}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-1}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-50}"
RESUME="${RESUME:-never}"
FRESH="${FRESH:-1}"
if [[ "${VARIANT}" == "pocket_plddt" ]]; then
  OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/tube_mw_pocket_plddt}"
  LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/tube_mw_pocket_plddt}"
else
  OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/tube_mw_local}"
  LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/tube_mw_local}"
fi
BURN_PAUSE_FILE="${BURN_PAUSE_FILE:-/scratch/mh7373/cofolding-boltzmann/logs/gpu_burn/PAUSE}"

if [[ "${VARIANT}" == "pocket_plddt" ]]; then
  declare -A YAML_FOR=(
    [mek1]="data/campaigns/studies/oneopes_mek1_fzc_tube_mw_pocket_plddt.yaml"
    [1a9u]="data/campaigns/studies/oneopes_mdd_1a9u_tube_mw_pocket_plddt.yaml"
  )
else
  declare -A YAML_FOR=(
    [mek1]="data/campaigns/studies/oneopes_mek1_fzc_tube_mw_exchange_test.yaml"
    [1a9u]="data/campaigns/studies/oneopes_mdd_1a9u_tube_mw_exchange_test.yaml"
    [cryptic]="data/campaigns/studies/oneopes_cryptic_tube_mw_exchange_test.yaml"
    [chignolin]="data/campaigns/studies/oneopes_chignolin_tube_mw_exchange_test.yaml"
    [kinase]="data/campaigns/studies/oneopes_kinase_dfg_tube_mw_exchange_test.yaml"
  )
fi
# Walker slot count (r0×10 + ladder) — pad compile/batch to keep GPU busy.
declare -A BATCH_FOR=(
  [mek1]=148
  [1a9u]=148
  [cryptic]=67
  [chignolin]=20
  [kinase]=67
)

YAML="${YAML:-${YAML_FOR[${SYSTEM}]:-}}"
SHOOT_BATCH="${SHOOT_BATCH:-${BATCH_FOR[${SYSTEM}]:-}}"
OUTPUT="${OUTPUT:-${OUT_ROOT}/${SYSTEM}_tube_mw_r0x10}"
LOG_DIR="${LOG_DIR:-${LOG_ROOT}/${SYSTEM}_tube_mw_r0x10}"

if [[ -z "${YAML}" ]]; then
  echo "ERROR: unknown SYSTEM=${SYSTEM}" >&2
  exit 1
fi
if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing ${YAML}" >&2
  if [[ "${VARIANT}" == "pocket_plddt" ]]; then
    echo "  generate: pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system ${SYSTEM} --tube-mw-pocket-plddt" >&2
  else
    echo "  generate: pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system ${SYSTEM} --tube-mw-exchange-test" >&2
  fi
  exit 1
fi

_on_host() { [[ "$(hostname -s)" == "${HOST}" ]]; }
if ! _on_host; then
  exec ssh -o BatchMode=yes -o ConnectTimeout=15 "${HOST}" \
    "cd '${ROOT}' && SYSTEM='${SYSTEM}' VARIANT='${VARIANT}' GPU='${GPU}' N_ROUNDS='${N_ROUNDS}' SEED='${SEED}' \
     COLLECT_INTERVAL='${COLLECT_INTERVAL}' CHECKPOINT_INTERVAL='${CHECKPOINT_INTERVAL}' \
     RESUME='${RESUME}' FRESH='${FRESH}' OUT_ROOT='${OUT_ROOT}' LOG_ROOT='${LOG_ROOT}' \
     YAML='${YAML}' OUTPUT='${OUTPUT}' LOG_DIR='${LOG_DIR}' SHOOT_BATCH='${SHOOT_BATCH}' \
     bash scripts/run_tube_mw_local.sh"
fi

mkdir -p "$(dirname "${BURN_PAUSE_FILE}")"
touch "${BURN_PAUSE_FILE}"

uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${GPU}" 2>/dev/null | head -1 | tr -d ' ')"
if [[ -n "${uuid}" ]]; then
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ -n "${args}" && "${args}" != *gpu_burn.py* ]]; then
      echo "ERROR: GPU ${GPU} already in use by pid=${pid}: ${args}" >&2
      exit 1
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
fi

mkdir -p "${LOG_DIR}" "${OUTPUT}"
pid_file="${LOG_DIR}/study.pid"
log_file="${LOG_DIR}/study.log"
if [[ -f "${pid_file}" ]]; then
  old_pid="$(cat "${pid_file}")"
  if kill -0 "${old_pid}" 2>/dev/null; then
    echo "ERROR: ${SYSTEM} tube_mw already running pid=${old_pid}" >&2
    exit 1
  fi
fi
if [[ "${FRESH}" == "1" && -d "${OUTPUT}/checkpoints" ]]; then
  echo "FRESH=1: removing ${OUTPUT}/checkpoints"
  rm -rf "${OUTPUT}/checkpoints"
fi

if [[ "${RESUME}" == "auto" || "${RESUME}" == "required" ]]; then
  echo "" >> "${log_file}"
  echo "=== resume launch $(date -Is) N_ROUNDS=${N_ROUNDS} RESUME=${RESUME} ===" >> "${log_file}"
else
  : > "${log_file}"
fi

echo "Launching tube_mw ${SYSTEM} on cuda:${GPU} ($(hostname -s))"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}  N_ROUNDS=${N_ROUNDS}  BATCH_PAD=${SHOOT_BATCH}"

env CUDA_VISIBLE_DEVICES="${GPU}" \
  PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
  OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
  MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" \
  OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" \
  NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}" \
  PYTHONUNBUFFERED=1 \
  TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}" \
  TPS_COMPILE_BATCH_PAD="${SHOOT_BATCH}" \
  TPS_PHASE_TIMING=1 \
  TPS_PHASE_TIMING_PATH="${OUTPUT}/phase_timing.jsonl" \
  PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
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
    >> "${log_file}" 2>&1 &

echo $! > "${pid_file}"
echo "  PID=$(cat "${pid_file}")  log=${log_file}"

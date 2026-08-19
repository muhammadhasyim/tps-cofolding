#!/usr/bin/env bash
# Hot-end KL-window swap check on one local GPU (default: gl056 wrap).
#
# Shares the wrap L40S with gpu-burn. Do not kill gpu_burn.py or
# monitor_gpu_burn.sh. Never uses gl031.
#
# Usage:
#   SYSTEM=chignolin N_ROUNDS=200 bash scripts/run_class_ladder_window.sh
#   SYSTEM=chignolin GPU=1 N_ROUNDS=200 bash scripts/run_class_ladder_window.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

HOST="${HOST:-gl056}"
SYSTEM="${SYSTEM:?set SYSTEM=chignolin|mek1|cryptic|1a9u|kinase}"
GPU="${GPU:-}"
N_ROUNDS="${N_ROUNDS:-200}"
RESUME="${RESUME:-never}"
SEED="${SEED:-20260724}"
QUADRATIC="${QUADRATIC:?set QUADRATIC from probe Q_p90}"
GAMMA_HOT="${GAMMA_HOT:?set GAMMA_HOT from probe}"
TARGET_KL="${TARGET_KL:-1.0}"
N_WINDOW="${N_WINDOW:-12}"
COEXIST_WITH_BURN="${COEXIST_WITH_BURN:-1}"
MEM_LIMIT_MIB="${MEM_LIMIT_MIB:-40000}"
PIXI="${PIXI:-/scratch/mh7373/.pixi/bin/pixi}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/class_ladder_windows}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/class_ladder_windows}"

if [[ "${HOST}" == "gl031" ]]; then
  echo "ERROR: never use gl031 (pg_boltz2_mek1)" >&2
  exit 1
fi

if [[ "$(hostname -s)" != "${HOST}" ]]; then
  exec ssh -o BatchMode=yes -o ConnectTimeout=10 "${HOST}" \
    "cd '${ROOT}' && HOST='${HOST}' SYSTEM='${SYSTEM}' GPU='${GPU}' \
     N_ROUNDS='${N_ROUNDS}' RESUME='${RESUME}' SEED='${SEED}' QUADRATIC='${QUADRATIC}' \
     GAMMA_HOT='${GAMMA_HOT}' TARGET_KL='${TARGET_KL}' N_WINDOW='${N_WINDOW}' \
     COEXIST_WITH_BURN='${COEXIST_WITH_BURN}' MEM_LIMIT_MIB='${MEM_LIMIT_MIB}' \
     PIXI='${PIXI}' OUT_ROOT='${OUT_ROOT}' LOG_ROOT='${LOG_ROOT}' \
     bash scripts/run_class_ladder_window.sh"
fi

_gpu_burn_on_index() {
  local gpu="$1"
  local uuid
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -z "${uuid}" ]] && return 1
  local line pid args
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${args}" == *gpu_burn.py* ]]; then
      return 0
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
  return 1
}

_gpu_mem_used_mib() {
  local gpu="$1"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" 2>/dev/null | tr -d ' '
}

_gpu_usable() {
  local gpu="$1"
  local mem
  mem="$(_gpu_mem_used_mib "${gpu}")"
  if [[ ! "${mem}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  if [[ "${COEXIST_WITH_BURN}" != "1" ]] && _gpu_burn_on_index "${gpu}"; then
    return 1
  fi
  if (( mem > MEM_LIMIT_MIB )); then
    return 1
  fi
  return 0
}

_pick_gpu() {
  local n g mem best_gpu="" best_mem=999999
  n="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  [[ "${n}" =~ ^[0-9]+$ ]] || n=1
  for g in $(seq 0 $((n - 1))); do
    if ! _gpu_usable "${g}"; then
      continue
    fi
    mem="$(_gpu_mem_used_mib "${g}")"
    if [[ "${mem}" =~ ^[0-9]+$ ]] && (( mem < best_mem )); then
      best_mem="${mem}"
      best_gpu="${g}"
    fi
  done
  if [[ -n "${best_gpu}" ]]; then
    echo "${best_gpu}"
    return 0
  fi
  return 1
}

if [[ -z "${GPU}" ]]; then
  while true; do
    if GPU="$(_pick_gpu)"; then
      break
    fi
    echo "waiting for a usable GPU (burn coexist=${COEXIST_WITH_BURN}) ..."
    sleep 15
  done
elif ! _gpu_usable "${GPU}"; then
  echo "ERROR: GPU ${GPU} is not usable (mem>$MEM_LIMIT_MIB or burn excluded)" >&2
  nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
  exit 1
fi

"${PIXI}" run --frozen -e default python scripts/generate_stochastic_heun_dense_yamls.py \
  --system "${SYSTEM}" --window --n-window "${N_WINDOW}" \
  --quadratic "${QUADRATIC}" --gamma-hot "${GAMMA_HOT}" --target-kl "${TARGET_KL}"

yaml="$(ls -1 data/campaigns/studies/*"${SYSTEM}"*window.yaml 2>/dev/null | head -1 || true)"
# Name mapping: mek1 -> mek1_fzc, 1a9u -> mdd_1a9u, kinase -> kinase_dfg
if [[ ! -f "${yaml:-}" ]]; then
  case "${SYSTEM}" in
    mek1) yaml="data/campaigns/studies/oneopes_mek1_fzc_stochastic_heun_dense_window.yaml" ;;
    1a9u) yaml="data/campaigns/studies/oneopes_mdd_1a9u_stochastic_heun_dense_window.yaml" ;;
    kinase) yaml="data/campaigns/studies/oneopes_kinase_dfg_stochastic_heun_dense_window.yaml" ;;
    *) yaml="data/campaigns/studies/oneopes_${SYSTEM}_stochastic_heun_dense_window.yaml" ;;
  esac
fi
if [[ ! -f "${yaml}" ]]; then
  echo "ERROR: missing window YAML ${yaml}" >&2
  exit 1
fi

output="${OUT_ROOT}/${SYSTEM}/opes_pt"
log_dir="${LOG_ROOT}/${SYSTEM}"
log_file="${log_dir}/study.log"
mkdir -p "${log_dir}" "${output}"
n_rungs="$("${PIXI}" run --frozen -e default python -c "import yaml; print(len(yaml.safe_load(open('${yaml}'))['replicas']['configs']))")"

echo "WINDOW ${SYSTEM} gpu=${GPU} n_rungs=${n_rungs} Q=${QUADRATIC} gamma_hot=${GAMMA_HOT} coexist_burn=${COEXIST_WITH_BURN} $(date -Is)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TPS_CROSS_REPLICA_SHOOT_BATCH="${n_rungs}"
"${PIXI}" run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${ROOT}/${yaml}" \
  --output "${output}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --integrator stochastic_heun \
  --seed "${SEED}" \
  --n-walkers 1 \
  --collect-replica0-interval "${COLLECT_INTERVAL:-1}" \
  --checkpoint-interval 50 \
  --checkpoint-keep-last 4 \
  --resume "${RESUME}" \
  --reshuffle-prob 0.35 \
  >> "${log_file}" 2>&1
echo "DONE ${SYSTEM} $(date -Is)"
grep 'MC round' "${log_file}" | tail -3
echo "gpu-burn still alive (must remain):"
pgrep -af 'gpu_burn.py' || echo "WARN: gpu_burn.py not found"

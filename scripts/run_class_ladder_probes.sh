#!/usr/bin/env bash
# Launch 5-rung stochastic-Heun Q/hotness probes on local GPUs.
#
# Default host is the wrap allocation on gl056 (2x L40S). Never uses gl031
# (pg_boltz2_mek1). Shares GPUs with the gpu-burn keep-alive: do not kill
# gpu_burn.py or monitor_gpu_burn.sh, and do not write logs/gpu_burn/PAUSE.
#
# Usage:
#   bash scripts/run_class_ladder_probes.sh
#   HOST=gl056 SYSTEMS="chignolin mek1 cryptic" N_ROUNDS=80 bash scripts/run_class_ladder_probes.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

HOST="${HOST:-gl056}"
N_ROUNDS="${N_ROUNDS:-80}"
SEED="${SEED:-20260724}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-20}"
RESUME="${RESUME:-never}"
SHOOT_BATCH="${SHOOT_BATCH:-5}"
COEXIST_WITH_BURN="${COEXIST_WITH_BURN:-1}"
MEM_LIMIT_MIB="${MEM_LIMIT_MIB:-40000}"
PIXI="${PIXI:-/scratch/mh7373/.pixi/bin/pixi}"
# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-chignolin mek1 cryptic})
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/class_ladder_probes}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/class_ladder_probes}"

declare -A YAML=(
  [chignolin]="data/campaigns/studies/oneopes_chignolin_stochastic_heun_probe.yaml"
  [mek1]="data/campaigns/studies/oneopes_mek1_fzc_stochastic_heun_probe.yaml"
  [cryptic]="data/campaigns/studies/oneopes_cryptic_stochastic_heun_probe.yaml"
  [1a9u]="data/campaigns/studies/oneopes_mdd_1a9u_stochastic_heun_probe.yaml"
  [kinase]="data/campaigns/studies/oneopes_kinase_dfg_stochastic_heun_probe.yaml"
)

if [[ "${HOST}" == "gl031" ]]; then
  echo "ERROR: never use gl031 (pg_boltz2_mek1)" >&2
  exit 1
fi

_on_host() {
  [[ "$(hostname -s)" == "${HOST}" ]]
}

if ! _on_host; then
  echo "Re-executing on ${HOST}"
  exec ssh -o BatchMode=yes -o ConnectTimeout=10 "${HOST}" \
    "cd '${ROOT}' && HOST='${HOST}' N_ROUNDS='${N_ROUNDS}' SEED='${SEED}' \
     COLLECT_INTERVAL='${COLLECT_INTERVAL}' CHECKPOINT_INTERVAL='${CHECKPOINT_INTERVAL}' \
     RESUME='${RESUME}' SHOOT_BATCH='${SHOOT_BATCH}' COEXIST_WITH_BURN='${COEXIST_WITH_BURN}' \
     MEM_LIMIT_MIB='${MEM_LIMIT_MIB}' PIXI='${PIXI}' \
     SYSTEMS='${SYSTEMS[*]}' OUT_ROOT='${OUT_ROOT}' LOG_ROOT='${LOG_ROOT}' \
     bash scripts/run_class_ladder_probes.sh"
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
  # L40S: burn holds ~1.2 GiB; Boltz needs headroom.
  if (( mem > MEM_LIMIT_MIB )); then
    return 1
  fi
  return 0
}

_assert_burn_alive() {
  local n
  n="$(pgrep -af '[g]pu_burn.py' | grep -c -- '--device' || true)"
  if (( n < 2 )); then
    echo "ERROR: expected gpu_burn.py on both devices; found ${n}" >&2
    pgrep -af 'gpu_burn.py|monitor_gpu_burn' || true
    exit 1
  fi
}

_pick_gpu() {
  local used="$1"
  local n g mem best_gpu="" best_mem=999999
  n="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  [[ "${n}" =~ ^[0-9]+$ ]] || n=1
  for g in $(seq 0 $((n - 1))); do
    if [[ " ${used} " == *" ${g} "* ]]; then
      continue
    fi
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

echo "Class-ladder probes on ${HOST}: systems=${SYSTEMS[*]} n_rounds=${N_ROUNDS} coexist_burn=${COEXIST_WITH_BURN}"
echo "Inventory (do not scancel / do not kill gpu-burn):"
squeue -u "${USER}" -o '%.18i %.32j %.2t %.10M %R' || true
pgrep -af 'gpu_burn.py|monitor_gpu_burn' || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
_assert_burn_alive

mkdir -p "${LOG_ROOT}" "${OUT_ROOT}"
n_gpu="$(nvidia-smi -L | wc -l | tr -d ' ')"
echo "GPUs on ${HOST}: ${n_gpu}  pixi=${PIXI}"

declare -A GPU_OF=()

_reap() {
  local pid
  for pid in "${!GPU_OF[@]}"; do
    if ! kill -0 "${pid}" 2>/dev/null; then
      wait "${pid}" || true
      unset "GPU_OF[${pid}]"
    fi
  done
}

_used_gpus() {
  local pid used=""
  for pid in "${!GPU_OF[@]}"; do
    used+=" ${GPU_OF[${pid}]}"
  done
  echo "${used}"
}

for system in "${SYSTEMS[@]}"; do
  yaml="${YAML[${system}]:-}"
  if [[ -z "${yaml}" || ! -f "${ROOT}/${yaml}" ]]; then
    echo "ERROR: missing probe YAML for ${system}" >&2
    exit 1
  fi

  gpu=""
  while true; do
    _reap
    if gpu="$(_pick_gpu "$(_used_gpus)")"; then
      break
    fi
    echo "waiting for a usable GPU (burn coexist=${COEXIST_WITH_BURN}) ..."
    sleep 15
  done

  output="${OUT_ROOT}/${system}/opes_pt"
  log_dir="${LOG_ROOT}/${system}"
  log_file="${log_dir}/study.log"
  pid_file="${log_dir}/study.pid"
  mkdir -p "${log_dir}" "${output}"
  : > "${log_file}"

  echo "START ${system} gpu=${gpu} $(date -Is)"
  (
    export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
    export PYTHONUNBUFFERED=1
    export CUDA_VISIBLE_DEVICES="${gpu}"
    export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
    export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
    export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
    exec "${PIXI}" run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
      --yaml "${ROOT}/${yaml}" \
      --output "${output}" \
      --n-rounds "${N_ROUNDS}" \
      --device cuda:0 \
      --integrator stochastic_heun \
      --seed "${SEED}" \
      --n-walkers 1 \
      --collect-replica0-interval "${COLLECT_INTERVAL}" \
      --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
      --checkpoint-keep-last 4 \
      --resume "${RESUME}" \
      --reshuffle-prob 0.35
  ) >> "${log_file}" 2>&1 &
  pid=$!
  echo "${pid}" > "${pid_file}"
  GPU_OF["${pid}"]="${gpu}"
  echo "LAUNCHED ${system} pid=${pid} gpu=${gpu}"
  _assert_burn_alive
done

echo "Waiting for remaining probes..."
for pid in "${!GPU_OF[@]}"; do
  wait "${pid}" || true
done
_assert_burn_alive
echo "All probes finished. Analyze with scripts/analyze_class_ladder_probe.py"
echo "gpu-burn still alive:"
pgrep -af '[g]pu_burn.py' || true

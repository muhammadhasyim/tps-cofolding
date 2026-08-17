#!/usr/bin/env bash
# Launch 5-rung stochastic-Heun Q/hotness probes on free local GPUs.
#
# Default host is the wrap allocation on gl056 (2x L40S). Never uses gl031
# (pg_boltz2_mek1). Stops the gpu-burn keep-alive first.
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

_on_host() {
  [[ "$(hostname -s)" == "${HOST}" ]]
}

_remote() {
  if _on_host; then
    bash -c "$*"
  else
    ssh -o BatchMode=yes -o ConnectTimeout=10 "${HOST}" "cd '${ROOT}' && $*"
  fi
}

if ! _on_host; then
  echo "Re-executing on ${HOST}"
  exec ssh -o BatchMode=yes -o ConnectTimeout=10 "${HOST}" \
    "cd '${ROOT}' && HOST='${HOST}' N_ROUNDS='${N_ROUNDS}' SEED='${SEED}' \
     COLLECT_INTERVAL='${COLLECT_INTERVAL}' CHECKPOINT_INTERVAL='${CHECKPOINT_INTERVAL}' \
     RESUME='${RESUME}' SHOOT_BATCH='${SHOOT_BATCH}' PIXI='${PIXI}' \
     SYSTEMS='${SYSTEMS[*]}' OUT_ROOT='${OUT_ROOT}' LOG_ROOT='${LOG_ROOT}' \
     bash scripts/run_class_ladder_probes.sh"
fi

echo "Class-ladder probes on ${HOST}: systems=${SYSTEMS[*]} n_rounds=${N_ROUNDS}"

# Free the wrap GPUs from the keep-alive burn (job itself stays up).
pgrep -f "[g]pu_burn.py" | xargs -r kill || true
pgrep -f "[m]onitor_gpu_burn.sh" | xargs -r kill || true
sleep 2
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv

mkdir -p "${LOG_ROOT}" "${OUT_ROOT}"
n_gpu="$(nvidia-smi -L | wc -l | tr -d ' ')"
echo "GPUs on ${HOST}: ${n_gpu}  pixi=${PIXI}"

declare -a SLOT_PID=()
for ((i = 0; i < n_gpu; i++)); do
  SLOT_PID[i]=0
done

_wait_slot() {
  local gpu="$1"
  local pid="${SLOT_PID[gpu]:-0}"
  if [[ "${pid}" -gt 0 ]] && kill -0 "${pid}" 2>/dev/null; then
    echo "GPU ${gpu} busy (pid ${pid}); waiting"
    wait "${pid}" || true
  fi
  SLOT_PID[gpu]=0
}

gpu=0
for system in "${SYSTEMS[@]}"; do
  yaml="${YAML[${system}]:-}"
  if [[ -z "${yaml}" || ! -f "${ROOT}/${yaml}" ]]; then
    echo "ERROR: missing probe YAML for ${system}" >&2
    exit 1
  fi
  _wait_slot "${gpu}"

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
  SLOT_PID[gpu]="${pid}"
  echo "LAUNCHED ${system} pid=${pid} gpu=${gpu}"
  gpu=$(( (gpu + 1) % n_gpu ))
done

echo "Waiting for remaining probes..."
for ((i = 0; i < n_gpu; i++)); do
  _wait_slot "${i}"
done
echo "All probes finished. Analyze with scripts/analyze_class_ladder_probe.py"

#!/usr/bin/env bash
# Launch a short OneOPES-like r0-explore probe on a wrap GPU.
#
# New output dir only. Never uses gl031. Does not scancel SLURM cells or
# kill gpu-burn / local MEK1. Shares the L40S with gpu-burn keep-alive.
#
# Usage:
#   bash scripts/run_oneopes_like_probe.sh
#   SYSTEM=chignolin N_ROUNDS=80 GPU=0 bash scripts/run_oneopes_like_probe.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

HOST="${HOST:-gl056}"
SYSTEM="${SYSTEM:-chignolin}"
N_ROUNDS="${N_ROUNDS:-80}"
SEED="${SEED:-20260817}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-20}"
RESUME="${RESUME:-never}"
SHOOT_BATCH="${SHOOT_BATCH:-5}"
COEXIST_WITH_BURN="${COEXIST_WITH_BURN:-1}"
MEM_LIMIT_MIB="${MEM_LIMIT_MIB:-40000}"
PIXI="${PIXI:-/scratch/mh7373/.pixi/bin/pixi}"
# Worktrees often have a stale pixi lockfile. Prefer an already-built env.
PIXI_PYTHON="${PIXI_PYTHON:-}"
if [[ -z "${PIXI_PYTHON}" ]]; then
  if [[ -x "${ROOT}/.pixi/envs/default/bin/python" ]]; then
    PIXI_PYTHON="${ROOT}/.pixi/envs/default/bin/python"
  elif [[ -x /scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python ]]; then
    PIXI_PYTHON="/scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python"
  fi
fi
if [[ -z "${YAML:-}" ]]; then
  case "${SYSTEM}" in
    mek1) YAML="data/campaigns/studies/oneopes_mek1_fzc_stochastic_heun_oneopes_like.yaml" ;;
    1a9u) YAML="data/campaigns/studies/oneopes_mdd_1a9u_stochastic_heun_oneopes_like.yaml" ;;
    kinase) YAML="data/campaigns/studies/oneopes_kinase_dfg_stochastic_heun_oneopes_like.yaml" ;;
    *) YAML="data/campaigns/studies/oneopes_${SYSTEM}_stochastic_heun_oneopes_like.yaml" ;;
  esac
fi
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/oneopes_like_probes}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/oneopes_like_probes}"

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
    "cd '${ROOT}' && HOST='${HOST}' SYSTEM='${SYSTEM}' N_ROUNDS='${N_ROUNDS}' \
     SEED='${SEED}' COLLECT_INTERVAL='${COLLECT_INTERVAL}' \
     CHECKPOINT_INTERVAL='${CHECKPOINT_INTERVAL}' RESUME='${RESUME}' \
     SHOOT_BATCH='${SHOOT_BATCH}' COEXIST_WITH_BURN='${COEXIST_WITH_BURN}' \
     MEM_LIMIT_MIB='${MEM_LIMIT_MIB}' PIXI='${PIXI}' YAML='${YAML}' \
     GPU='${GPU:-}' OUT_ROOT='${OUT_ROOT}' LOG_ROOT='${LOG_ROOT}' \
     bash scripts/run_oneopes_like_probe.sh"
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
  if [[ -n "${GPU:-}" ]]; then
    if ! _gpu_usable "${GPU}"; then
      echo "ERROR: requested GPU=${GPU} is not usable (mem or burn policy)" >&2
      return 1
    fi
    echo "${GPU}"
    return 0
  fi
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

if [[ ! -f "${ROOT}/${YAML}" && ! -f "${YAML}" ]]; then
  echo "ERROR: missing OneOPES-like YAML: ${YAML}" >&2
  echo "       run: pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system ${SYSTEM} --oneopes-like" >&2
  exit 1
fi
if [[ -f "${YAML}" && "${YAML}" == /* ]]; then
  YAML_PATH="${YAML}"
elif [[ -f "${ROOT}/${YAML}" ]]; then
  YAML_PATH="${ROOT}/${YAML}"
else
  YAML_PATH="${YAML}"
fi

echo "OneOPES-like probe on ${HOST}: system=${SYSTEM} n_rounds=${N_ROUNDS} coexist_burn=${COEXIST_WITH_BURN}"
echo "Inventory (do not scancel / do not kill gpu-burn):"
squeue -u "${USER}" -o '%.18i %.32j %.2t %.10M %R' || true
pgrep -af 'gpu_burn.py|monitor_gpu_burn' || true
nvidia-smi --query-gpu=index,memory.used,utilization.gpu --format=csv
_assert_burn_alive

gpu=""
if ! gpu="$(_pick_gpu)"; then
  echo "ERROR: no usable GPU (leave live MEK1 / cryptic / SLURM / gpu-burn alone)" >&2
  exit 1
fi

output="${OUT_ROOT}/${SYSTEM}/opes_pt"
log_dir="${LOG_ROOT}/${SYSTEM}"
log_file="${log_dir}/study.log"
pid_file="${log_dir}/study.pid"
mkdir -p "${log_dir}" "${output}"
: > "${log_file}"

if [[ -f "${pid_file}" ]]; then
  OLD_PID="$(cat "${pid_file}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing study PID ${OLD_PID} still running" >&2
    exit 1
  fi
fi

echo "START ${SYSTEM} gpu=${gpu} $(date -Is)"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${gpu}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
# Prefer the worktree tree so local Explore / terminal-reshoot code is used.
export PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"

if [[ -n "${PIXI_PYTHON}" ]]; then
  PY=( "${PIXI_PYTHON}" )
else
  PY=( "${PIXI}" run --frozen -e default python )
fi
nohup "${PY[@]}" -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML_PATH}" \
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
  --reshuffle-prob 0.35 \
  >> "${log_file}" 2>&1 &
echo $! > "${pid_file}"
echo "LAUNCHED ${SYSTEM} pid=$(cat "${pid_file}") gpu=${gpu}"
echo "Monitor: bash scripts/monitor_oneopes_study.sh ${log_dir}"
_assert_burn_alive

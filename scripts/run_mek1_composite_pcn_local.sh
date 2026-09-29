#!/usr/bin/env bash
# MEK1 composite PT OPES, 100% suffix pCN. Fresh roots, RESUME=never.
# GPU0: MetaD. GPU1: Explore.
#
# Usage:
#   bash scripts/run_mek1_composite_pcn_local.sh
#   GPU_METAD=0 GPU_EXPLORE=1 N_ROUNDS=10000 bash scripts/run_mek1_composite_pcn_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

N_ROUNDS="${N_ROUNDS:-10000}"
RESUME="${RESUME:-never}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
PCN_RHO="${PCN_RHO:-0.8}"
# Boltz-2 predict defaults: --sampling_steps 200, --recycling_steps 3
N_SDE_STEPS="${N_SDE_STEPS:-200}"
RECYCLING_STEPS="${RECYCLING_STEPS:-3}"
GPU_METAD="${GPU_METAD:-0}"
GPU_EXPLORE="${GPU_EXPLORE:-1}"
STOP_OCCUPANTS="${STOP_OCCUPANTS:-1}"

OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_opes_composite_pt_pcn}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/mek1_opes_composite_pt_pcn}"
YAML_METAD_SRC="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad.yaml"
YAML_EXPLORE_SRC="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore.yaml"
SEED_METAD="${SEED_METAD:-20260724}"
SEED_EXPLORE="${SEED_EXPLORE:-20260725}"

if [[ "${RESUME}" != "never" ]]; then
  echo "ERROR: RESUME must be never for this first pCN pair (got ${RESUME})" >&2
  exit 1
fi

_patch_pcn_yaml() {
  local src="$1"
  local dest="$2"
  local name="$3"
  pixi run --frozen -e default python - "$src" "$dest" "$name" "${PCN_RHO}" "${N_SDE_STEPS}" "${RECYCLING_STEPS}" <<'PY'
import sys
from pathlib import Path

import yaml

src, dest, name, rho = sys.argv[1], Path(sys.argv[2]), sys.argv[3], float(sys.argv[4])
n_sde, recycle = int(sys.argv[5]), int(sys.argv[6])
campaign = yaml.safe_load(Path(src).read_text(encoding="utf-8"))
study = dict(campaign.get("study") or {})
study["reshuffle_prob"] = 0.0
study["pcn_prob"] = 1.0
study["opes_steer_lambda"] = 0.0
study["pcn"] = {"rho": rho, "full_seed": False}
campaign["study"] = study
campaign["name"] = name
system = dict(campaign.get("system") or {})
system["diffusion_steps"] = n_sde
system["recycling_steps"] = recycle
campaign["system"] = system
rollout = dict(campaign.get("rollout") or {})
rollout["n_sde_steps"] = n_sde
rollout["recycling_steps"] = recycle
campaign["rollout"] = rollout
dest.parent.mkdir(parents=True, exist_ok=True)
dest.write_text(yaml.safe_dump(campaign, sort_keys=False), encoding="utf-8")
print(dest)
PY
}

_refuse_if_run_artifacts_present() {
  local output="$1"
  local label="$2"
  if [[ ! -d "${output}" ]]; then
    return 0
  fi
  local hit=""
  [[ -d "${output}/checkpoints" ]] && hit="checkpoints/"
  [[ -f "${output}/state.pt" ]] && hit="${hit} state.pt"
  [[ -f "${output}/latest_checkpoint.json" ]] && hit="${hit} latest_checkpoint.json"
  if [[ -n "${hit}" ]]; then
    echo "ERROR: refuse ${label}: run artifacts already in ${output}:${hit}" >&2
    exit 1
  fi
}

_stop_pid() {
  local pid="$1"
  local label="$2"
  [[ -n "${pid}" ]] || return 0
  kill -0 "${pid}" 2>/dev/null || return 0
  echo "Stopping ${label} pid=${pid}"
  kill "${pid}" 2>/dev/null || true
  local i
  for i in $(seq 1 20); do
    kill -0 "${pid}" 2>/dev/null || return 0
    sleep 1
  done
  echo "  SIGKILL ${label} pid=${pid}"
  kill -9 "${pid}" 2>/dev/null || true
}

_stop_gpu_occupants() {
  local gpu="$1"
  local uuid line pid args
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -n "${uuid}" ]] || return 0
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    [[ -n "${args}" ]] || continue
    if [[ "${args}" == *gpu_burn.py* ]]; then
      _stop_pid "${pid}" "gpu_burn GPU${gpu}"
      continue
    fi
    echo "Stopping occupant on GPU${gpu} pid=${pid}"
    echo "  ${args}"
    local ppid
    ppid="$(ps -o ppid= -p "${pid}" | tr -d ' ')"
    _stop_pid "${pid}" "GPU${gpu} job"
    if [[ -n "${ppid}" && "${ppid}" != "1" ]]; then
      _stop_pid "${ppid}" "GPU${gpu} parent"
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
}

_wait_gpu_free() {
  local gpu="$1"
  local i used
  for i in $(seq 1 30); do
    used="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" | tr -d ' ')"
    if [[ "${used}" -lt 2000 ]]; then
      echo "GPU${gpu} free (${used} MiB)"
      return 0
    fi
    sleep 2
  done
  echo "ERROR: GPU${gpu} still busy after stop (${used} MiB)" >&2
  nvidia-smi -i "${gpu}"
  exit 1
}

_launch_cell() {
  local cell="$1"
  local gpu="$2"
  local yaml="$3"
  local seed="$4"
  local output="${OUT_ROOT}/${cell}"
  local log_dir="${LOG_ROOT}/${cell}"
  local log_file="${log_dir}/study.log"
  local pid_file="${log_dir}/study.pid"

  _refuse_if_run_artifacts_present "${output}" "${cell}"
  mkdir -p "${output}" "${log_dir}"
  if [[ -f "${pid_file}" ]]; then
    local old_pid
    old_pid="$(cat "${pid_file}")"
    if kill -0 "${old_pid}" 2>/dev/null; then
      echo "ERROR: ${cell} already running pid=${old_pid}" >&2
      exit 1
    fi
  fi
  : > "${log_file}"
  echo "$(date -Is) launching ${cell} on cuda:${gpu} pcn_prob=1 rho=${PCN_RHO} batch=${SHOOT_BATCH} n_rounds=${N_ROUNDS} n_sde=${N_SDE_STEPS} recycle=${RECYCLING_STEPS}" | tee -a "${log_file}"

  env CUDA_VISIBLE_DEVICES="${gpu}" \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}" \
    MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}" \
    OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}" \
    NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}" \
    PYTHONUNBUFFERED=1 \
    TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}" \
    TPS_COMPILE_BATCH_PAD="${SHOOT_BATCH}" \
    TPS_PHASE_TIMING=1 \
    TPS_PHASE_TIMING_PATH="${output}/phase_timing.jsonl" \
    PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    nohup pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
      --yaml "${yaml}" \
      --output "${output}" \
      --n-rounds "${N_ROUNDS}" \
      --n-sde-steps "${N_SDE_STEPS}" \
      --device cuda:0 \
      --integrator stochastic_heun \
      --seed "${seed}" \
      --n-walkers 1 \
      --collect-replica0-interval 1 \
      --checkpoint-interval 50 \
      --checkpoint-keep-last 8 \
      --resume "${RESUME}" \
      --reshuffle-prob 0.0 \
      >> "${log_file}" 2>&1 &

  echo $! > "${pid_file}"
  echo "  ${cell} PID=$(cat "${pid_file}") GPU=${gpu} log=${log_file}"
}

echo "MEK1 composite PT pCN  host=$(hostname -s)"
echo "  GPU${GPU_METAD}=metad  GPU${GPU_EXPLORE}=explore  n_rounds=${N_ROUNDS} rho=${PCN_RHO} n_sde=${N_SDE_STEPS} recycle=${RECYCLING_STEPS}"
echo "  out=${OUT_ROOT}"

YAML_METAD="${OUT_ROOT}/metad/campaign.yaml"
YAML_EXPLORE="${OUT_ROOT}/explore/campaign.yaml"
_patch_pcn_yaml "${YAML_METAD_SRC}" "${YAML_METAD}" "oneopes_mek1_fzc_opes_composite_pt_metad_pcn"
_patch_pcn_yaml "${YAML_EXPLORE_SRC}" "${YAML_EXPLORE}" "oneopes_mek1_fzc_opes_composite_pt_explore_pcn"

BURN_PAUSE="${COFOLDING_BOLTZMANN_ROOT:-/scratch/mh7373/cofolding-boltzmann}/logs/gpu_burn/PAUSE"
if [[ -d "$(dirname "${BURN_PAUSE}")" ]]; then
  touch "${BURN_PAUSE}"
  echo "  paused burn watchdog (${BURN_PAUSE})"
fi

if [[ "${STOP_OCCUPANTS}" == "1" ]]; then
  _stop_gpu_occupants "${GPU_METAD}"
  _stop_gpu_occupants "${GPU_EXPLORE}"
  _wait_gpu_free "${GPU_METAD}"
  _wait_gpu_free "${GPU_EXPLORE}"
fi

_launch_cell metad "${GPU_METAD}" "${YAML_METAD}" "${SEED_METAD}"
_launch_cell explore "${GPU_EXPLORE}" "${YAML_EXPLORE}" "${SEED_EXPLORE}"

echo "Monitor: nvidia-smi; tail -f ${LOG_ROOT}/metad/study.log ${LOG_ROOT}/explore/study.log"

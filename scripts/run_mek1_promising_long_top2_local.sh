#!/usr/bin/env bash
# MEK1 long runs (top-2 cut-short candidates): fresh roots, RESUME=never, ~100% GPU SM.
# GPU0: OPES composite Explore (#1). GPU1: FES survey MetaD per_group+vanilla (#2).
#
# Optional STOP_RESHUFFLE=1 (default): SIGTERM live γ=25/γ=400 reshuffle, then immediately
# launch both long cells — no idle gap. Pauses gpu_burn watchdog and kills burn on GPU0/1.
#
# Does not write into historical trees (composite_pt_v1, fixedsigma, journal_v3, reshuffle).
#
# Usage:
#   bash scripts/run_mek1_promising_long_top2_local.sh
#   STOP_RESHUFFLE=0 bash scripts/run_mek1_promising_long_top2_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

N_ROUNDS="${N_ROUNDS:-10000}"
RESUME="${RESUME:-never}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"
STOP_RESHUFFLE="${STOP_RESHUFFLE:-1}"
GPU_EXPLORE="${GPU_EXPLORE:-0}"
GPU_METAD="${GPU_METAD:-1}"

OUT_ROOT_COMP="${OUT_ROOT_COMP:-${ROOT}/outputs/mek1_opes_composite_pt_v1_long}"
LOG_ROOT_COMP="${LOG_ROOT_COMP:-${ROOT}/logs/mek1_opes_composite_pt_v1_long}"
OUT_ROOT_METAD="${OUT_ROOT_METAD:-${ROOT}/outputs/mek1_fes_survey_fixedsigma_metad_pergroup_long}"
LOG_ROOT_METAD="${LOG_ROOT_METAD:-${ROOT}/logs/mek1_fes_survey_fixedsigma_metad_pergroup_long}"

RESHUFFLE_LOG_ROOT="${ROOT}/logs/mek1_metad_reshuffle_g25_g400_r0x10"
YAML_EXPLORE="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_explore.yaml"
YAML_METAD="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_fes_survey_metad_pergroup_vanilla.yaml"
SEED_EXPLORE="${SEED_EXPLORE:-20260724}"
SEED_METAD="${SEED_METAD:-20260724}"

if [[ "${RESUME}" != "never" ]]; then
  echo "ERROR: RESUME must be never for this campaign (got ${RESUME})" >&2
  exit 1
fi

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
  if compgen -G "${output}/rank_"* >/dev/null 2>&1; then
    hit="${hit} rank_*/"
  fi
  if compgen -G "${output}/**/deposit_journal.jsonl" >/dev/null 2>&1; then
    hit="${hit} deposit_journal.jsonl"
  fi
  if [[ -n "${hit}" ]]; then
    echo "ERROR: refuse ${label}: run artifacts already in ${output}:${hit}" >&2
    echo "  Use a fresh OUT_ROOT or remove artifacts manually (not part of this campaign)." >&2
    exit 1
  fi
}

_stop_pid_file() {
  local pid_file="$1"
  local label="$2"
  [[ -f "${pid_file}" ]] || return 0
  local pid
  pid="$(cat "${pid_file}" 2>/dev/null || true)"
  [[ -n "${pid}" ]] || return 0
  if ! kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi
  echo "Stopping ${label} pid=${pid}"
  kill "${pid}" 2>/dev/null || true
  local i
  for i in $(seq 1 15); do
    kill -0 "${pid}" 2>/dev/null || return 0
    sleep 1
  done
  echo "  SIGKILL ${label} pid=${pid}"
  kill -9 "${pid}" 2>/dev/null || true
}

_stop_reshuffle_pair() {
  _stop_pid_file "${RESHUFFLE_LOG_ROOT}/g25/study.pid" "reshuffle g25"
  _stop_pid_file "${RESHUFFLE_LOG_ROOT}/g400/study.pid" "reshuffle g400"
}

_gpu_apps() {
  local gpu="$1"
  local uuid
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -n "${uuid}" ]] || return 1
  nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true
}

_refuse_foreign_gpu() {
  local gpu="$1"
  local cell="$2"
  local line pid args
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    [[ -z "${args}" ]] && continue
    if [[ "${args}" == *gpu_burn.py* ]]; then
      continue
    fi
    if [[ "${args}" == *metad_reshuffle* || "${args}" == *oneopes_mek1_fzc_metad_reshuffle* ]]; then
      continue
    fi
    if [[ "${args}" == *oneopes* || "${args}" == *tps_cofolding* ]]; then
      echo "ERROR: refuse ${cell} on GPU${gpu}: foreign OneOPES pid=${pid}" >&2
      echo "  ${args}" >&2
      exit 1
    fi
  done < <(_gpu_apps "${gpu}" || true)
}

_kill_gpu_burn() {
  local gpu="$1"
  local uuid line pid args
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -n "${uuid}" ]] || return 0
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${args}" == *gpu_burn.py* ]]; then
      echo "Stopping gpu_burn.py pid=${pid} on GPU ${gpu}"
      kill "${pid}" 2>/dev/null || true
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
}

_kill_gpu_burn_monitor() {
  local mon_pid_file="${COFOLDING_BOLTZMANN_ROOT:-/scratch/mh7373/cofolding-boltzmann}/logs/gpu_burn/monitor.pid"
  local mon_pid=""
  if [[ -f "${mon_pid_file}" ]]; then
    mon_pid="$(cat "${mon_pid_file}" 2>/dev/null || true)"
  fi
  if [[ -n "${mon_pid}" ]] && kill -0 "${mon_pid}" 2>/dev/null; then
    echo "Stopping monitor_gpu_burn.sh pid=${mon_pid}"
    kill "${mon_pid}" 2>/dev/null || true
  fi
  local live
  live="$(pgrep -f 'monitor_gpu_burn.sh' || true)"
  if [[ -n "${live}" ]]; then
    echo "Stopping leftover monitor_gpu_burn.sh pids=${live}"
    # shellcheck disable=SC2086
    kill ${live} 2>/dev/null || true
  fi
}

_launch_cell() {
  local cell="$1"
  local gpu="$2"
  local yaml="$3"
  local seed="$4"
  local out_root="$5"
  local log_root="$6"
  local output="${out_root}/${cell}"
  local log_dir="${log_root}/${cell}"
  local log_file="${log_dir}/study.log"
  local pid_file="${log_dir}/study.pid"

  if [[ ! -f "${yaml}" ]]; then
    echo "ERROR: missing ${yaml}" >&2
    exit 1
  fi
  _refuse_if_run_artifacts_present "${output}" "${cell}"
  _refuse_foreign_gpu "${gpu}" "${cell}"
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
  echo "$(date -Is) launching ${cell} on cuda:${gpu} batch=${SHOOT_BATCH} reshuffle=${RESHUFFLE_PROB} resume=${RESUME}" | tee -a "${log_file}"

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
      --device cuda:0 \
      --integrator stochastic_heun \
      --seed "${seed}" \
      --n-walkers 1 \
      --collect-replica0-interval 1 \
      --checkpoint-interval 50 \
      --checkpoint-keep-last 8 \
      --resume "${RESUME}" \
      --reshuffle-prob "${RESHUFFLE_PROB}" \
      >> "${log_file}" 2>&1 &

  echo $! > "${pid_file}"
  echo "  ${cell} PID=$(cat "${pid_file}") GPU=${gpu} log=${log_file}"
}

echo "MEK1 promising long (top-2 local)  host=$(hostname -s)"
echo "  GPU${GPU_EXPLORE}=composite explore  GPU${GPU_METAD}=metad pergroup  n_rounds=${N_ROUNDS}"
echo "  out_comp=${OUT_ROOT_COMP}  out_metad=${OUT_ROOT_METAD}"

if [[ "${STOP_RESHUFFLE}" == "1" || "${STOP_RESHUFFLE}" == "true" ]]; then
  echo "  stopping reshuffle g25/g400 (if running)"
  _stop_reshuffle_pair
fi

BURN_PAUSE="${COFOLDING_BOLTZMANN_ROOT:-/scratch/mh7373/cofolding-boltzmann}/logs/gpu_burn/PAUSE"
if [[ -d "$(dirname "${BURN_PAUSE}")" ]]; then
  touch "${BURN_PAUSE}"
  echo "  paused burn watchdog (${BURN_PAUSE})"
fi
_kill_gpu_burn_monitor
for gpu in "${GPU_EXPLORE}" "${GPU_METAD}"; do
  _kill_gpu_burn "${gpu}"
done

_launch_cell explore "${GPU_EXPLORE}" "${YAML_EXPLORE}" "${SEED_EXPLORE}" "${OUT_ROOT_COMP}" "${LOG_ROOT_COMP}"
_launch_cell metad "${GPU_METAD}" "${YAML_METAD}" "${SEED_METAD}" "${OUT_ROOT_METAD}" "${LOG_ROOT_METAD}"

echo "Monitor: nvidia-smi dmon -s u; tail -f ${LOG_ROOT_COMP}/explore/study.log ${LOG_ROOT_METAD}/metad/study.log"

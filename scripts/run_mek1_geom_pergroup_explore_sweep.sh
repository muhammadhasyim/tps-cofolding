#!/usr/bin/env bash
# Phase C: launch exploration knobs after Phase B height cells exist.
# Sequential: alpha=0, then steer, then mixed moves.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

N_ROUNDS="${N_ROUNDS:-500}"
POLL_S="${POLL_S:-30}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
SCAN="${ROOT}/outputs/tube_mw_mek1_alpha_scan"
LOG_ROOT="${ROOT}/logs/tube_mw_mek1_alpha_scan"

free_gpu() {
  local idx uuid line pid args
  for idx in 0 1; do
    uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${idx}" 2>/dev/null | head -1 | tr -d ' ')"
    [[ -n "${uuid}" ]] || continue
    local busy=0
    while IFS= read -r line; do
      [[ -z "${line}" ]] && continue
      pid="${line%%,*}"
      pid="${pid// /}"
      args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
      if [[ -n "${args}" && "${args}" != *gpu_burn.py* ]]; then
        busy=1
        break
      fi
    done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
    if [[ "${busy}" -eq 0 ]]; then
      echo "${idx}"
      return 0
    fi
  done
  return 1
}

launch_one() {
  local name="$1"
  local yaml="$2"
  local out="$3"
  local logdir="$4"
  local gpu="$5"
  mkdir -p "${logdir}" "${out}"
  local pid_file="${logdir}/study.pid"
  local log_file="${logdir}/study.log"
  if [[ -f "${pid_file}" ]] && kill -0 "$(cat "${pid_file}")" 2>/dev/null; then
    echo "already running ${name} pid=$(cat "${pid_file}")"
    return 0
  fi
  : > "${log_file}"
  env CUDA_VISIBLE_DEVICES="${gpu}" \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}" \
    TPS_COMPILE_BATCH_PAD="${SHOOT_BATCH}" \
    PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}" \
    nohup pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
      --yaml "${yaml}" \
      --output "${out}" \
      --n-rounds "${N_ROUNDS}" \
      --device cuda:0 \
      --integrator stochastic_heun \
      --seed 20260724 \
      --n-walkers 1 \
      --collect-replica0-interval 1 \
      --checkpoint-interval 50 \
      --checkpoint-keep-last 8 \
      --resume never \
      >> "${log_file}" 2>&1 &
  echo $! > "${pid_file}"
  echo "$(date -Is) launched ${name} pid=$(cat "${pid_file}") gpu=${gpu}"
}

wait_finished() {
  local pid="$1"
  while kill -0 "${pid}" 2>/dev/null; do
    sleep "${POLL_S}"
  done
}

H2_OCC="${SCAN}/a05_pace1_geom_pergroup_h2/occupancy.json"
echo "$(date -Is) waiting for Phase B h2 occupancy at ${H2_OCC}"
while [[ ! -f "${H2_OCC}" ]]; do
  sleep "${POLL_S}"
done

pairs=(
  "a0:${SCAN}/mek1_a0_pace1_geom_pergroup.yaml:${SCAN}/a0_pace1_geom_pergroup:${LOG_ROOT}/a0_pace1_geom_pergroup"
  "steer:${SCAN}/mek1_a05_pace1_geom_pergroup_steer.yaml:${SCAN}/a05_pace1_geom_pergroup_steer:${LOG_ROOT}/a05_pace1_geom_pergroup_steer"
  "mixed:${SCAN}/mek1_a05_pace1_geom_pergroup_mixed.yaml:${SCAN}/a05_pace1_geom_pergroup_mixed:${LOG_ROOT}/a05_pace1_geom_pergroup_mixed"
)

for spec in "${pairs[@]}"; do
  IFS=: read -r name yaml out logdir <<<"${spec}"
  while ! GPU="$(free_gpu)"; do
    sleep "${POLL_S}"
  done
  launch_one "${name}" "${yaml}" "${out}" "${logdir}" "${GPU}"
  wait_finished "$(cat "${logdir}/study.pid")"
done
echo "$(date -Is) Phase C explore sweep finished"

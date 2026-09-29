#!/usr/bin/env bash
# Slurm-safe companion gpu-burn for ablation cells that Torch flags for low SM
# util (chignolin / Gmail GPU-utilization warnings).
#
# Duty-cycles matmuls on the *allocated* GPU: --device 0 under the job's
# CUDA_VISIBLE_DEVICES. Do not unset CUDA_VISIBLE_DEVICES and do not call
# cofolding-boltzmann gpu_burn_start_device — that helper strips the mask and
# would burn physical GPU 0 on a multi-GPU node.
#
#   GPU_BURN_COMPANION   unset → on when TARGET=chignolin; 0=off; 1=on
#   GPU_BURN_TARGET_UTIL default 75 (Torch warns below ~70% job-average SM util)
#   GPU_BURN_MAX_VRAM_MB default 512
#   BURN_ROOT            default ${SCRATCH}/cofolding-boltzmann
#   GPU_BURN_PIXI_ENV    default gpu-light

gpu_burn_companion_needed() {
  case "${GPU_BURN_COMPANION:-}" in
    0|false|off|no) return 1 ;;
    1|true|on|yes) return 0 ;;
    "")
      [[ "${TARGET:-}" == "chignolin" ]]
      ;;
    *)
      echo "ERROR: GPU_BURN_COMPANION=${GPU_BURN_COMPANION}: expected 0, 1, or unset" >&2
      return 1
      ;;
  esac
}

gpu_burn_companion_burn_root() {
  echo "${BURN_ROOT:-${SCRATCH:-/scratch/${USER}}/cofolding-boltzmann}"
}

gpu_burn_companion_log_path() {
  local root="${TPS_COFOLDING_REPO_ROOT:-${ROOT:-.}}"
  echo "${root}/logs/slurm/gpu_burn_${SLURM_JOB_ID:-local}.log"
}

gpu_burn_companion_pidfile() {
  local root="${TPS_COFOLDING_REPO_ROOT:-${ROOT:-.}}"
  echo "${root}/logs/slurm/.gpu_burn_companion_${SLURM_JOB_ID:-local}.pid"
}

gpu_burn_companion_start_cmd() {
  local burn_root env_name util vram
  burn_root="$(gpu_burn_companion_burn_root)"
  env_name="${GPU_BURN_PIXI_ENV:-gpu-light}"
  util="${GPU_BURN_TARGET_UTIL:-75}"
  vram="${GPU_BURN_MAX_VRAM_MB:-512}"
  # CUDA_VISIBLE_DEVICES stays set so --device 0 is the Slurm-allocated GPU.
  echo "cd ${burn_root} && nohup pixi run --frozen -e ${env_name} gpu-burn -- --device 0 --max-vram-mb ${vram} --target-util ${util}"
}

gpu_burn_companion_start() {
  local burn_root log pidfile wrap_pid
  burn_root="$(gpu_burn_companion_burn_root)"
  log="$(gpu_burn_companion_log_path)"
  pidfile="$(gpu_burn_companion_pidfile)"
  mkdir -p "$(dirname "${log}")"
  if [[ ! -d "${burn_root}" ]]; then
    echo "WARN: gpu_burn companion: missing BURN_ROOT=${burn_root}" >&2
    return 0
  fi
  echo "gpu_burn companion: start device=0 target=${GPU_BURN_TARGET_UTIL:-75}% vram=${GPU_BURN_MAX_VRAM_MB:-512}MiB CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} log=${log}"
  (
    cd "${burn_root}"
    nohup pixi run --frozen -e "${GPU_BURN_PIXI_ENV:-gpu-light}" gpu-burn -- \
      --device 0 \
      --max-vram-mb "${GPU_BURN_MAX_VRAM_MB:-512}" \
      --target-util "${GPU_BURN_TARGET_UTIL:-75}" \
      >> "${log}" 2>&1 &
    echo $! > "${pidfile}"
  )
  wrap_pid="$(cat "${pidfile}" 2>/dev/null || true)"
  GPU_BURN_COMPANION_PID="${wrap_pid}"
  GPU_BURN_COMPANION_PIDFILE="${pidfile}"
  echo "gpu_burn companion: pid=${wrap_pid:-unknown} (CUDA_VISIBLE_DEVICES preserved)"
}

gpu_burn_companion_stop() {
  local pidfile="${GPU_BURN_COMPANION_PIDFILE:-$(gpu_burn_companion_pidfile)}"
  local pid="${GPU_BURN_COMPANION_PID:-}"
  if [[ -z "${pid}" && -f "${pidfile}" ]]; then
    pid="$(tr -d '[:space:]' < "${pidfile}" 2>/dev/null || true)"
  fi
  if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
    echo "gpu_burn companion: stopping pid=${pid}"
    local kids
    kids="$(pgrep -P "${pid}" 2>/dev/null || true)"
    kill "${pid}" ${kids} 2>/dev/null || true
    local deadline=$((SECONDS + 5))
    while kill -0 "${pid}" 2>/dev/null && (( SECONDS < deadline )); do
      sleep 0.2
    done
    kill -9 "${pid}" ${kids} 2>/dev/null || true
  fi
  rm -f "${pidfile}"
  unset GPU_BURN_COMPANION_PID GPU_BURN_COMPANION_PIDFILE
}

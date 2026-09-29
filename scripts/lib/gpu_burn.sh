#!/usr/bin/env bash
# Shared gpu-burn start/stop/detect helpers for wrap allocations.
#
#   source "${ROOT}/scripts/lib/gpu_burn.sh"

GPU_BURN_PIXI_ENV="${GPU_BURN_PIXI_ENV:-default}"
GPU_BURN_MAX_VRAM_MB="${GPU_BURN_MAX_VRAM_MB:-0}"
GPU_BURN_TARGET_UTIL="${GPU_BURN_TARGET_UTIL:-100}"
GPU_BURN_LOG_DIR="${GPU_BURN_LOG_DIR:-${ROOT:-}/logs/gpu_burn}"

_gpu_burn_root() {
  if [[ -n "${ROOT:-}" ]]; then
    echo "${ROOT}"
  else
    cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd
  fi
}

gpu_burn_log_path() {
  local device="$1"
  local root
  root="$(_gpu_burn_root)"
  local log_dir="${GPU_BURN_LOG_DIR:-${root}/logs/gpu_burn}"
  echo "${log_dir}/gpu_burn_device${device}.log"
}

gpu_burn_pidfile_path() {
  local device="$1"
  local suffix="${2:-local}"
  local root
  root="$(_gpu_burn_root)"
  local log_dir="${GPU_BURN_LOG_DIR:-${root}/logs/gpu_burn}"
  echo "${log_dir}/.gpu_burn_device${device}_${suffix}.pid"
}

_gpu_burn_read_cmdline() {
  local pid="$1"
  tr '\0' ' ' < "/proc/${pid}/cmdline" 2>/dev/null || true
}

_gpu_burn_arg_value() {
  local cmdline="$1"
  local flag="$2"
  python3 - "${cmdline}" "${flag}" <<'PY'
import shlex, sys

parts = shlex.split(sys.argv[1])
flag = sys.argv[2]
for i, part in enumerate(parts):
    if part == flag and i + 1 < len(parts):
        print(parts[i + 1])
        break
    if part.startswith(flag + "="):
        print(part.split("=", 1)[1])
        break
PY
}

gpu_burn_pid_matches_device() {
  local pid="$1"
  local device="$2"
  local cmdline
  cmdline="$(_gpu_burn_read_cmdline "${pid}")"
  [[ "${cmdline}" == *"gpu_burn.py"* ]] || return 1
  local dev_val
  dev_val="$(_gpu_burn_arg_value "${cmdline}" "--device")"
  [[ "${dev_val}" == "${device}" ]]
}

gpu_burn_find_pid() {
  local device="$1"
  local pid
  for pid in $(pgrep -f "scripts/gpu_burn.py" 2>/dev/null || true); do
    if gpu_burn_pid_matches_device "${pid}" "${device}"; then
      echo "${pid}"
      return 0
    fi
  done
  return 1
}

gpu_burn_cmdline_ok() {
  local pid="$1"
  local device="${2:-}"
  local cmdline
  cmdline="$(_gpu_burn_read_cmdline "${pid}")"
  [[ "${cmdline}" == *"gpu_burn.py"* ]] || return 1

  if [[ -n "${device}" ]]; then
    local dev_val
    dev_val="$(_gpu_burn_arg_value "${cmdline}" "--device")"
    [[ "${dev_val}" == "${device}" ]] || return 1
  fi

  local target_val max_vram_val
  target_val="$(_gpu_burn_arg_value "${cmdline}" "--target-util")"
  max_vram_val="$(_gpu_burn_arg_value "${cmdline}" "--max-vram-mb")"
  [[ "${target_val}" == "${GPU_BURN_TARGET_UTIL}" ]] || return 1
  [[ "${max_vram_val}" == "${GPU_BURN_MAX_VRAM_MB}" ]] || return 1
  return 0
}

gpu_burn_stop_device() {
  local device="$1"
  local pid
  pid="$(gpu_burn_find_pid "${device}" 2>/dev/null || true)"
  if [[ -z "${pid}" ]]; then
    return 0
  fi
  kill "${pid}" 2>/dev/null || true
  local deadline=$((SECONDS + 5))
  while kill -0 "${pid}" 2>/dev/null; do
    if (( SECONDS >= deadline )); then
      kill -9 "${pid}" 2>/dev/null || true
      break
    fi
    sleep 0.2
  done
}

gpu_burn_start_device() {
  local device="$1"
  local pidfile_suffix="${2:-local}"
  local root log pidfile
  root="$(_gpu_burn_root)"
  log="$(gpu_burn_log_path "${device}")"
  pidfile="$(gpu_burn_pidfile_path "${device}" "${pidfile_suffix}")"
  mkdir -p "$(dirname "${log}")"

  cd "${root}"
  env -u CUDA_VISIBLE_DEVICES nohup pixi run --frozen -e "${GPU_BURN_PIXI_ENV}" gpu-burn -- \
    --device "${device}" \
    --max-vram-mb "${GPU_BURN_MAX_VRAM_MB}" \
    --target-util "${GPU_BURN_TARGET_UTIL}" \
    >> "${log}" 2>&1 &

  local deadline=$((SECONDS + 30))
  local pid=""
  while (( SECONDS < deadline )); do
    pid="$(gpu_burn_find_pid "${device}" 2>/dev/null || true)"
    if [[ -n "${pid}" ]]; then
      echo "${pid}" > "${pidfile}"
      GPU_BURN_PID="${pid}"
      GPU_BURN_PIDFILE="${pidfile}"
      echo "${pid}"
      return 0
    fi
    sleep 0.5
  done

  echo "gpu_burn_start_device: failed to detect gpu_burn.py on device ${device}" >&2
  return 1
}

gpu_burn_query_util() {
  local device="$1"
  nvidia-smi \
    --query-gpu=utilization.gpu \
    --format=csv,noheader,nounits \
    -i "${device}" 2>/dev/null | head -1 | tr -d ' ' || true
}

#!/usr/bin/env bash
# Size TPS_CROSS_REPLICA_SHOOT_BATCH for the six ConforNet composite cells.
#
# Runs on the wrap node (default HOST=gl047) as three GPU0/GPU1 waves:
#   PF0708 + OCC_13226, TSIB_1728 + TM_1701, mdfA + ptsG.
# gpu-burn is paused for the science GPU, then restarted as soon as that
# target finishes so a 10-minute util dip cannot kill the allocation.
#
# Usage (on gl047):
#   bash scripts/run_confornet_vram_sweep_local.sh
#   GATE_DURATION_SEC=480 BATCHES="8 16 32 74 148" bash scripts/run_confornet_vram_sweep_local.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

HOST="${HOST:-gl047}"
BURN_ROOT="${BURN_ROOT:-/scratch/mh7373/cofolding-boltzmann}"
export GPU_BURN_TARGET_UTIL="${GPU_BURN_TARGET_UTIL:-100}"
export GPU_BURN_MAX_VRAM_MB="${GPU_BURN_MAX_VRAM_MB:-512}"
BURN_PAUSE_FILE="${BURN_PAUSE_FILE:-${BURN_ROOT}/logs/gpu_burn/PAUSE}"
REPORT_ROOT="${REPORT_ROOT:-${ROOT}/outputs/profile/confornet_vram}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/local/confornet_vram_sweep}"
GATE_DURATION_SEC="${GATE_DURATION_SEC:-600}"
GATE_MIN_UTIL="${GATE_MIN_UTIL:-75}"
GATE_INTERVAL_SEC="${GATE_INTERVAL_SEC:-5}"
BATCHES="${BATCHES:-8 16 32 64 74 96 128 148 176 192}"
COMPILE_MODE="${COMPILE_MODE:-campaign}"
PIXI_ENV="${PIXI_ENV:-of3p}"
SUMMARY_CSV="${SUMMARY_CSV:-${REPORT_ROOT}/summary.csv}"

# Ablation composite_metad YAMLs:
#   oneopes_confornets_PF0708_opes_composite_pt_metad.yaml
#   oneopes_confornets_OCC_13226_opes_composite_pt_metad.yaml
#   oneopes_confornets_TSIB_1728_opes_composite_pt_metad.yaml
#   oneopes_confornets_TM_1701_opes_composite_pt_metad.yaml
#   oneopes_confornets_mdfA_opes_composite_pt_metad.yaml
#   oneopes_confornets_ptsG_opes_composite_pt_metad.yaml
TARGETS=(PF0708 OCC_13226 TSIB_1728 TM_1701 mdfA ptsG)

_on_host() { [[ "$(hostname -s)" == "${HOST}" ]]; }
if ! _on_host; then
  exec ssh -o BatchMode=yes -o ConnectTimeout=15 "${HOST}" \
    "cd '${ROOT}' && HOST='${HOST}' BURN_ROOT='${BURN_ROOT}' \
     BURN_PAUSE_FILE='${BURN_PAUSE_FILE}' REPORT_ROOT='${REPORT_ROOT}' \
     LOG_ROOT='${LOG_ROOT}' GATE_DURATION_SEC='${GATE_DURATION_SEC}' \
     GATE_MIN_UTIL='${GATE_MIN_UTIL}' GATE_INTERVAL_SEC='${GATE_INTERVAL_SEC}' \
     BATCHES='${BATCHES}' COMPILE_MODE='${COMPILE_MODE}' PIXI_ENV='${PIXI_ENV}' \
     SUMMARY_CSV='${SUMMARY_CSV}' \
     bash scripts/run_confornet_vram_sweep_local.sh"
fi

if [[ -x "${ROOT}/.pixi/envs/default/bin/python" ]]; then
  PY_DEFAULT="${ROOT}/.pixi/envs/default/bin/python"
else
  PY_DEFAULT="python3"
fi

mkdir -p "${REPORT_ROOT}" "${LOG_ROOT}" "$(dirname "${BURN_PAUSE_FILE}")"

if [[ ! -f "${SUMMARY_CSV}" ]]; then
  echo "target,shoot_batch,peak_alloc_gib,gpu_busy_fraction,wall_ms_per_round,util_gate_pass,notes" \
    > "${SUMMARY_CSV}"
fi

_yaml_for() {
  echo "${ROOT}/data/campaigns/studies/ablation_5x11/oneopes_confornets_${1}_opes_composite_pt_metad.yaml"
}

_query_for() {
  echo "${ROOT}/data/of3p_queries/confornets/${1}.json"
}

_log() {
  echo "$(date -Is) $*" | tee -a "${LOG_ROOT}/orchestrator.log"
}

_source_burn_lib() {
  if [[ -f "${BURN_ROOT}/scripts/lib/gpu_burn.sh" ]]; then
    local saved_root="${ROOT}"
    ROOT="${BURN_ROOT}"
    # shellcheck source=/dev/null
    source "${BURN_ROOT}/scripts/lib/gpu_burn.sh"
    ROOT="${saved_root}"
    return 0
  fi
  return 1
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
      _log "stopping gpu_burn.py pid=${pid} on GPU ${gpu}"
      kill "${pid}" 2>/dev/null || true
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
}

_start_gpu_burn() {
  local gpu="$1"
  if _source_burn_lib && command -v gpu_burn_start_device >/dev/null 2>&1; then
    gpu_burn_start_device "${gpu}" "vram_sweep" >/dev/null || true
    return 0
  fi
  if [[ -f "${BURN_ROOT}/scripts/gpu_burn.py" ]]; then
    (
      cd "${BURN_ROOT}"
      env -u CUDA_VISIBLE_DEVICES nohup pixi run --frozen -e gpu-light python \
        scripts/gpu_burn.py --device "${gpu}" --max-vram-mb 512 --target-util 100 \
        >> "${BURN_ROOT}/logs/gpu_burn/gpu_burn_device${gpu}.log" 2>&1 &
    )
  fi
}

_pause_burn_monitor() {
  touch "${BURN_PAUSE_FILE}"
  _log "paused gpu-burn monitor at ${BURN_PAUSE_FILE}"
}

_resume_burn_monitor() {
  rm -f "${BURN_PAUSE_FILE}"
  _start_gpu_burn 0
  _start_gpu_burn 1
  _log "resumed gpu-burn on GPU0/GPU1"
}

cleanup() {
  _resume_burn_monitor || true
}
trap cleanup EXIT

_preflight() {
  local target yaml query
  for target in "${TARGETS[@]}"; do
    yaml="$(_yaml_for "${target}")"
    query="$(_query_for "${target}")"
    if [[ ! -f "${yaml}" ]]; then
      echo "ERROR: missing campaign YAML ${yaml}" >&2
      exit 1
    fi
    if [[ ! -f "${query}" ]]; then
      echo "ERROR: missing OF3p query ${query}" >&2
      exit 1
    fi
  done
}

_append_summary() {
  local target="$1"
  local shoot_batch="$2"
  local peak="$3"
  local busy="$4"
  local wall="$5"
  local gate="$6"
  local notes="$7"
  notes="${notes//,/;}"
  echo "${target},${shoot_batch},${peak},${busy},${wall},${gate},${notes}" >> "${SUMMARY_CSV}"
}

_pick_recommend() {
  local report_dir="$1"
  PYTHONPATH="${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}" "${PY_DEFAULT}" - "${report_dir}" <<'PY'
import json
import sys
from pathlib import Path

from sweep_of3p_shoot_batch import recommend

report_dir = Path(sys.argv[1])
rows_path = report_dir / "shoot_batch_sweep.json"
if not rows_path.is_file():
    raise SystemExit("missing shoot_batch_sweep.json")
rows = json.loads(rows_path.read_text(encoding="utf-8"))
best = recommend(rows)
if best is None:
    raise SystemExit("no usable batch")
out = report_dir / "recommended.json"
out.write_text(json.dumps(best, indent=2) + "\n", encoding="utf-8")
print(int(best["shoot_batch"]))
print(best.get("wall_ms_per_round", ""))
print(best.get("peak_alloc_gib", ""))
print(best.get("gpu_busy_fraction", ""))
PY
}

_confirm_rounds() {
  local wall_ms="$1"
  PYTHONPATH="${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}" "${PY_DEFAULT}" - "${wall_ms}" "${GATE_DURATION_SEC}" <<'PY'
import math
import sys

wall_ms = float(sys.argv[1] or 0.0)
gate_sec = float(sys.argv[2])
if wall_ms <= 0.0:
    print(15)
else:
    print(max(5, math.ceil((gate_sec + 60.0) * 1000.0 / wall_ms)))
PY
}

_run_target() {
  trap - EXIT
  local target="$1"
  local gpu="$2"
  local yaml report_dir log_file
  yaml="$(_yaml_for "${target}")"
  report_dir="${REPORT_ROOT}/${target}"
  log_file="${LOG_ROOT}/${target}.log"
  mkdir -p "${report_dir}"
  : > "${log_file}"

  _log "starting ${target} on GPU ${gpu}"
  # Keep gpu-burn up through OF3p load / small-batch sizing so a 10-minute
  # util dip cannot kill the wrap node. Burn is ~512 MiB; VRAM ceilings
  # still read correctly. Kill it only for the science-only util gate.
  _start_gpu_burn "${gpu}"

  local sweep_rc=0
  # shellcheck disable=SC2086
  env CUDA_VISIBLE_DEVICES="${gpu}" \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    TPS_PHASE_TIMING=1 \
    TPS_ASYNC_CHECKPOINT=1 \
    pixi run --frozen -e "${PIXI_ENV}" python scripts/sweep_of3p_shoot_batch.py sweep \
      --yaml "${yaml}" \
      --batches ${BATCHES} \
      --rounds 2 \
      --warmup 1 \
      --no-confirm-best \
      --compile-mode "${COMPILE_MODE}" \
      --in-process \
      --device cuda:0 \
      --report-dir "${report_dir}" \
      >> "${log_file}" 2>&1 || sweep_rc=$?

  if (( sweep_rc != 0 )); then
    _log "sweep failed target=${target} rc=${sweep_rc}"
    _append_summary "${target}" "" "" "" "" "false" "sweep failed rc=${sweep_rc}"
    _start_gpu_burn "${gpu}"
    return "${sweep_rc}"
  fi

  local pick shoot_batch wall_ms peak busy
  if ! pick="$(_pick_recommend "${report_dir}")"; then
    _log "no recommendation for ${target}"
    _append_summary "${target}" "" "" "" "" "false" "no usable batch"
    _start_gpu_burn "${gpu}"
    return 1
  fi
  shoot_batch="$(echo "${pick}" | sed -n '1p')"
  wall_ms="$(echo "${pick}" | sed -n '2p')"
  peak="$(echo "${pick}" | sed -n '3p')"
  busy="$(echo "${pick}" | sed -n '4p')"
  local confirm_rounds
  confirm_rounds="$(_confirm_rounds "${wall_ms}")"
  _log "${target} recommended shoot_batch=${shoot_batch} wall_ms=${wall_ms} confirm_rounds=${confirm_rounds}"
  _kill_gpu_burn "${gpu}"

  local gate_rc=0 confirm_rc=0
  "${PY_DEFAULT}" "${ROOT}/scripts/monitor_gpu_saturation_gate.py" \
    --gpu "${gpu}" \
    --duration-sec "${GATE_DURATION_SEC}" \
    --min-util "${GATE_MIN_UTIL}" \
    --interval-sec "${GATE_INTERVAL_SEC}" \
    --out-dir "${report_dir}" \
    >> "${log_file}" 2>&1 &
  local gate_pid=$!

  env CUDA_VISIBLE_DEVICES="${gpu}" \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    TPS_CROSS_REPLICA_SHOOT_BATCH="${shoot_batch}" \
    TPS_COMPILE_BATCH_PAD="${shoot_batch}" \
    TPS_COMPILE_BATCH_BUCKETS=4 \
    TPS_PHASE_TIMING=1 \
    TPS_ASYNC_CHECKPOINT=1 \
    pixi run --frozen -e "${PIXI_ENV}" python scripts/bench_oneopes_round.py \
      --yaml "${yaml}" \
      --rounds "${confirm_rounds}" \
      --warmup 3 \
      --device cuda:0 \
      --report-dir "${report_dir}/confirm_gate" \
      --collect-replica0-interval 10 \
      --structure-dump-interval "$((confirm_rounds + 4))" \
      --no-profiler \
      --no-trace \
      >> "${log_file}" 2>&1 || confirm_rc=$?

  wait "${gate_pid}" || gate_rc=$?
  local gate_pass="false"
  if (( gate_rc == 0 )); then
    gate_pass="true"
  fi
  local notes="sweep_ok"
  if (( confirm_rc != 0 )); then
    notes="confirm failed rc=${confirm_rc}"
  fi
  if [[ -f "${report_dir}/confirm_gate/summary.json" ]]; then
    local confirm_vals
    confirm_vals="$("${PY_DEFAULT}" - "${report_dir}/confirm_gate/summary.json" <<'PY'
import json, sys
s = json.loads(open(sys.argv[1], encoding="utf-8").read())
print(s.get("wall_ms_per_round", ""))
print(s.get("peak_alloc_gib", ""))
print(s.get("gpu_busy_fraction", ""))
PY
)"
    wall_ms="$(echo "${confirm_vals}" | sed -n '1p')"
    peak="$(echo "${confirm_vals}" | sed -n '2p')"
    busy="$(echo "${confirm_vals}" | sed -n '3p')"
  fi
  _append_summary "${target}" "${shoot_batch}" "${peak}" "${busy}" "${wall_ms}" "${gate_pass}" "${notes}"
  _log "finished ${target} shoot_batch=${shoot_batch} gate=${gate_pass} confirm_rc=${confirm_rc}"
  _start_gpu_burn "${gpu}"
  if (( confirm_rc != 0 )); then
    return "${confirm_rc}"
  fi
  return "${gate_rc}"
}

_preflight
_pause_burn_monitor
_log "host=$(hostname -s) batches=${BATCHES} gate=${GATE_DURATION_SEC}s compile=${COMPILE_MODE}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv || true

wave_rc=0
_run_wave() {
  local left_target="$1"
  local right_target="$2"
  local left_rc=0
  local right_rc=0
  _log "wave ${left_target}/GPU0 + ${right_target}/GPU1"
  _run_target "${left_target}" 0 &
  local left_pid=$!
  _run_target "${right_target}" 1 &
  local right_pid=$!
  wait "${left_pid}" || left_rc=$?
  wait "${right_pid}" || right_rc=$?
  if (( left_rc != 0 || right_rc != 0 )); then
    _log "wave incomplete left_rc=${left_rc} right_rc=${right_rc}"
    return 1
  fi
  return 0
}

_run_wave PF0708 OCC_13226 || wave_rc=1
_run_wave TSIB_1728 TM_1701 || wave_rc=1
_run_wave mdfA ptsG || wave_rc=1

_log "wrote ${SUMMARY_CSV}"
if (( wave_rc != 0 )); then
  echo "One or more ConforNet VRAM sweeps failed; see ${LOG_ROOT} and ${SUMMARY_CSV}" >&2
  exit 1
fi
echo "ConforNet VRAM sweep complete: ${SUMMARY_CSV}"

#!/usr/bin/env bash
# Autonomous ConforNet SHOOT_BATCH sizing — no Cursor agent required.
#
# Per (target × ablation method) cell:
#   1. Probe (skipped when target already has shoot_batch_sweep.json or a passing
#      summary row): 1 warmup + 1 round — largest non-OOM batch.
#   2. Gate: 600s util monitor (+ 300s skip) while bench keeps GPU busy.
#   3. Pass → summary.csv + target-level certification for remaining methods.
#
# Resume: skips targets in summary.csv with util_gate_pass=true; skips known-OOM
# batches from prior *_batch_*.log files.
#
# Usage (on gl047):
#   nohup bash scripts/autonomous_confornet_shoot_batch.sh >> logs/local/confornet_vram_sweep/nohup.log 2>&1 &
#   tail -f logs/local/confornet_vram_sweep/orchestrator.log
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

HOST="${HOST:-gl047}"
BURN_ROOT="${BURN_ROOT:-/scratch/mh7373/cofolding-boltzmann}"
BURN_PAUSE_FILE="${BURN_PAUSE_FILE:-${BURN_ROOT}/logs/gpu_burn/PAUSE}"
REPORT_ROOT="${REPORT_ROOT:-${ROOT}/outputs/profile/confornet_vram}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/local/confornet_vram_sweep}"
STATE_JSON="${STATE_JSON:-${LOG_ROOT}/campaign_state.json}"
LOCK_FILE="${LOCK_FILE:-${LOG_ROOT}/campaign.lock}"
SUMMARY_CSV="${SUMMARY_CSV:-${REPORT_ROOT}/summary.csv}"

GATE_DURATION_SEC="${GATE_DURATION_SEC:-600}"
GATE_SKIP_SEC="${GATE_SKIP_SEC:-300}"
GATE_MIN_UTIL="${GATE_MIN_UTIL:-75}"
GATE_INTERVAL_SEC="${GATE_INTERVAL_SEC:-5}"
BATCHES="${BATCHES:-148 128 96 74 64 32 16}"
SKIP_BATCHES="${SKIP_BATCHES:-}"
PROBE_WARMUP="${PROBE_WARMUP:-1}"
PROBE_ROUNDS="${PROBE_ROUNDS:-1}"
GATE_WARMUP="${GATE_WARMUP:-1}"
GATE_BENCH_ROUNDS="${GATE_BENCH_ROUNDS:-999}"
GATE_ONLY="${GATE_ONLY:-1}"
FORCE_PROBE="${FORCE_PROBE:-0}"
COMPILE_MODE="${COMPILE_MODE:-campaign}"
PIXI_ENV="${PIXI_ENV:-of3p}"
ABLATION_METHODS="${ABLATION_METHODS:-iid opes_explore opes_metad composite_explore composite_metad}"

TARGETS=(PF0708 OCC_13226 TSIB_1728 TM_1701 mdfA ptsG)

_on_host() { [[ "$(hostname -s)" == "${HOST}" ]]; }
if ! _on_host; then
  exec ssh -o BatchMode=yes -o ConnectTimeout=15 "${HOST}" \
    "cd '${ROOT}' && bash scripts/autonomous_confornet_shoot_batch.sh"
fi

if [[ -x "${ROOT}/.pixi/envs/default/bin/python" ]]; then
  PY="${ROOT}/.pixi/envs/default/bin/python"
else
  PY="python3"
fi

mkdir -p "${REPORT_ROOT}" "${LOG_ROOT}" "$(dirname "${BURN_PAUSE_FILE}")"
if [[ ! -f "${SUMMARY_CSV}" ]]; then
  echo "target,method,shoot_batch,peak_alloc_gib,gpu_busy_fraction,wall_ms_per_round,util_gate_pass,notes" > "${SUMMARY_CSV}"
fi

_log() { echo "$(date -Is) $*" | tee -a "${LOG_ROOT}/orchestrator.log"; }

_state_py() {
  PYTHONPATH="${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}" "${PY}" \
    "${ROOT}/scripts/confornet_shoot_batch_state.py" "$@"
}

_yaml_for() {
  local target="$1" method="$2" suffix=""
  case "${method}" in
    iid) suffix="iid" ;;
    opes_metad) suffix="opes_metad" ;;
    opes_explore) suffix="opes_explore" ;;
    composite_metad) suffix="opes_composite_pt_metad" ;;
    composite_explore) suffix="opes_composite_pt_explore" ;;
    *)
      echo "unknown ablation method: ${method}" >&2
      return 1
      ;;
  esac
  echo "${ROOT}/data/campaigns/studies/ablation_5x11/oneopes_confornets_${target}_${suffix}.yaml"
}

_cell_key() { echo "${1}:${2}"; }

_append_summary() {
  local notes="${8//,/;}"
  echo "${1},${2},${3},${4},${5},${6},${7},${notes}" >> "${SUMMARY_CSV}"
}

_kill_gpu_burn_quiet() {
  local gpu="$1" uuid line pid args pass
  for pass in 1 2 3; do
    uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
    if [[ -n "${uuid}" ]]; then
      while IFS= read -r line; do
        [[ -z "${line}" ]] && continue
        pid="${line%%,*}"; pid="${pid// /}"
        args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
        [[ "${args}" == *gpu_burn.py* ]] && kill -9 "${pid}" 2>/dev/null || true
      done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
    fi
    pkill -9 -f "gpu_burn.py --device ${gpu}" 2>/dev/null || true
    sleep 1
  done
}

_burn_guard_start() {
  local gpu="$1" marker="${LOG_ROOT}/burn_guard_gpu${gpu}.active"
  touch "${marker}"
  ( while [[ -f "${marker}" ]]; do _kill_gpu_burn_quiet "${gpu}" || true; sleep 5; done ) \
    >> "${LOG_ROOT}/burn_guard_gpu${gpu}.log" 2>&1 &
  echo $!
}

_burn_guard_stop() {
  local gpu="$1" gpid="$2"
  rm -f "${LOG_ROOT}/burn_guard_gpu${gpu}.active"
  kill "${gpid}" 2>/dev/null || true
  wait "${gpid}" 2>/dev/null || true
}

_start_gpu_burn() {
  local gpu="$1"
  if [[ -f "${BURN_ROOT}/scripts/gpu_burn.py" ]]; then
    ( cd "${BURN_ROOT}" && env -u CUDA_VISIBLE_DEVICES nohup pixi run --frozen -e gpu-light python \
        scripts/gpu_burn.py --device "${gpu}" --max-vram-mb 512 --target-util 100 \
        >> "${BURN_ROOT}/logs/gpu_burn/gpu_burn_device${gpu}.log" 2>&1 & )
  fi
}

_log_oom() { grep -qiE 'out of memory|cuda oom|CUDA error: out of memory' "$1" 2>/dev/null; }

_stop_gate_bench() {
  local bench_pid="$1" confirm_dir="$2"
  if [[ -n "${bench_pid}" ]]; then
    kill "${bench_pid}" 2>/dev/null || true
  fi
  pkill -f "bench_oneopes_round.py.*${confirm_dir}" 2>/dev/null || true
  if [[ -n "${bench_pid}" ]]; then
    wait "${bench_pid}" 2>/dev/null || true
  fi
}

_run_bench() {
  local gpu="$1" yaml="$2" batch="$3" out_dir="$4" blog="$5" warmup="$6" rounds="$7"
  local rc=0 gpid
  _kill_gpu_burn_quiet "${gpu}"
  : > "${blog}"
  gpid="$(_burn_guard_start "${gpu}")"
  env CUDA_VISIBLE_DEVICES="${gpu}" \
    OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
    PYTHONUNBUFFERED=1 \
    PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
    TPS_CROSS_REPLICA_SHOOT_BATCH="${batch}" \
    TPS_COMPILE_BATCH_PAD="${batch}" \
    TPS_COMPILE_BATCH_BUCKETS=4 \
    TPS_PHASE_TIMING=1 TPS_ASYNC_CHECKPOINT=1 \
    pixi run --frozen -e "${PIXI_ENV}" python scripts/bench_oneopes_round.py \
      --yaml "${yaml}" --rounds "${rounds}" --warmup "${warmup}" --device cuda:0 \
      --report-dir "${out_dir}" --collect-replica0-interval 10 \
      --structure-dump-interval "$((rounds + 4))" --no-profiler --no-trace \
      >> "${blog}" 2>&1 || rc=$?
  _burn_guard_stop "${gpu}" "${gpid}"
  return "${rc}"
}

_run_gate_with_bench() {
  local gpu="$1" yaml="$2" batch="$3" report_dir="$4" blog="$5"
  local gate_rc=0 bench_rc=0 gpid gate_pid bench_pid=0
  local confirm_dir="${report_dir}/confirm_gate"
  local bench_rounds="${GATE_BENCH_ROUNDS}"
  _kill_gpu_burn_quiet "${gpu}"
  rm -f "${report_dir}/gpu_util_gate.json"
  : > "${blog}"
  gpid="$(_burn_guard_start "${gpu}")"
  "${PY}" "${ROOT}/scripts/monitor_gpu_saturation_gate.py" \
    --gpu "${gpu}" --duration-sec "${GATE_DURATION_SEC}" --skip-sec "${GATE_SKIP_SEC}" \
    --min-util "${GATE_MIN_UTIL}" --interval-sec "${GATE_INTERVAL_SEC}" \
    --out-dir "${report_dir}" >> "${blog}" 2>&1 &
  gate_pid=$!
  (
    env CUDA_VISIBLE_DEVICES="${gpu}" \
      OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 \
      PYTHONUNBUFFERED=1 \
      PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}" \
      TPS_CROSS_REPLICA_SHOOT_BATCH="${batch}" \
      TPS_COMPILE_BATCH_PAD="${batch}" \
      TPS_COMPILE_BATCH_BUCKETS=4 \
      TPS_PHASE_TIMING=1 TPS_ASYNC_CHECKPOINT=1 \
      pixi run --frozen -e "${PIXI_ENV}" python scripts/bench_oneopes_round.py \
        --yaml "${yaml}" --rounds "${bench_rounds}" --warmup "${GATE_WARMUP}" --device cuda:0 \
        --report-dir "${confirm_dir}" --collect-replica0-interval 10 \
        --structure-dump-interval "$((bench_rounds + 4))" --no-profiler --no-trace \
        >> "${blog}" 2>&1
  ) &
  bench_pid=$!
  wait "${gate_pid}" || gate_rc=$?
  if [[ "${GATE_ONLY}" == "1" ]]; then
    _stop_gate_bench "${bench_pid}" "${confirm_dir}"
  else
    wait "${bench_pid}" || bench_rc=$?
  fi
  _burn_guard_stop "${gpu}" "${gpid}"
  if _log_oom "${blog}"; then
    rm -f "${report_dir}/gpu_util_gate.json"
    return 1
  fi
  if (( bench_rc != 0 )) && [[ "${GATE_ONLY}" != "1" ]]; then
    rm -f "${report_dir}/gpu_util_gate.json"
    return 1
  fi
  (( gate_rc == 0 ))
}

_record_pass() {
  local target="$1" report_dir="$2" batch="$3"
  PYTHONPATH="${ROOT}/scripts${PYTHONPATH:+:${PYTHONPATH}}" "${PY}" - \
    "${REPORT_ROOT}" "${target}" "${report_dir}" "${batch}" <<'PY'
import json, sys
from pathlib import Path

from confornet_shoot_batch_state import promote_target_certification

report_root = Path(sys.argv[1])
target = sys.argv[2]
report_dir = Path(sys.argv[3])
batch = int(sys.argv[4])
src = report_dir / "confirm_gate" / "summary.json"
row = {"shoot_batch": batch}
if src.is_file():
    row.update(json.loads(src.read_text(encoding="utf-8")))
    keep = {
        k: row[k]
        for k in (
            "shoot_batch",
            "wall_ms_per_round",
            "device_ms_per_round",
            "gpu_busy_fraction",
            "launch_gap_ms_per_round",
            "peak_alloc_gib",
            "peak_reserved_gib",
            "kernels_per_round",
        )
        if k in row
    }
    row = keep
row["shoot_batch"] = batch
(report_dir / "shoot_batch_sweep.json").write_text(
    json.dumps([row], indent=2) + "\n", encoding="utf-8"
)
promote_target_certification(report_root, target, batch, row)
PY
}

_run_cell() {
  trap - EXIT
  local target="$1" method="$2" gpu="$3"
  local yaml report_dir tlog key
  key="$(_cell_key "${target}" "${method}")"
  yaml="$(_yaml_for "${target}" "${method}")"
  report_dir="${REPORT_ROOT}/${target}/${method}"
  tlog="${LOG_ROOT}/${target}_${method}.log"
  mkdir -p "${report_dir}"

  if _state_py completed-targets --summary-csv "${SUMMARY_CSV}" | grep -qx "${key}"; then
    _log "skip ${key} (already passed)"
    return 0
  fi

  _log "=== ${key} GPU${gpu} ==="
  _state_py update-state --state "${STATE_JSON}" --target "${key}" --phase start

  local skip_args=() batch_line batch_list=() batch max_viable="" certified_batch=""
  if [[ "${FORCE_PROBE}" != "1" ]]; then
    certified_batch="$(_state_py certified-batch --target "${target}" \
      --report-root "${REPORT_ROOT}" --summary-csv "${SUMMARY_CSV}" 2>/dev/null || true)"
  fi
  if [[ -n "${certified_batch}" ]]; then
    max_viable="${certified_batch}"
    _log "${key} skip probe — target ${target} certified shoot_batch=${max_viable}"
  else
    if [[ -n "${SKIP_BATCHES}" ]]; then read -r -a _s <<< "${SKIP_BATCHES}"; skip_args=(--skip "${_s[@]}"); fi
    # shellcheck disable=SC2086
    batch_line="$(_state_py filter-batches --batches ${BATCHES} --log-root "${LOG_ROOT}" \
      --target "${target}" --method "${method}" ${skip_args[@]+"${skip_args[@]}"})"
    if [[ -z "${batch_line}" ]]; then
      _log "FAIL ${key}: no batches after OOM filter"
      _append_summary "${target}" "${method}" "" "" "" "" "false" "no batches"
      _start_gpu_burn "${gpu}"
      return 1
    fi
    read -r -a batch_list <<< "${batch_line}"

    for batch in "${batch_list[@]}"; do
      _log "${key} probe batch=${batch}"
      local probe_dir="${report_dir}/probe_$(printf '%04d' "${batch}")"
      local blog="${LOG_ROOT}/${target}_${method}_batch_${batch}.log"
      rm -rf "${probe_dir}"; mkdir -p "${probe_dir}"
      if _run_bench "${gpu}" "${yaml}" "${batch}" "${probe_dir}" "${blog}" "${PROBE_WARMUP}" "${PROBE_ROUNDS}" \
          && ! _log_oom "${blog}"; then
        max_viable="${batch}"
        _log "${key} max viable batch=${max_viable}"
        break
      fi
      _log "${key} probe batch=${batch} OOM/fail"
      cat "${blog}" >> "${tlog}" 2>/dev/null || true
    done
  fi

  if [[ -z "${max_viable}" ]]; then
    _log "FAIL ${key}: all batches OOM on probe"
    _append_summary "${target}" "${method}" "" "" "" "" "false" "all OOM"
    _start_gpu_burn "${gpu}"
    return 1
  fi

  batch="${max_viable}"
  local blog="${LOG_ROOT}/${target}_${method}_batch_${batch}.log"
  local gate_ok=0
  _log "${key} gate batch=${batch} duration=${GATE_DURATION_SEC}s (gate-only=${GATE_ONLY})"
  if _run_gate_with_bench "${gpu}" "${yaml}" "${batch}" "${report_dir}" "${blog}"; then
    gate_ok=1
  fi
  cat "${blog}" >> "${tlog}" 2>/dev/null || true

  if (( ! gate_ok )); then
    _log "FAIL ${key} batch=${batch} util gate or bench"
    _append_summary "${target}" "${method}" "${batch}" "" "" "" "false" "gate fail"
    _state_py update-state --state "${STATE_JSON}" --target "${key}" --phase done \
      --shoot-batch "${batch}" --result fail --notes "gate fail"
    _start_gpu_burn "${gpu}"
    return 1
  fi

  _record_pass "${target}" "${report_dir}" "${batch}"
  local peak="" busy="" wall=""
  if [[ -f "${report_dir}/confirm_gate/summary.json" ]]; then
    peak="$("${PY}" -c "import json;print(json.load(open('${report_dir}/confirm_gate/summary.json')).get('peak_alloc_gib',''))")"
    busy="$("${PY}" -c "import json;print(json.load(open('${report_dir}/confirm_gate/summary.json')).get('gpu_busy_fraction',''))")"
    wall="$("${PY}" -c "import json;print(json.load(open('${report_dir}/confirm_gate/summary.json')).get('wall_ms_per_round',''))")"
  fi
  _append_summary "${target}" "${method}" "${batch}" "${peak}" "${busy}" "${wall}" "true" "gate-only pass"
  _state_py update-state --state "${STATE_JSON}" --target "${key}" --phase done \
    --shoot-batch "${batch}" --result pass --notes "gate ok"
  _log "PASS ${key} shoot_batch=${batch} peak=${peak} busy=${busy}"
  _start_gpu_burn "${gpu}"
  return 0
}

_preflight() {
  local t m y q
  for t in "${TARGETS[@]}"; do
    q="${ROOT}/data/of3p_queries/confornets/${t}.json"
    [[ -f "${q}" ]] || { echo "missing query for ${t}" >&2; exit 1; }
    for m in ${ABLATION_METHODS}; do
      y="$(_yaml_for "${t}" "${m}")"
      [[ -f "${y}" ]] || { echo "missing yaml ${y}" >&2; exit 1; }
    done
  done
}

cleanup() {
  rm -f "${LOG_ROOT}"/burn_guard_gpu*.active
  touch "${BURN_PAUSE_FILE}" 2>/dev/null || true
  _start_gpu_burn 0; _start_gpu_burn 1
  rm -f "${BURN_PAUSE_FILE}" 2>/dev/null || true
  _log "campaign exit — burn restored"
}
trap cleanup EXIT

_preflight
exec 9>"${LOCK_FILE}"
if ! flock -n 9; then
  echo "ERROR: campaign already running (see ${LOG_ROOT}/campaign.pid)" >&2
  exit 1
fi
echo $$ > "${LOG_ROOT}/campaign.pid"
touch "${BURN_PAUSE_FILE}"
_kill_gpu_burn_quiet 0; _kill_gpu_burn_quiet 1
_log "autonomous campaign pid=$$ batches=${BATCHES} gate=${GATE_DURATION_SEC}s skip=${GATE_SKIP_SEC}s gate_only=${GATE_ONLY} methods=${ABLATION_METHODS}"

campaign_rc=0
_pending_cells() {
  local -a out=()
  local t m key
  for t in "${TARGETS[@]}"; do
    for m in ${ABLATION_METHODS}; do
      key="$(_cell_key "${t}" "${m}")"
      if _state_py completed-targets --summary-csv "${SUMMARY_CSV}" | grep -qx "${key}"; then
        continue
      fi
      out+=("${key}")
    done
  done
  ((${#out[@]})) && printf '%s\n' "${out[@]}"
}

mapfile -t CELLS < <(_pending_cells)
_log "pending cells=${#CELLS[@]}"
for ((ci = 0; ci < ${#CELLS[@]}; ci += 2)); do
  c0="${CELLS[ci]}"
  c1="${CELLS[ci + 1]:-}"
  t0="${c0%%:*}"; m0="${c0#*:}"
  _log "pair ${c0} + ${c1:-idle}"
  ar=0 br=0
  _run_cell "${t0}" "${m0}" 0 & ap=$!
  if [[ -n "${c1}" ]]; then
    t1="${c1%%:*}"; m1="${c1#*:}"
    _run_cell "${t1}" "${m1}" 1 & bp=$!
    wait "${ap}" || ar=$?
    wait "${bp}" || br=$?
  else
    wait "${ap}" || ar=$?
  fi
  (( ar != 0 || br != 0 )) && campaign_rc=1
done

_log "done → ${SUMMARY_CSV}"
(( campaign_rc == 0 )) || exit 1

#!/usr/bin/env bash
# Poll dense class-ladder cells and run MBAR QC at 100-round marks.
# Never scancels, never kills gpu_burn.py / monitor_gpu_burn.sh,
# never writes logs/gpu_burn/PAUSE.
#
# Usage:
#   bash scripts/monitor_class_ladder_dense.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${CLASS_LADDER_ROOT:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
cd "${ROOT}"

PIXI="${PIXI:-/scratch/mh7373/.pixi/bin/pixi}"
POLL_SEC="${POLL_SEC:-60}"
MILESTONES="${MILESTONES:-100 200 300 400}"
REPORT_ROOT="${REPORT_ROOT:-${ROOT}/logs/class_ladder_dense/milestones}"
mkdir -p "${REPORT_ROOT}"
if [[ -z "${MONITOR_LOG_STARTED:-}" ]]; then
  export MONITOR_LOG_STARTED=1
  exec > >(tee -a "${REPORT_ROOT}/monitor.log") 2>&1
fi

declare -A RUN_DIR=(
  [mek1]="${ROOT}/outputs/class_ladder_dense/mek1"
  [cryptic]="${ROOT}/outputs/class_ladder_dense/cryptic_rmsd_rg"
)
declare -A LOG=(
  [mek1]="${ROOT}/logs/class_ladder_dense/mek1/study.log"
  [cryptic]="${ROOT}/logs/class_ladder_dense/cryptic_rmsd_rg/study.log"
)
declare -A PID_FILE=(
  [mek1]="${ROOT}/logs/class_ladder_dense/mek1/study.pid"
  [cryptic]="${ROOT}/logs/class_ladder_dense/cryptic_rmsd_rg/study.pid"
)

_latest_round() {
  local log="$1"
  [[ -f "${log}" ]] || { echo 0; return; }
  awk '
    match($0, /MC round ([0-9]+) /, a) { r=a[1] }
    END { print r+0 }
  ' "${log}"
}

_newest_dump_step() {
  local run="$1"
  local best=0
  local dump name step
  shopt -s nullglob
  for dump in "${run}"/checkpoints/step_*/all_replicas_cv_dump.json; do
    name="$(basename "$(dirname "${dump}")")"
    step="${name#step_}"
    step="${step%%-*}"
    step=$((10#${step}))
    if (( step > best )); then
      best="${step}"
    fi
  done
  echo "${best}"
}

_stamp() { date -Is; }

_burn_pids() {
  pgrep -f 'python scripts/gpu_burn.py --device' || true
}

echo "[$(_stamp)] dense MBAR monitor start milestones=${MILESTONES} poll=${POLL_SEC}s"
burn="$(_burn_pids)"
if [[ -z "${burn}" ]]; then
  echo "WARN: gpu_burn.py not found"
else
  echo "gpu_burn pids: ${burn}"
fi

while true; do
  alive=0
  status_ts="$(_stamp)"
  {
    echo "{"
    echo "  \"ts\": \"${status_ts}\","
    echo "  \"gpu_burn_pids\": [$(echo "${burn:-}" | awk 'NF{printf sep $1; sep=","}')],"
    echo "  \"systems\": {"
  } > "${REPORT_ROOT}/status.json.tmp"
  first=1
  for system in mek1 cryptic; do
    pid_file="${PID_FILE[${system}]}"
    pid=""
    [[ -f "${pid_file}" ]] && pid="$(tr -d '[:space:]' < "${pid_file}")"
    running=0
    if [[ -n "${pid}" ]] && kill -0 "${pid}" 2>/dev/null; then
      running=1
      alive=$((alive + 1))
    fi
    round="$(_latest_round "${LOG[${system}]}")"
    dump_step="$(_newest_dump_step "${RUN_DIR[${system}]}")"
    done_miles=""
    for mile in ${MILESTONES}; do
      marker="${REPORT_ROOT}/${system}_r${mile}.json"
      if [[ -f "${marker}" ]]; then
        done_miles="${done_miles} ${mile}"
        continue
      fi
      if (( round < mile )); then
        continue
      fi
      if (( dump_step < mile )); then
        echo "[$(_stamp)] ${system} r${round} reached ${mile} but dump_step=${dump_step}; waiting"
        continue
      fi
      echo "[$(_stamp)] ANALYZE ${system} milestone=${mile} latest_round=${round} dump_step=${dump_step}"
      if "${PIXI}" run --frozen -e default python "${SCRIPT_DIR}/analyze_class_ladder_window.py" \
        "${RUN_DIR[${system}]}" \
        --system "${system}" \
        --log "${LOG[${system}]}" \
        --out "${marker}"; then
        echo "[$(_stamp)] ${system} r${mile} WITHIN_EXPECTATION"
      else
        echo "[$(_stamp)] ${system} r${mile} NEEDS_REVIEW (see ${marker})"
      fi
      done_miles="${done_miles} ${mile}"
    done
    if (( first == 0 )); then
      echo "    ," >> "${REPORT_ROOT}/status.json.tmp"
    fi
    first=0
    occ_r0="null"
    occ_all="null"
    latest_qc=""
    for mile in ${MILESTONES}; do
      marker="${REPORT_ROOT}/${system}_r${mile}.json"
      if [[ -f "${marker}" ]]; then
        latest_qc="${marker}"
      fi
    done
    if [[ -n "${latest_qc}" ]]; then
      occ_pair="$("${PIXI}" run --frozen -e default python -c \
        'import json,sys; d=json.load(open(sys.argv[1], encoding="utf-8"));
r=d.get("r0_occupancy"); a=d.get("all_rung_occupancy");
print("null" if r is None else r, "null" if a is None else a)' \
        "${latest_qc}")"
      occ_r0="${occ_pair%% *}"
      occ_all="${occ_pair#* }"
    fi
    printf '    "%s": {"round": %s, "alive": %s, "pid": "%s", "dump_step": %s, "milestones_done": "%s", "r0_occupancy": %s, "all_rung_occupancy": %s}\n' \
      "${system}" "${round}" "$([[ ${running} -eq 1 ]] && echo true || echo false)" \
      "${pid}" "${dump_step}" "${done_miles# }" "${occ_r0}" "${occ_all}" >> "${REPORT_ROOT}/status.json.tmp"
  done
  {
    echo "  }"
    echo "}"
  } >> "${REPORT_ROOT}/status.json.tmp"
  mv "${REPORT_ROOT}/status.json.tmp" "${REPORT_ROOT}/status.json"
  burn="$(_burn_pids)"
  if (( alive == 0 )); then
    echo "[$(_stamp)] both dense PIDs gone; final pass then exit"
    break
  fi
  sleep "${POLL_SEC}"
done

echo "[$(_stamp)] monitor done"
burn="$(_burn_pids)"
if [[ -z "${burn}" ]]; then
  echo "WARN: gpu_burn.py not found at exit"
else
  echo "gpu_burn pids still: ${burn}"
fi

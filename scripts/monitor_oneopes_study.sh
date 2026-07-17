#!/usr/bin/env bash
# Monitor a OneOPES study log for early failures (smoke / first-hour watch).
#
# Usage:
#   bash scripts/monitor_oneopes_study.sh logs/oneopes/chignolin_explore_cuda1
#   bash scripts/monitor_oneopes_study.sh logs/oneopes/trypsin_explore_cuda0 600
#
# Args:
#   $1  LOG_DIR (contains study.log and study.pid)
#   $2  MAX_SECONDS (default 600 = 10 min)
#
# Exit codes:
#   0  pass (rounds advanced, no fatal errors)
#   1  fatal pattern in log
#   2  process died or log missing
set -euo pipefail

LOG_DIR="${1:?LOG_DIR required}"
MAX_SECONDS="${2:-600}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"

if [[ ! -f "${LOG_FILE}" ]]; then
  echo "ERROR: missing ${LOG_FILE}" >&2
  exit 2
fi

PID=""
if [[ -f "${PID_FILE}" ]]; then
  PID="$(cat "${PID_FILE}")"
fi

echo "Monitoring ${LOG_FILE} for up to ${MAX_SECONDS}s (pid=${PID:-unknown})"

FATAL_RE='ERROR:|Traceback|CheckpointError|ValueError|SystemExit|CUDA error|OutOfMemory'
START_TS=$(date +%s)
LAST_ROUND=""
LAST_LINE_COUNT=0

while true; do
  NOW=$(date +%s)
  ELAPSED=$((NOW - START_TS))
  if (( ELAPSED >= MAX_SECONDS )); then
    echo "TIMEOUT after ${MAX_SECONDS}s"
    break
  fi

  if [[ -n "${PID}" ]] && ! kill -0 "${PID}" 2>/dev/null; then
    echo "FAIL: process ${PID} exited"
    tail -30 "${LOG_FILE}" || true
    exit 2
  fi

  if rg -n "${FATAL_RE}" "${LOG_FILE}" >/tmp/oneopes_fatal.txt 2>/dev/null; then
    echo "FAIL: fatal pattern in log:"
    cat /tmp/oneopes_fatal.txt
    exit 1
  fi

  LINE_COUNT=$(wc -l < "${LOG_FILE}" | tr -d ' ')
  ROUND_LINE=$(rg "OneOPES MC round [0-9]+ done" "${LOG_FILE}" 2>/dev/null | tail -1 || true)
  if [[ -n "${ROUND_LINE}" ]]; then
    LAST_ROUND="${ROUND_LINE}"
  fi

  if (( LINE_COUNT != LAST_LINE_COUNT )) || [[ -n "${ROUND_LINE}" ]]; then
    echo "[${ELAPSED}s] lines=${LINE_COUNT}  ${LAST_ROUND:-waiting for first round...}"
    LAST_LINE_COUNT=${LINE_COUNT}
  fi

  sleep 15
done

if [[ -z "${LAST_ROUND}" ]]; then
  echo "FAIL: no MC rounds completed in ${MAX_SECONDS}s"
  tail -40 "${LOG_FILE}" || true
  exit 2
fi

echo "PASS: ${LAST_ROUND}"
rg "n_shoot_accepted|n_kernels|ε-saturation|Thermal tempering|CV-tempering" "${LOG_FILE}" 2>/dev/null | tail -5 || true
exit 0

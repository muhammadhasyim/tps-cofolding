#!/usr/bin/env bash
# Run monitor_ablation_watch.sh every 15 minutes until MONITOR_END (default 08:30 local).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
INTERVAL_SEC="${MONITOR_INTERVAL_SEC:-900}"
END_EPOCH="${MONITOR_END_EPOCH:-$(date -d '2026-09-21 08:30:00' +%s 2>/dev/null || date -d 'today 08:30' +%s)}"
LOG="${ROOT}/logs/slurm/ablation_watch_loop.log"

export AUTO_RESUBMIT="${AUTO_RESUBMIT:-1}"
export MONITOR_END_EPOCH="${END_EPOCH}"

echo "$(date -Iseconds) loop start interval=${INTERVAL_SEC}s end_epoch=${END_EPOCH}" >>"${LOG}"

while [[ "$(date +%s)" -lt "${END_EPOCH}" ]]; do
  bash "${ROOT}/scripts/monitor_ablation_watch.sh" || true
  now="$(date +%s)"
  remaining=$(( END_EPOCH - now ))
  if (( remaining <= 0 )); then
    break
  fi
  sleep_for="${INTERVAL_SEC}"
  if (( remaining < sleep_for )); then
    sleep_for="${remaining}"
  fi
  sleep "${sleep_for}"
done

echo "$(date -Iseconds) loop finished" >>"${LOG}"

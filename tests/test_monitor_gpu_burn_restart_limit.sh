#!/usr/bin/env bash
# Regression: healthy ensure ticks must NOT consume the hourly restart budget.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TMP="$(mktemp -d)"
trap 'rm -rf "${TMP}"' EXIT

STATE_FILE="${TMP}/monitor_state.json"
MON_LOG="${TMP}/monitor.log"
MAX_RESTARTS_PER_HOUR=5
LOW_UTIL_THRESHOLD=50
LOW_UTIL_STREAK=3
GPU_BURN_TARGET_UTIL=100
GPU_BURN_MAX_VRAM_MB=0
: > "${MON_LOG}"

state_get() {
  local gpu="$1" field="$2"
  python3 - "${STATE_FILE}" "${gpu}" "${field}" <<'PY'
import json, sys
path, gpu, field = sys.argv[1:4]
try:
    with open(path) as f:
        data = json.load(f)
except FileNotFoundError:
    print("")
    raise SystemExit(0)
print(data.get("gpus", {}).get(gpu, {}).get(field, ""))
PY
}

state_set() {
  local gpu="$1" field="$2" value="$3"
  python3 - "${STATE_FILE}" "${gpu}" "${field}" "${value}" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path
path, gpu, field, value = sys.argv[1:5]
p = Path(path)
data = json.loads(p.read_text()) if p.is_file() else {}
entry = data.setdefault("gpus", {}).setdefault(gpu, {})
entry[field] = value
entry["updated_utc"] = datetime.now(timezone.utc).isoformat()
p.write_text(json.dumps(data, indent=2) + "\n")
PY
}

restart_count_for_hour() {
  local gpu="$1" hour_key count last_hour
  hour_key="$(date -u '+%Y%m%d%H')"
  last_hour="$(state_get "${gpu}" "restart_hour")"
  count="$(state_get "${gpu}" "restart_count_hour")"
  [[ -z "${count}" ]] && count=0
  if [[ "${last_hour}" != "${hour_key}" ]]; then
    count=0
  fi
  printf '%s' "${count}"
}

restart_limit_reached() {
  local gpu="$1" count
  count="$(restart_count_for_hour "${gpu}")"
  (( count >= MAX_RESTARTS_PER_HOUR ))
}

record_restart_attempt() {
  local gpu="$1" now hour_key count
  now="$(date -u '+%Y-%m-%dT%H:%M:%SZ')"
  hour_key="$(date -u '+%Y%m%d%H')"
  count="$(restart_count_for_hour "${gpu}")"
  count=$((count + 1))
  state_set "${gpu}" "restart_hour" "${hour_key}"
  state_set "${gpu}" "restart_count_hour" "${count}"
  state_set "${gpu}" "last_restart_utc" "${now}"
}

START_CALLS=0
gpu_burn_find_pid() { echo "12345"; }
gpu_burn_cmdline_ok() { return 0; }
gpu_burn_query_util() { echo "74"; }
gpu_burn_stop_device() { :; }
gpu_burn_start_device() { START_CALLS=$((START_CALLS + 1)); echo "999${START_CALLS}"; }

ensure_gpu_burn() {
  local gpu="$1" reason="$2" pid util streak

  pid="$(gpu_burn_find_pid "${gpu}" 2>/dev/null || true)"
  if [[ -n "${pid}" ]] && gpu_burn_cmdline_ok "${pid}" "${gpu}"; then
    util="$(gpu_burn_query_util "${gpu}")"
    streak="$(state_get "${gpu}" "low_util_streak")"
    [[ -z "${streak}" ]] && streak=0
    if [[ -n "${util}" ]] && (( $(printf '%.0f' "${util}") < LOW_UTIL_THRESHOLD )); then
      streak=$((streak + 1))
    else
      streak=0
    fi
    state_set "${gpu}" "low_util_streak" "${streak}"
    state_set "${gpu}" "status" "active"
    state_set "${gpu}" "pid" "${pid}"
    if (( streak >= LOW_UTIL_STREAK )); then
      gpu_burn_stop_device "${gpu}"
      state_set "${gpu}" "low_util_streak" "0"
    else
      return 0
    fi
  else
    :
  fi

  if restart_limit_reached "${gpu}"; then
    state_set "${gpu}" "status" "blocked"
    return 1
  fi
  record_restart_attempt "${gpu}"
  pid="$(gpu_burn_start_device "${gpu}" "monitor" || true)"
  [[ -n "${pid}" ]] || return 1
  state_set "${gpu}" "status" "restarted"
  return 0
}

for _ in $(seq 1 8); do
  ensure_gpu_burn 0 watchdog
done
count="$(restart_count_for_hour 0)"
status="$(state_get 0 status)"
if [[ "${count}" != "0" ]]; then
  echo "FAIL: healthy ticks consumed restart budget (count=${count})" >&2
  exit 1
fi
if [[ "${status}" != "active" ]]; then
  echo "FAIL: expected status=active got ${status}" >&2
  exit 1
fi
if [[ "${START_CALLS}" != "0" ]]; then
  echo "FAIL: healthy ticks should not start burn (starts=${START_CALLS})" >&2
  exit 1
fi

gpu_burn_find_pid() { echo ""; }
for i in $(seq 1 5); do
  ensure_gpu_burn 0 watchdog || {
    echo "FAIL: start ${i} should succeed" >&2
    exit 1
  }
done
count="$(restart_count_for_hour 0)"
if [[ "${count}" != "5" ]]; then
  echo "FAIL: expected 5 recorded restarts, got ${count}" >&2
  exit 1
fi
if ensure_gpu_burn 0 watchdog; then
  echo "FAIL: 6th start should be blocked" >&2
  exit 1
fi
if [[ "$(state_get 0 status)" != "blocked" ]]; then
  echo "FAIL: expected blocked status" >&2
  exit 1
fi

echo "PASS: restart budget only counts real start/restart attempts"

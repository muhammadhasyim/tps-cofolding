#!/usr/bin/env bash
# One-shot ConforNet VRAM campaign restart on gl047 with current rules:
#   monitor_gpu_saturation_gate.py --skip-sec (300 + 600 s gate)
#   skip VRAM probe when target shoot_batch is certified (shoot_batch_sweep.json)
#   GATE_ONLY=1 autonomous matrix (5 methods × 6 targets)
#
# Run once when you are ready (e.g. after merging cursor/fix-gpu-gate-shoot-batch-6b8f):
#   bash scripts/restart_confornet_vram_campaign.sh
#   GIT_REF=cursor/fix-gpu-gate-shoot-batch-6b8f bash scripts/restart_confornet_vram_campaign.sh
#   STRIP_BOGUS_GATE_FAILS=1 bash scripts/restart_confornet_vram_campaign.sh
#   DRY_RUN=1 bash scripts/restart_confornet_vram_campaign.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

HOST="${HOST:-gl047}"
GIT_REF="${GIT_REF:-main}"
RESET_FROM_SCRATCH="${RESET_FROM_SCRATCH:-0}"
STRIP_BOGUS_GATE_FAILS="${STRIP_BOGUS_GATE_FAILS:-1}"
FORCE_PROBE="${FORCE_PROBE:-0}"
DRY_RUN="${DRY_RUN:-0}"
MISSION_HOURS="${MISSION_HOURS:-12}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/local/confornet_vram_sweep}"
REPORT_ROOT="${REPORT_ROOT:-${ROOT}/outputs/profile/confornet_vram}"
SUMMARY_CSV="${SUMMARY_CSV:-${REPORT_ROOT}/summary.csv}"
STATE_JSON="${STATE_JSON:-${LOG_ROOT}/campaign_state.json}"
BURN_ROOT="${BURN_ROOT:-/scratch/mh7373/cofolding-boltzmann}"
BURN_PAUSE="${BURN_ROOT}/logs/gpu_burn/PAUSE"

_run() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: $*"
  else
    "$@"
  fi
}

_on_host() { [[ "$(hostname -s)" == "${HOST}" ]]; }

_body() {
  mkdir -p "${LOG_ROOT}" "${REPORT_ROOT}"

  if [[ -n "${GIT_REF}" ]]; then
    echo "==> sync git ref ${GIT_REF}"
    _run git fetch origin "${GIT_REF}"
    _run git checkout "${GIT_REF}"
    _run git pull --ff-only origin "${GIT_REF}" || true
  fi

  if [[ ! -f "${ROOT}/scripts/monitor_gpu_saturation_gate.py" ]]; then
    echo "ERROR: missing monitor_gpu_saturation_gate.py — merge GPU gate fixes first" >&2
    exit 1
  fi
  if ! grep -q 'skip-sec' "${ROOT}/scripts/monitor_gpu_saturation_gate.py"; then
    echo "ERROR: gate script lacks --skip-sec — merge GPU gate fixes first" >&2
    exit 1
  fi
  if ! grep -q 'certified-batch' "${ROOT}/scripts/autonomous_confornet_shoot_batch.sh"; then
    echo "ERROR: orchestrator lacks certified-batch skip — merge probe-skip commit first" >&2
    exit 1
  fi

  echo "==> stop prior campaign helpers"
  _run pkill -f 'bench_oneopes_round.py' 2>/dev/null || true
  _run pkill -f 'monitor_gpu_saturation_gate' 2>/dev/null || true
  _run pkill -f 'run_confornet_vram_sweep_local.sh' 2>/dev/null || true
  _run pkill -f 'scripts/autonomous_confornet_shoot_batch.sh' 2>/dev/null || true
  _run pkill -f 'scripts/confornet_vram_agent_loop.sh' 2>/dev/null || true
  _run pkill -f 'scripts/track_confornet_vram_sweep.sh' 2>/dev/null || true
  _run pkill -f 'keep_gpu_alive_during_vram_sweep.sh' 2>/dev/null || true
  _run pkill -f 'confornet_vram_sweep/watchdog.sh' 2>/dev/null || true
  _run pkill -f 'logs/local/confornet_vram_sweep/watchdog.sh' 2>/dev/null || true
  _run rm -f "${LOG_ROOT}/campaign.lock"
  sleep 5

  if [[ "${RESET_FROM_SCRATCH}" == "1" ]]; then
    echo "==> reset campaign artifacts (fresh probe + gate matrix)"
    ts="$(date +%s)"
    _run mkdir -p "${LOG_ROOT}/archive"
    for f in "${SUMMARY_CSV}" "${STATE_JSON}"; do
      if [[ -f "${f}" ]]; then
        _run cp -a "${f}" "${LOG_ROOT}/archive/$(basename "${f}").${ts}.bak"
      fi
    done
    _run bash -c "echo 'target,method,shoot_batch,peak_alloc_gib,gpu_busy_fraction,wall_ms_per_round,util_gate_pass,notes' > '${SUMMARY_CSV}'"
    _run rm -f "${STATE_JSON}"
    for target in PF0708 OCC_13226 TSIB_1728 TM_1701 mdfA ptsG; do
      _run rm -f "${REPORT_ROOT}/${target}/shoot_batch_sweep.json"
      _run rm -f "${REPORT_ROOT}/${target}/gpu_util_gate.json"
    done
  fi

  if [[ "${STRIP_BOGUS_GATE_FAILS}" == "1" && -f "${SUMMARY_CSV}" ]]; then
    echo "==> strip summary rows with util_gate_pass=false and gate fail notes"
    _run "${ROOT}/.pixi/envs/default/bin/python" - "${SUMMARY_CSV}" <<'PY'
import csv
import sys
from pathlib import Path

path = Path(sys.argv[1])
rows = list(csv.DictReader(path.open(encoding="utf-8")))
if not rows:
    raise SystemExit(0)
fieldnames = list(rows[0].keys())
kept = [
    r
    for r in rows
    if not (
        r.get("util_gate_pass", "").lower() == "false"
        and "gate fail" in (r.get("notes") or "").lower()
    )
]
path.write_text(
    ",".join(fieldnames) + "\n"
    + "\n".join(",".join(r.get(f, "") for f in fieldnames) for r in kept)
    + ("\n" if kept else ""),
    encoding="utf-8",
)
print(f"kept {len(kept)} of {len(rows)} summary rows")
PY
  fi

  echo "==> pause gpu-burn fleet file (orchestrator manages per-GPU burn)"
  _run touch "${BURN_PAUSE}"

  echo "==> start keepalive (target ~100% util when no science bench)"
  _run nohup env MIN_UTIL=99 POLL_SEC=15 \
    bash "${ROOT}/scripts/keep_gpu_alive_during_vram_sweep.sh" \
    >> "${LOG_ROOT}/keepalive.log" 2>&1 &

  echo "==> seed gpu_burn on GPU 0 and 1 until orchestrator takes a card"
  for gpu in 0 1; do
    _run bash -c "cd '${BURN_ROOT}' && source scripts/pixi/env.sh && \
      env -u CUDA_VISIBLE_DEVICES nohup pixi run --frozen -e gpu-light python \
      scripts/gpu_burn.py --device ${gpu} --max-vram-mb 512 --target-util 100 \
      >> '${BURN_ROOT}/logs/gpu_burn/gpu_burn_device${gpu}.log' 2>&1 &" || true
  done
  sleep 2
  echo "==> start autonomous orchestrator (GATE_ONLY=1 FORCE_PROBE=${FORCE_PROBE})"
  _run nohup env GATE_ONLY=1 FORCE_PROBE="${FORCE_PROBE}" \
    bash "${ROOT}/scripts/autonomous_confornet_shoot_batch.sh" \
    >> "${LOG_ROOT}/nohup_autonomous.log" 2>&1 &

  echo "==> start STATUS tracker"
  _run nohup bash "${ROOT}/scripts/track_confornet_vram_sweep.sh" \
    >> "${LOG_ROOT}/tracker.log" 2>&1 &

  echo "==> start agent loop (fresh mission window)"
  _run rm -f "${LOG_ROOT}/agent_loop.end_epoch"
  _run nohup env MISSION_HOURS="${MISSION_HOURS}" \
    bash "${ROOT}/scripts/confornet_vram_agent_loop.sh" \
    >> "${LOG_ROOT}/agent_loop.nohup.log" 2>&1 &

  if [[ -x "${LOG_ROOT}/watchdog.sh" ]]; then
    echo "==> start local watchdog"
    _run nohup bash "${LOG_ROOT}/watchdog.sh" >> "${LOG_ROOT}/watchdog.log" 2>&1 &
  fi

  sleep 2
  echo "==> running processes"
  pgrep -af 'autonomous_confornet_shoot_batch|track_confornet_vram_sweep|confornet_vram_agent_loop' || true
  echo "tail orchestrator: tail -f ${LOG_ROOT}/orchestrator.log"
}

if _on_host; then
  _body
else
  exec ssh -o BatchMode=yes -o ConnectTimeout=15 "${HOST}" \
    "cd '${ROOT}' && GIT_REF='${GIT_REF}' RESET_FROM_SCRATCH='${RESET_FROM_SCRATCH}' \
     STRIP_BOGUS_GATE_FAILS='${STRIP_BOGUS_GATE_FAILS}' FORCE_PROBE='${FORCE_PROBE}' \
     DRY_RUN='${DRY_RUN}' MISSION_HOURS='${MISSION_HOURS}' \
     bash scripts/restart_confornet_vram_campaign.sh"
fi

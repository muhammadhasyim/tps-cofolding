#!/usr/bin/env bash
# Emit AGENT_LOOP_TICK_confornet_vram so the Cursor agent wakes on a fixed interval.
# Stops automatically after MISSION_END (default: 6h from start).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/local/confornet_vram_sweep}"
INTERVAL_SEC="${INTERVAL_SEC:-240}"
MISSION_HOURS="${MISSION_HOURS:-6}"

mkdir -p "${LOG_ROOT}"
END_FILE="${LOG_ROOT}/agent_loop.end_epoch"
if [[ ! -f "${END_FILE}" ]]; then
  date -d "+${MISSION_HOURS} hours" +%s > "${END_FILE}"
fi
MISSION_END_EPOCH="$(tr -d ' \n' < "${END_FILE}")"

PROMPT='ConforNet VRAM auto-scientist tick on gl047. Mission ends at epoch '"${MISSION_END_EPOCH}"' (see logs/local/confornet_vram_sweep/agent_loop.end_epoch).

YOU must act, not only read:
1) Read logs/local/confornet_vram_sweep/STATUS.md, STATUS.json, tail orchestrator.log and outputs/profile/confornet_vram/summary.csv.
2) nvidia-smi + pgrep for run_confornet_vram_sweep_local.sh, autonomous_confornet_shoot_batch.sh, bench_oneopes_round.py, monitor_gpu_saturation_gate.py, track_confornet_vram_sweep.sh, watchdog.sh.
3) If track_confornet_vram_sweep.sh or logs/local/confornet_vram_sweep/watchdog.sh not running while campaign incomplete: restart them from repo root.
4) If orchestrator dead and pending ablation cells remain in summary.csv: relaunch bash scripts/autonomous_confornet_shoot_batch.sh (GATE_ONLY=1; 600s gate then kill bench and move on). Never let science GPUs sit idle >3 min — restart bench/gate or gpu_burn immediately.
5) If GPU util <75% on a science GPU for >3 min without bench/gate: investigate and relaunch; idle GPUs risk node shutdown.
6) Goal per (target × ablation method): max shoot_batch that passes 600s util gate at ~100% GPU; gate-only — no multi-hour confirm benches. Skip the VRAM probe ladder when outputs/profile/confornet_vram/<target>/shoot_batch_sweep.json exists or any summary row for that target has util_gate_pass=true (FORCE_PROBE=1 to override).
7) Append one timestamped line to the current agent store mission log (ConforNet VRAM 6h mission).
8) Reply briefly: wave, active batches, util, fixes applied this tick.

If all 6 targets passed util_gate_pass=true OR mission end epoch passed OR host unreachable: stop scripts/confornet_vram_agent_loop.sh (kill PID in logs/local/confornet_vram_sweep/agent_loop.pid) and summarize.'

echo $$ > "${LOG_ROOT}/agent_loop.pid"
echo "$(date -Is) agent_loop start pid=$$ interval=${INTERVAL_SEC}s end_epoch=${MISSION_END_EPOCH}" >> "${LOG_ROOT}/agent_loop.log"

while true; now="$(date +%s)"; [[ "${now}" -lt "${MISSION_END_EPOCH}" ]] || break; do
  sleep "${INTERVAL_SEC}"
  now="$(date +%s)"
  [[ "${now}" -lt "${MISSION_END_EPOCH}" ]] || break
  printf 'AGENT_LOOP_TICK_confornet_vram %s\n' "$(python3 -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1]}))' "${PROMPT}")"
done

echo "$(date -Is) agent_loop finished (mission end epoch ${MISSION_END_EPOCH})" >> "${LOG_ROOT}/agent_loop.log"
printf 'AGENT_LOOP_TICK_confornet_vram %s\n' "$(python3 -c 'import json,sys; print(json.dumps({"prompt": "ConforNet VRAM mission window ended or loop stopped. Read summary.csv and STATUS.md, give final report, confirm agent_loop.pid process exited."}))')"

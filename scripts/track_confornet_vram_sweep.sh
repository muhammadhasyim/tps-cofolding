#!/usr/bin/env bash
# Poll ConforNet VRAM sweep progress; write STATUS.json + STATUS.md for agent/human monitoring.
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/local/confornet_vram_sweep}"
REPORT_ROOT="${REPORT_ROOT:-${ROOT}/outputs/profile/confornet_vram}"
STATUS_JSON="${LOG_ROOT}/STATUS.json"
STATUS_MD="${LOG_ROOT}/STATUS.md"
POLL_SEC="${POLL_SEC:-60}"
BATCH_LADDER=(8 16 32 64 74 96 128 148 176 192)
TARGETS=(PF0708 OCC_13226 TSIB_1728 TM_1701 mdfA ptsG)
WAVES=("PF0708:OCC_13226:0:1" "TSIB_1728:TM_1701:0:1" "mdfA:ptsG:0:1")

mkdir -p "${LOG_ROOT}"

_running() {
  pgrep -f 'run_confornet_vram_sweep_local.sh' >/dev/null 2>&1 \
    || pgrep -f 'autonomous_confornet_shoot_batch.sh' >/dev/null 2>&1 \
    || pgrep -f 'sweep_of3p_shoot_batch.py sweep' >/dev/null 2>&1 \
    || pgrep -f 'bench_oneopes_round.py' >/dev/null 2>&1 \
    || pgrep -f 'monitor_gpu_saturation_gate' >/dev/null 2>&1
}

_gpu_util() {
  nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv,noheader 2>/dev/null \
    | awk -F', ' '{gsub(/ /,"",$2); gsub(/%/,"",$2); gsub(/ MiB/,"",$3); printf "gpu%s=%s%% vram=%sMiB ", $1, $2, $3}' ORS=''
}

_burn_pids() {
  pgrep -af gpu_burn.py 2>/dev/null | wc -l | tr -d ' '
}

_target_state() {
  local target="$1"
  local log="${LOG_ROOT}/${target}.log"
  local sweep_json="${REPORT_ROOT}/${target}/shoot_batch_sweep.json"
  local completed=0
  local current_batch=""
  local rows_json="[]"

  if [[ -f "${sweep_json}" ]]; then
    rows_json="$("${ROOT}/.pixi/envs/default/bin/python" - "${sweep_json}" <<'PY' 2>/dev/null || echo '[]'
import json, sys
rows = json.load(open(sys.argv[1], encoding="utf-8"))
print(json.dumps(rows))
PY
)"
    completed="$(echo "${rows_json}" | "${ROOT}/.pixi/envs/default/bin/python" -c 'import json,sys; print(len(json.load(sys.stdin)))' 2>/dev/null || echo 0)"
  fi

  if [[ -f "${log}" ]]; then
    current_batch="$(grep -o 'batch_pad=[0-9]*' "${log}" | tail -1 | cut -d= -f2 || true)"
  fi

  local phase="pending"
  if pgrep -af "sweep_of3p_shoot_batch.py sweep" 2>/dev/null | grep -q "confornets_${target}_"; then
    phase="sweep"
  elif pgrep -af "bench_oneopes_round.py" 2>/dev/null | grep -q "confornets_${target}_"; then
    phase="confirm_gate"
  elif [[ -f "${REPORT_ROOT}/${target}/gpu_util_gate.json" ]]; then
    phase="done"
  elif (( completed >= ${#BATCH_LADDER[@]} )); then
    phase="sweep_done"
  fi

  echo "${target}|${phase}|${completed}|${current_batch}|${rows_json}"
}

_wave_for_target() {
  local t="$1"
  case "${t}" in
    PF0708|OCC_13226) echo 1 ;;
    TSIB_1728|TM_1701) echo 2 ;;
    mdfA|ptsG) echo 3 ;;
    *) echo 0 ;;
  esac
}

_write_status() {
  local ts util burn_count orchestrator_pid
  ts="$(date -Is)"
  util="$(_gpu_util)"
  burn_count="$(_burn_pids)"
  orchestrator_pid="$(pgrep -f 'autonomous_confornet_shoot_batch.sh' | head -1 || true)"
  if [[ -z "${orchestrator_pid}" ]]; then
    orchestrator_pid="$(pgrep -f 'run_confornet_vram_sweep_local.sh' | head -1 || true)"
  fi

  "${ROOT}/.pixi/envs/default/bin/python" - "${STATUS_JSON}" "${STATUS_MD}" "${ts}" "${util}" "${burn_count}" "${orchestrator_pid}" \
    "${#BATCH_LADDER[@]}" "${LOG_ROOT}" "${REPORT_ROOT}" "${TARGETS[@]}" <<'PY'
import json
import re
import subprocess
import sys
from pathlib import Path

status_json = Path(sys.argv[1])
status_md = Path(sys.argv[2])
ts = sys.argv[3]
util = sys.argv[4]
burn_count = int(sys.argv[5] or 0)
orchestrator_pid = sys.argv[6] or None
n_batches = int(sys.argv[7])
log_root = Path(sys.argv[8])
report_root = Path(sys.argv[9])
targets = sys.argv[10:]

ladder = [148, 128, 96, 74, 64, 32]
wave_map = {
    "PF0708": 1, "OCC_13226": 1,
    "TSIB_1728": 2, "TM_1701": 2,
    "mdfA": 3, "ptsG": 3,
}

def pgrep(pattern: str) -> list[str]:
    out = subprocess.run(
        ["pgrep", "-af", pattern],
        capture_output=True, text=True, check=False,
    )
    return [ln for ln in out.stdout.splitlines() if ln.strip()]

def target_state(name: str) -> dict:
    log = log_root / f"{name}.log"
    sweep_json = report_root / name / "shoot_batch_sweep.json"
    rows = []
    if sweep_json.is_file():
        rows = json.loads(sweep_json.read_text(encoding="utf-8"))
    current_batch = None
    if log.is_file():
        pads = re.findall(r"batch_pad=(\d+)", log.read_text(encoding="utf-8", errors="replace"))
        if pads:
            current_batch = int(pads[-1])
    phase = "pending"
    sweep_procs = pgrep("sweep_of3p_shoot_batch.py sweep")
    bench_procs = pgrep("bench_oneopes_round.py")
    yaml_token = f"confornets_{name}_"
    if any(yaml_token in p for p in sweep_procs):
        phase = "sweep"
    elif any(yaml_token in p for p in bench_procs):
        phase = "confirm_gate"
    elif (report_root / name / "gpu_util_gate.json").is_file():
        phase = "done"
    elif len(rows) >= n_batches:
        phase = "sweep_done"
    elif rows:
        phase = "between_batches"
    return {
        "target": name,
        "wave": wave_map.get(name, 0),
        "phase": phase,
        "batches_completed": len(rows),
        "batches_total": n_batches,
        "current_batch": current_batch,
        "completed_rows": rows,
        "recommended": rows[-1] if rows else None,
    }

states = [target_state(t) for t in targets]
active_wave = max((s["wave"] for s in states if s["phase"] in ("sweep", "confirm_gate", "between_batches")), default=0)
done_count = sum(1 for s in states if s["phase"] == "done")

payload = {
    "updated_at": ts,
    "host": subprocess.run(["hostname", "-s"], capture_output=True, text=True).stdout.strip(),
    "orchestrator_pid": orchestrator_pid,
    "campaign_running": bool(orchestrator_pid) or any(
        s["phase"] in ("sweep", "confirm_gate") for s in states
    ),
    "active_wave": active_wave,
    "targets_done": done_count,
    "targets_total": len(targets),
    "gpu": util.strip(),
    "gpu_burn_processes": burn_count,
    "batch_ladder": ladder,
    "targets": states,
}

status_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

lines = [
    f"# ConforNet VRAM sweep status",
    f"",
    f"**Updated:** {ts}",
    f"**Host:** {payload['host']} | **Wave:** {active_wave or 'idle'}/3 | **Done:** {done_count}/{len(targets)}",
    f"**GPU:** {util.strip()} | **gpu_burn procs:** {burn_count}",
    f"**Orchestrator PID:** {orchestrator_pid or 'n/a'}",
    f"",
    f"| Target | Wave | Phase | Batch progress | Current | busy | peak GiB | wall min/rnd |",
    f"|--------|------|-------|----------------|---------|------|----------|--------------|",
]
for s in states:
    rec = s.get("recommended") or {}
    lines.append(
        f"| {s['target']} | {s['wave']} | {s['phase']} | {s['batches_completed']}/{s['batches_total']} "
        f"| {s['current_batch'] or '-'} | "
        f"{rec.get('gpu_busy_fraction', '-')} | {rec.get('peak_alloc_gib', '-')} | "
        f"{round(rec.get('wall_ms_per_round', 0) / 60000, 1) if rec.get('wall_ms_per_round') else '-'} |"
    )
lines.extend(["", "## Batch ladder", ", ".join(str(b) for b in ladder), ""])
status_md.write_text("\n".join(lines), encoding="utf-8")
print(ts, f"wave={active_wave}", f"done={done_count}/{len(targets)}", util.strip())
PY
}

while _running; do
  _write_status
  sleep "${POLL_SEC}"
done
_write_status
echo "$(date -Is) tracker exit: campaign idle" >> "${LOG_ROOT}/tracker.log"

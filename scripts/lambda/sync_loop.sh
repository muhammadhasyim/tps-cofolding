#!/bin/bash
# Every PERIOD (15 min): refresh the Lambda status, pull the outputs of every Lambda cell to Torch scratch, and keep the
# progress artifact current with headless Claude (Sonnet 5.5, high effort):
#   - light update (Lambda section) whenever something changed, at least hourly;
#   - full page rebuild (FES, convergence, composite estimators) every REBUILD_PERIOD (1 h; the FES pass only every
#     FES_PERIOD, 4 h), run in the background so the pulls keep their cadence, then published with its data files.
#
# One copy only, started as a step inside the wrap job: when the wrap ends, the step ends with it, and nothing
# restarts it. Start it again from a new wrap with start_sync_loop.sh.
#
#   bash scripts/lambda/start_sync_loop.sh <wrap jobid>    # detached step in that job
#   SYNC_ONCE=1 bash scripts/lambda/sync_loop.sh            # a single cycle in the foreground (test)
#   SYNC_ONCE=1 SYNC_FORCE_PUBLISH=1 ...                    # test only the publish of the last rebuild
set -u
WT=/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
SP=/scratch/mh7373/tps-cofolding/logs/local/lambda_sync      # shared filesystem, not node-local /tmp
BUILD=/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor/progress_build
LOG="${SP}/sync_loop.log"; HB="${SP}/sync_loop.heartbeat"
PERIOD="${SYNC_PERIOD:-900}"; FORCE_PAGE=3600
REBUILD_PERIOD="${SYNC_REBUILD_PERIOD:-3600}"; FES_PERIOD="${SYNC_FES_PERIOD:-14400}"
KEY=/home/mh7373/.ssh/id_ed25519_lambda
export PATH="/home/mh7373/.local/bin:/scratch/mh7373/.pixi/bin:/opt/slurm/bin:/usr/bin:/bin"
export HOME=/home/mh7373
for v in $(env | grep -oE '^(SLURM|SBATCH|SRUN|PMIX|PMI)_[A-Za-z0-9_]*' || true); do [ "${v}" = SLURM_JOB_ID ] || unset "${v}"; done
ME="$(hostname -s):$$ job ${SLURM_JOB_ID:-none}"
mkdir -p "${SP}" "${WT}/logs/lambda"
log() { echo "$(date '+%F %T') ${ME}: $*" >> "${LOG}"; }
age_of() { echo $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || echo 0) )); }

pull_outputs() {   # Lambda shared filesystem -> the same absolute path on Torch scratch
  if ! bash "${WT}/scripts/lambda/scratch_ok.sh" >> "${LOG}" 2>&1; then log "pull skipped: scratch quota above its limit (see scratch_ok.sh)"; return 0; fi
  python3 - "${WT}" <<'PY' | while read -r ip out; do
import json, sys
from pathlib import Path
wt = Path(sys.argv[1]) / "lambda"
hosts = json.loads((wt / "hosts.json").read_text())
run = json.loads((wt / "running.json").read_text()) if (wt / "running.json").exists() else {"cells": []}
man = {c["id"]: c["output"] for c in json.loads((wt / "manifest.json").read_text())["cells"]}
live = {c["id"]: hosts[c["host"]]["ip"] for c in run["cells"] if c.get("alive") and c["host"] in hosts}
fallback = next((h["ip"] for h in hosts.values()), None)
off = set((wt / "offloaded.txt").read_text().split()) if (wt / "offloaded.txt").exists() else set()
for cid, out in man.items():
    if out in off and (cid in live or fallback):
        print(live.get(cid, fallback), out)
PY
    mkdir -p "${out}"
    SSH="ssh -i ${KEY} -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new"
    # LATEST is copied last, and only when the pass succeeded, so it never points at a half-copied checkpoint
    if timeout 1500 rsync -a --partial --timeout=600 -e "${SSH}" --exclude='checkpoints/LATEST' --exclude='.staging-*' "ubuntu@${ip}:${out}/" "${out}/" >> "${LOG}" 2>&1; then
      timeout 120 rsync -a -e "${SSH}" "ubuntu@${ip}:${out}/checkpoints/LATEST" "${out}/checkpoints/" >> "${LOG}" 2>&1 || true
      bash "${WT}/scripts/lambda/prune_generations.sh" "${out}" >> "${LOG}" 2>&1 || true
      log "pulled ${out#"${WT}"/outputs/} ($(cat "${out}/checkpoints/LATEST" 2>/dev/null || echo no-checkpoint))"
    else
      log "PULL FAILED ${out#"${WT}"/outputs/}"
    fi
  done
}

maybe_start_rebuild() {   # one rebuild at a time, in the background, so the pull cadence is not held up
  [ -e "${SP}/rebuild.enabled" ] || return 0     # off unless switched on: touch ${SP}/rebuild.enabled
  if [ -d "${SP}/build.lock" ]; then
    if [ "$(age_of "${SP}/build.lock")" -gt 14400 ]; then log "rebuild: stale lock (>4 h), removing"; rm -rf "${SP}/build.lock"; else return 0; fi
  fi
  [ "$(age_of "${SP}/last_build_ok")" -lt "${REBUILD_PERIOD}" ] && return 0
  mkdir "${SP}/build.lock" 2>/dev/null || return 0
  local skip="--skip-fes"
  [ "$(age_of "${SP}/last_fes_ok")" -ge "${FES_PERIOD}" ] && skip=""
  log "rebuild: starting (${skip:-with the full FES pass})"
  (
    cd "${WT}" || exit 1
    cp -f "${BUILD}/build.log" "${BUILD}/build_prev.log" 2>/dev/null
    CUDA_VISIBLE_DEVICES=0 pixi run python -m scripts.progress_report.build_progress_report --out-dir "${BUILD}" ${skip} > "${BUILD}/build.log" 2>&1
    rc=$?
    if [ "${rc}" = 0 ] && grep -q "page checks passed" "${BUILD}/build.log"; then
      touch "${SP}/last_build_ok" "${SP}/publish.pending"; [ -z "${skip}" ] && touch "${SP}/last_fes_ok"
      echo "$(date '+%F %T') ${ME}: rebuild: done, publish pending" >> "${LOG}"
    else
      echo "$(date '+%F %T') ${ME}: REBUILD FAILED (exit ${rc}); see ${BUILD}/build.log" >> "${LOG}"
    fi
    rm -rf "${SP}/build.lock"
  ) > /dev/null 2>&1 &
}

headless() {   # headless Claude with the Artifact tool and the single merge command; success = it reports a published version
  local out
  out=$(cd "${WT}" && timeout 1800 claude -p "$(cat "${WT}/scripts/lambda/$1")" \
      --model claude-sonnet-5-5 --effort high --max-budget-usd "$2" --no-session-persistence --output-format text \
      --allowedTools "Artifact" "Bash(bash ${WT}/scripts/lambda/merge_page.sh:*)" 2>&1)
  echo "${out}" >> "${LOG}"
  echo "${out}" | grep -qE '^Published version [0-9]+'      # `claude -p` exits 0 even when the agent stopped without publishing
}

update_page() {
  local digest last now age
  if [ -e "${SP}/publish.pending" ] || [ "${SYNC_FORCE_PUBLISH:-0}" = 1 ]; then
    log "page: publishing the full rebuild with headless Claude (Sonnet 5.5, high effort)"
    if headless update_page_full_prompt.txt 5; then rm -f "${SP}/publish.pending"; touch "${SP}/page.digest"; log "page: full rebuild published"
    else log "page: full publish failed (still pending, retry next cycle)"; fi
    return 0
  fi
  digest=$(python3 - "${WT}" <<'PY'
import hashlib, json, sys
from pathlib import Path
r = json.loads((Path(sys.argv[1]) / "lambda" / "running.json").read_text())
key = sorted((c["host"], c["id"], c["alive"], c["checkpoint_round"]) for c in r["cells"])
print(hashlib.sha1(json.dumps(key).encode()).hexdigest())
PY
)
  now=$(date +%s); last=$(head -1 "${SP}/page.digest" 2>/dev/null); age=$(age_of "${SP}/page.digest")
  if [ "${digest}" = "${last}" ] && [ "${age}" -lt "${FORCE_PAGE}" ]; then log "page: no change (age ${age}s)"; return 0; fi
  log "page: updating the Lambda section with headless Claude (Sonnet 5.5, high effort)"
  if headless update_page_prompt.txt 3; then echo "${digest}" > "${SP}/page.digest"; log "page: done"
  else log "page: headless Claude failed (will retry next cycle)"; fi
}

cycle() {
  log "cycle start"
  timeout 600 python3 "${WT}/scripts/lambda/fleet_status.py" >> "${LOG}" 2>&1 || log "fleet_status failed"
  python3 - "${WT}" >> "${LOG}" 2>&1 <<'PY'
import json, sys
from pathlib import Path
RATE = {"A100": 1.99, "A10": 1.29}   # $/h from the Lambda billing page, 2026-10-08
h = json.loads((Path(sys.argv[1]) / "lambda" / "hosts.json").read_text())
burn = sum(next((v for k, v in RATE.items() if g["gpu_short"].startswith(k)), 0) for g in h.values())
print(f"fleet: {len(h)} instances, ${burn:.2f}/h = ${burn * 24:.0f}/day")
PY
  pull_outputs
  [ "${SYNC_ONCE:-0}" = 1 ] && [ "${SYNC_FORCE_PUBLISH:-0}" = 1 ] || maybe_start_rebuild
  update_page
  log "cycle end"
}

if [ "${SYNC_ONCE:-0}" = 1 ]; then cycle; exit 0; fi
log "started (v2: rebuild every ${REBUILD_PERIOD}s, FES pass every ${FES_PERIOD}s)"
while true; do
  t0=$(date +%s); echo "${ME}" > "${HB}"
  cycle
  touch "${HB}"
  el=$(( $(date +%s) - t0 )); [ "${el}" -lt "${PERIOD}" ] && sleep $((PERIOD - el))
done

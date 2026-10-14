#!/bin/bash
# One-time pull of every offloaded Lambda cell's output to the same path on Torch scratch (the same pull the sync loop
# does every cycle, without the page update). Safe to run while the cells are running: LATEST is copied last, only after
# the rest of a cell's directory arrived, so it never points at a half-copied checkpoint.
#
#   bash scripts/lambda/pull_all.sh
set -u
WT=/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
KEY=/home/mh7373/.ssh/id_ed25519_lambda
SSH="ssh -i ${KEY} -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=30 -o StrictHostKeyChecking=accept-new"
bash "${WT}/scripts/lambda/scratch_ok.sh" || { echo "scratch quota above its limit: not pulling (SCRATCH_MAX_PCT to override)"; exit 1; }
python3 "${WT}/scripts/lambda/fleet_status.py" > /dev/null 2>&1 || echo "fleet_status failed (using the last running.json)"
python3 - "${WT}" <<'PY' | while read -r ip out; do
import json, sys
from pathlib import Path
wt = Path(sys.argv[1]) / "lambda"
hosts = json.loads((wt / "hosts.json").read_text())
run = json.loads((wt / "running.json").read_text())
man = {c["id"]: c["output"] for c in json.loads((wt / "manifest.json").read_text())["cells"]}
live = {c["id"]: hosts[c["host"]]["ip"] for c in run["cells"] if c.get("alive") and c["host"] in hosts}
off = set((wt / "offloaded.txt").read_text().split())
for cid, out in man.items():
    if out in off and cid in live:
        print(live[cid], out)
PY
  mkdir -p "${out}"
  t0=$(date +%s)
  if rsync -a --partial --timeout=600 -e "${SSH}" --exclude='checkpoints/LATEST' --exclude='.staging-*' "ubuntu@${ip}:${out}/" "${out}/" \
     && rsync -a -e "${SSH}" "ubuntu@${ip}:${out}/checkpoints/LATEST" "${out}/checkpoints/"; then
    bash "${WT}/scripts/lambda/prune_generations.sh" "${out}"
    echo "pulled ${out#"${WT}"/outputs/}  $(cat "${out}/checkpoints/LATEST")  ($(( $(date +%s) - t0 )) s)"
  else
    echo "PULL FAILED ${out#"${WT}"/outputs/}"
  fi
done
echo "pull_all done $(date '+%F %T')"

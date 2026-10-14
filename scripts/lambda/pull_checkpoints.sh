#!/usr/bin/env bash
# Pull checkpoints + results of every manifest cell back to Torch (run ON Torch; loop with INTERVAL).
# Same absolute paths on both sides, so each cell lands in its normal outputs/ directory.
#
#   scripts/lambda/pull_checkpoints.sh <ssh-host>                # once
#   INTERVAL=1800 scripts/lambda/pull_checkpoints.sh <ssh-host>  # every 30 min
set -euo pipefail
HOST="${1:?ssh host}"; INTERVAL="${INTERVAL:-0}"
KEY="${LAMBDA_KEY:-$HOME/.ssh/id_ed25519_lambda}"
WT=/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
while true; do
  python3 - "${WT}/lambda/manifest.json" <<'PY' | while read -r out; do
import json, sys
for c in json.load(open(sys.argv[1]))["cells"]:
    print(c["output"])
PY
    mkdir -p "${out}"
    rsync -a --partial -e "ssh -i ${KEY}" --exclude='replica_*/structures' \
      "${HOST}:${out}/" "${out}/" || echo "pull failed: ${out}" >&2
  done
  [[ "${INTERVAL}" -gt 0 ]] || break
  sleep "${INTERVAL}"
done

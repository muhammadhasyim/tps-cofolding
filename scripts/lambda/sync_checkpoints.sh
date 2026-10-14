#!/usr/bin/env bash
# Run ON a Lambda instance. Every INTERVAL seconds copy the newest checkpoint of each live cell to the
# persistent filesystem, so an instance that dies (or is terminated) loses at most one interval of
# rounds. Only the LATEST step directory is copied (about 10 files, large): everything a resume needs.
# The per-replica trace directories are not copied here; pull_checkpoints.sh fetches full outputs.
#
#   bash sync_checkpoints.sh /lambda/nfs/<fs> [interval_s]
set -u
FS="${1:?filesystem mount}"; INTERVAL="${2:-600}"
WT=/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
log() { echo "$(date '+%F %T') $*"; }
while true; do
  python3 - "${WT}" <<'PY' | while read -r out; do
import json, sys
from pathlib import Path
wt = Path(sys.argv[1]); cells = {c["id"]: c["output"] for c in json.loads((wt / "lambda/manifest.json").read_text())["cells"]}
for pf in sorted((wt / "lambda/run").glob("*.pid")):
    cid = pf.stem.replace("__", "/")
    if cid in cells and Path(f"/proc/{pf.read_text().strip()}").exists():
        print(cells[cid])
PY
    rel="${out#"${WT}"/outputs/}"; dest="${FS}/outputs/${rel}/checkpoints"
    [[ -f "${out}/checkpoints/LATEST" ]] || continue
    step="$(cat "${out}/checkpoints/LATEST")"
    [[ -d "${out}/checkpoints/${step}" ]] || continue
    if [[ "$(cat "${dest}/LATEST" 2>/dev/null)" == "${step}" ]]; then continue; fi
    mkdir -p "${dest}"
    if rsync -a --partial "${out}/checkpoints/${step}/" "${dest}/${step}/"; then
      cp "${out}/occupancy.json" "${FS}/outputs/${rel}/" 2>/dev/null || true
      echo "${step}" > "${dest}/LATEST"
      for old in "${dest}"/step_*; do [[ "$(basename "${old}")" == "${step}" ]] || rm -rf "${old}"; done
      log "synced ${rel} ${step} ($(du -sh "${dest}/${step}" | cut -f1))"
    else
      log "FAILED ${rel} ${step}"
    fi
  done
  sleep "${INTERVAL}"
done

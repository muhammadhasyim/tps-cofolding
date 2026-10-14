#!/usr/bin/env bash
# Run ON a Lambda instance. Point every output root the manifest uses (outputs/ablation_5x11_af3, ...)
# at the persistent filesystem, so cells write straight to it and an instance can be terminated
# without losing a run. A cell writes about one small file per 10 minutes plus a few large files per
# checkpoint, so the filesystem's slow small-file rate does not matter.
#
#   bash link_outputs.sh /lambda/nfs/<fs>
set -euo pipefail
FS="${1:?filesystem mount}"
WT=/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
mkdir -p "${WT}/outputs" "${FS}/outputs"
for root in $(python3 -c "
import json
print(' '.join(sorted({c['id'].split('/')[0] for c in json.load(open('${WT}/lambda/manifest.json'))['cells']})))"); do
  mkdir -p "${FS}/outputs/${root}"
  link="${WT}/outputs/${root}"
  if [[ -L "${link}" ]]; then ln -sfn "${FS}/outputs/${root}" "${link}"; continue; fi
  if [[ -d "${link}" && -n "$(ls -A "${link}")" ]]; then
    echo "ERROR: ${link} is a non-empty local directory; move it aside first (a cell may be writing there)"; exit 1
  fi
  rmdir "${link}" 2>/dev/null || true
  ln -s "${FS}/outputs/${root}" "${link}"
  echo "linked ${link} -> ${FS}/outputs/${root}"
done

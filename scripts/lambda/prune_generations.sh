#!/bin/bash
# Delete the superseded checkpoint generations (step_<12 digits>-<12 hex>) of one pulled cell, keeping the generation LATEST names.
# A pull copies every generation the cell writes, and Lambda deletes the old ones, so without this the Torch copy grows without
# bound (it filled the 5 TB scratch quota on 12 Oct 2026). Only runs when LATEST's generation is complete, and only removes
# generations OLDER than it (a newer folder may be a generation still arriving).
#
#   bash scripts/lambda/prune_generations.sh <cell output dir>
set -u
c="${1:?cell output directory}"; ck="${c}/checkpoints"; L=$(cat "${ck}/LATEST" 2>/dev/null)
if ! [[ "${L}" =~ ^step_[0-9]{12}-[0-9a-f]{12}$ ]] || [ ! -f "${ck}/${L}/manifest.json" ] || [ ! -f "${ck}/${L}/rank_000/state.pt" ]; then
  echo "prune: skipped ${c}: LATEST '${L}' is not a complete generation"; exit 0; fi
n=0; keep=$((10#${L:5:12}))
for d in "${ck}"/step_*-*; do
  b=$(basename "${d}")
  [[ "${b}" =~ ^step_[0-9]{12}-[0-9a-f]{12}$ ]] || continue
  [ "$((10#${b:5:12}))" -lt "${keep}" ] && [ -d "${d}" ] && rm -rf -- "${d}" && n=$((n+1))
done
echo "prune: ${c}: removed ${n} older generations, kept ${L}"

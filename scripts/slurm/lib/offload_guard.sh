#!/usr/bin/env bash
# offload_guard OUTPUT -- exit 0 at once if this cell is running on Lambda.
#
# lambda/offloaded.txt lists the output directories of cells that run on Lambda (kept by
# scripts/lambda/fleet_status.py). A cell must not also run on Torch: both would write the same
# output directory. Exiting 0 (not an error) keeps the job monitor from requeueing it.
offload_guard() {
  local out="$1" list="${RUN_ROOT:-${ROOT:-.}}/lambda/offloaded.txt"
  if [[ -f "${list}" ]] && grep -qxF -- "${out}" "${list}"; then
    echo "SKIPPED: ${out} is running on Lambda (listed in ${list}); not starting it on Torch."
    exit 0
  fi
  return 0
}

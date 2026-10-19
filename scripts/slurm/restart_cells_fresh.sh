#!/bin/bash
# Restart running or pending cells from round 0 after their campaign changed: for each job, cancel it, wait until
# it has fully left the queue, move its OUTPUT directory under ARCHIVE (keeping target/method), and resubmit the
# job's own submit line from its working directory.
#   scripts/slurm/restart_cells_fresh.sh <archive_root> <jobid> [<jobid> ...]
# Optional DELAY=<seconds> waits before starting (to run it detached for the job hosting the caller).
set -uo pipefail
ARCHIVE="$1"; shift
export PATH="/scratch/mh7373/.pixi/bin:/opt/slurm/bin:${PATH}"
for v in $(env | grep -oE '^(SLURM|SBATCH|SRUN|PMIX|PMI)_[A-Za-z0-9_]*' || true); do unset "$v"; done
sleep "${DELAY:-0}"
for J in "$@"; do
  line="$(sacct -j "${J}" -X -n -P -o SubmitLine%2000,WorkDir 2>/dev/null | head -1)"
  sub="${line%|*}"; wd="${line##*|}"
  out="$(echo "${sub}" | grep -oE 'OUTPUT=[^,[:space:]]+' | head -1 | cut -d= -f2)"
  if [ -z "${sub}" ] || [ -z "${out}" ] || [[ "${sub}" != sbatch* ]]; then
    echo "$(date '+%F %T') ${J}: no usable submit line; skipped"; continue
  fi
  scancel "${J}"
  for _ in $(seq 1 120); do
    st="$(sacct -j "${J}" -X -n -o State 2>/dev/null | head -1 | tr -d ' ')"
    squeue -j "${J}" -h 2>/dev/null | grep -q . || { [[ "${st}" == CANCELLED* || "${st}" == COMPLETED || "${st}" == FAILED || "${st}" == TIMEOUT ]] && break; }
    sleep 10
  done
  rel="$(echo "${out}" | grep -oE '[^/]+/[^/]+$')"
  if [ -d "${out}" ]; then
    mkdir -p "${ARCHIVE}/$(dirname "${rel}")"
    if [ -e "${ARCHIVE}/${rel}" ]; then
      echo "$(date '+%F %T') ${J}: ${ARCHIVE}/${rel} exists; not moving ${out}, not resubmitting"; continue
    fi
    mv "${out}" "${ARCHIVE}/${rel}"
  fi
  new="$(cd "${wd}" && eval "${sub}" 2>&1 | grep -E '^[0-9]+$' | tail -1)"
  echo "$(date '+%F %T') ${J}: archived ${rel} -> ${ARCHIVE}/${rel}; resubmitted as ${new:-FAILED}"
done

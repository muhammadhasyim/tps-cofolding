#!/bin/bash
# Run restart_cells_fresh.sh as a detached step of another job (e.g. a wrap), after a delay, logging on the remote
# side: for restarting the job the caller itself runs in.
#   scripts/slurm/restart_cells_detached.sh <host_jobid> <delay_s> <archive_root> <log> <jobid> [<jobid> ...]
set -euo pipefail
HOST="$1"; DELAY="$2"; ARCHIVE="$3"; LOG="$4"; shift 4
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
setsid nohup srun --jobid="${HOST}" --overlap -N1 -n1 --output="${LOG}" --open-mode=append \
  env DELAY="${DELAY}" "${ROOT}/scripts/slurm/restart_cells_fresh.sh" "${ARCHIVE}" "$@" > /dev/null 2>&1 < /dev/null &
disown
echo "scheduled restart of $* in job ${HOST} after ${DELAY} s; log ${LOG}"

#!/bin/bash
# Start the 30-minute requeue loop (monitor_loop.sh) as a detached step of a wrap job.
#   scripts/slurm/launch_monitor_loop.sh <wrap_jobid>
set -euo pipefail
JOB="$1"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
setsid nohup srun --jobid="${JOB}" --overlap -N1 -n1 bash "${ROOT}/scripts/slurm/monitor_loop.sh" \
  > /dev/null 2>&1 < /dev/null &
disown
echo "monitor loop launched in wrap ${JOB}"

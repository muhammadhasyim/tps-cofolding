#!/bin/bash
# Launch a two-site campaign as a detached step of a wrap job (see run_twosite_on_wrap.sh).
#   scripts/slurm/launch_twosite_on_wrap.sh <wrap_jobid> <gpu> <system> <method> <n_rounds> <shoot_batch>
set -euo pipefail
JOB="$1"; shift
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p logs/local/twosite
setsid nohup srun --jobid="${JOB}" --overlap -N1 -n1 bash scripts/slurm/run_twosite_on_wrap.sh "$@" \
  > "logs/local/twosite/${2}_${3}.log" 2>&1 < /dev/null &
disown
echo "launched ${2}/${3} on wrap ${JOB} gpu ${1}"

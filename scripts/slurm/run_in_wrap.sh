#!/bin/bash
# Run a command from the worktree on CPU inside a wrap allocation, logging to a file, so analysis does not
# compete with the sampler of whatever job this shell happens to sit in.
#   scripts/slurm/run_in_wrap.sh <wrap_jobid> <log> <command...>
set -uo pipefail
JOB="$1"; LOG="$2"; shift 2
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CMD="$(printf '%q ' "$@")"
srun --jobid="${JOB}" --overlap -N1 -n1 bash -c "
  cd '${ROOT}' && export PATH=/scratch/mh7373/.pixi/bin:\$PATH CUDA_VISIBLE_DEVICES=
  for v in \$(env | grep -oE '^(PMIX|PMI)_[A-Za-z0-9_]*' || true); do unset \"\$v\"; done
  echo \"[\$(hostname -s) \$(date '+%F %T')] ${CMD}\"
  ${CMD}
  echo \"[\$(date '+%F %T')] exit \$?\"
" >> "${LOG}" 2>&1

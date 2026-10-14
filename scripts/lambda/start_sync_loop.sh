#!/bin/bash
# Start the Lambda sync loop as one detached step inside a running job (the wrap). It lives and dies with
# that job. Refuses to start a second copy while a heartbeat is fresh.
#
#   bash scripts/lambda/start_sync_loop.sh <jobid>
id="${1:?job id of the running wrap allocation}"
SP=/scratch/mh7373/tps-cofolding/logs/local/lambda_sync; mkdir -p "${SP}"
HB="${SP}/sync_loop.heartbeat"
if [ -e "${HB}" ] && [ $(( $(date +%s) - $(stat -c %Y "${HB}") )) -lt 1800 ]; then
  echo "a copy looks alive (heartbeat $(( $(date +%s) - $(stat -c %Y "${HB}") )) s old, owner: $(cat "${HB}")); not starting another"
  exit 0
fi
setsid nohup srun --jobid="${id}" --overlap -N1 -n1 bash /scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2/scripts/lambda/sync_loop.sh > "${SP}/step_${id}.out" 2>&1 < /dev/null &
echo "started the sync loop in job ${id}; log: ${SP}/sync_loop.log"

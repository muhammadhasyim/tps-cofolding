#!/bin/bash
# Every 30 minutes: requeue tps-cofolding Slurm cells that stopped without finishing (slurm_watch.py --apply:
# TIMEOUT / NODE_FAIL / PREEMPTED / cancelled by root, resubmitted from the job's own SubmitLine, which resumes
# from the last checkpoint). FAILED / OUT_OF_MEMORY are only reported: read monitor_loop.log.
#
# Runs as a long-lived step of a wrap allocation (scrontab and crontab are not available on Torch, and short CPU
# jobs wait days). Several copies may run, e.g. one per wrap: the heartbeat file makes one of them active and keeps
# the others on standby; a standby takes over when the heartbeat is older than 40 minutes. The watcher, its state
# and this loop's log live in SP.
#
#   setsid nohup srun --jobid=<wrap> --overlap -N1 -n1 bash scripts/slurm/monitor_loop.sh > /dev/null 2>&1 < /dev/null &
set -u
SP="${SLURM_MONITOR_DIR:-/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor}"
LOG="${SP}/monitor_loop.log"
HB="${SP}/monitor_loop.heartbeat"
export PATH="/scratch/mh7373/.pixi/bin:/opt/slurm/bin:/usr/bin:/bin"
# The wrap this copy runs in: when it has under 90 minutes left, the loop starts a copy of itself in another
# running wrap, so monitoring carries over as wraps are replaced.
WRAP="${SLURM_JOB_ID:-}"
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HANDED=0
# Submitting from inside an allocation: drop the step's own Slurm/PMI variables so they cannot leak into
# the resubmitted jobs.
for v in $(env | grep -oE '^(SLURM|SBATCH|SRUN|PMIX|PMI)_[A-Za-z0-9_]*' || true); do unset "$v"; done
ME="$(hostname -s):$$"
echo "$(date '+%F %T') monitor loop started as ${ME}" >> "${LOG}"
while true; do
  now=$(date +%s)
  last=$(stat -c %Y "${HB}" 2>/dev/null || echo 0)
  owner=$(cat "${HB}" 2>/dev/null || true)
  if [ $((now - last)) -lt 2400 ] && [ "${owner}" != "${ME}" ]; then
    echo "$(date '+%F %T') ${ME}: ${owner} is active; standing by" >> "${LOG}"
  else
    echo "${ME}" > "${HB}"
    echo "=== $(date '+%F %T') ${ME}" >> "${LOG}"
    timeout 1500 python3 "${SP}/slurm_watch.py" --apply >> "${LOG}" 2>&1 || echo "slurm_watch exit $?" >> "${LOG}"
    touch "${HB}"
  fi
  if [ -n "${WRAP}" ] && [ "${HANDED}" = 0 ]; then
    end=$(squeue -j "${WRAP}" -h -o %e 2>/dev/null | head -1)
    left=$(( $(date -d "${end}" +%s 2>/dev/null || echo "${now}") - $(date +%s) ))
    if [ "${left}" -lt 5400 ]; then
      next=$(squeue -u "$(id -un)" -n wrap -t R -h -o "%i %e" | grep -v "^${WRAP} " | sort -k2 -r | head -1 | cut -d' ' -f1)
      if [ -n "${next}" ]; then
        setsid nohup srun --jobid="${next}" --overlap -N1 -n1 bash "${SELF}" > /dev/null 2>&1 < /dev/null &
        echo "$(date '+%F %T') ${ME}: wrap ${WRAP} ends in $((left / 60)) min; started a copy in wrap ${next}" >> "${LOG}"
        HANDED=1
      else
        echo "$(date '+%F %T') ${ME}: WARNING wrap ${WRAP} ends in $((left / 60)) min and no other wrap is running; monitoring stops with it" >> "${LOG}"
      fi
    fi
  fi
  sleep 1800
done

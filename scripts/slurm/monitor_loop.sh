#!/bin/bash
# Every 15 minutes: requeue tps-cofolding Slurm cells that stopped without finishing (slurm_watch.py --apply:
# TIMEOUT / NODE_FAIL / PREEMPTED / cancelled by root, resubmitted from the job's own SubmitLine, which resumes
# from the last checkpoint). FAILED / OUT_OF_MEMORY are only reported: read monitor_loop.log.
#
# Torch offers no session-free scheduler (scrontab disabled, crontab blocked, short CPU jobs wait days), so the
# loop lives as a step inside running jobs, and any job can be preempted without warning (wraps were cancelled by
# the scheduler 2 h after starting). So copies run in several jobs at once:
#   - every copy touches SP/loop_alive/<job>_<host>_<pid> each pass;
#   - one copy is active (SP/monitor_loop.heartbeat); the others stand by and take over when it is 40 min stale;
#   - the active copy keeps COPIES copies alive, starting new ones in running project jobs (wraps first) that have
#     at least 6 h left and host no copy.
# Deferred submissions: scripts in SP/deferred/*.sh run once no other tps-cofolding job is pending (then move to
# SP/deferred/done/), e.g. the vanilla twins, which must run after everything else.
#
#   scripts/slurm/launch_monitor_loop.sh <jobid>      # seed one copy; it starts the rest
set -u
SP="${SLURM_MONITOR_DIR:-/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor}"
LOG="${SP}/monitor_loop.log"
HB="${SP}/monitor_loop.heartbeat"
ALIVE="${SP}/loop_alive"
COPIES="${MONITOR_COPIES:-3}"
PERIOD=900
STALE=2400
SELF="$(readlink -f "${BASH_SOURCE[0]}")"
HOST_JOB="${SLURM_JOB_ID:-none}"
export PATH="/scratch/mh7373/.pixi/bin:/opt/slurm/bin:/usr/bin:/bin"
# Submitting from inside an allocation: drop the step's own Slurm/PMI variables so they cannot leak into
# the resubmitted jobs.
for v in $(env | grep -oE '^(SLURM|SBATCH|SRUN|PMIX|PMI)_[A-Za-z0-9_]*' || true); do unset "$v"; done
ME="$(hostname -s):$$"
TAG="${ALIVE}/${HOST_JOB}_$(hostname -s)_$$"
mkdir -p "${ALIVE}" "${SP}/deferred/done"
log() { echo "$(date '+%F %T') ${ME} [job ${HOST_JOB}]: $*" >> "${LOG}"; }
log "started"

project_pending() {  # tps-cofolding jobs still pending, other than deferred ones
  squeue -u "$(id -un)" -t PD -h -o "%j" 2>/dev/null | grep -E '^(ab_|ablation_|rnp_|ts_)' | grep -vc '_vanilla'
}

spawn_copies() {
  local now alive hosts need cand
  now=$(date +%s)
  alive=0; hosts=" "
  for f in "${ALIVE}"/*; do
    [ -e "$f" ] || continue
    if [ $((now - $(stat -c %Y "$f"))) -lt "${STALE}" ]; then
      alive=$((alive + 1)); hosts="${hosts}$(basename "$f" | cut -d_ -f1) "
    else
      rm -f "$f"
    fi
  done
  need=$((COPIES - alive))
  [ "${need}" -gt 0 ] || return 0
  # running project jobs with >= 6 h left and no copy; wraps first, then the longest-lived
  cand=$(squeue -u "$(id -un)" -t R -h -o "%A %j %L" 2>/dev/null | awk '$2=="wrap" || $2 ~ /^(ab_|ablation_|rnp_|ts_)/' |
    while read -r id name left; do
      secs=$(echo "${left}" | awk -F'[-:]' '{n=NF; s=$n+60*$(n-1); if(n>2)s+=3600*$(n-2); if(n>3)s+=86400*$(n-3); print s}')
      [ "${secs}" -ge 21600 ] || continue
      case "${hosts}" in *" ${id} "*) continue ;; esac
      echo "$([ "${name}" = wrap ] && echo 0 || echo 1) ${secs} ${id}"
    done | sort -k1,1n -k2,2nr | head -n "${need}" | awk '{print $3}')
  for id in ${cand}; do
    setsid nohup srun --jobid="${id}" --overlap -N1 -n1 bash "${SELF}" > /dev/null 2>&1 < /dev/null &
    log "started a copy in job ${id} (${alive} alive, want ${COPIES})"
  done
}

while true; do
  touch "${TAG}"
  now=$(date +%s)
  last=$(stat -c %Y "${HB}" 2>/dev/null || echo 0)
  owner=$(cat "${HB}" 2>/dev/null || true)
  if [ $((now - last)) -lt "${STALE}" ] && [ "${owner}" != "${ME}" ]; then
    :  # standby
  else
    [ "${owner}" != "${ME}" ] && log "active (previous: ${owner:-none})"
    echo "${ME}" > "${HB}"
    echo "=== $(date '+%F %T') ${ME}" >> "${LOG}"
    timeout 1500 python3 "${SP}/slurm_watch.py" --apply >> "${LOG}" 2>&1 || log "slurm_watch exit $?"
    spawn_copies
    if [ "$(project_pending)" = 0 ]; then
      for s in "${SP}"/deferred/*.sh; do
        [ -e "$s" ] || continue
        log "no project job pending: running deferred $(basename "$s")"
        bash "$s" >> "${LOG}" 2>&1 && mv "$s" "${SP}/deferred/done/"
      done
    fi
    touch "${HB}"
  fi
  sleep "${PERIOD}"
done

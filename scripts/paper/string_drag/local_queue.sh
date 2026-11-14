#!/usr/bin/env bash
# Run the queued string drags on the GPUs of the allocation this script is started in (a wrap), one lane per GPU,
# beside the wrap's gpu-burn, which keeps the GPUs at 100% utilization and is never touched here.
#
#   WRAP_PAYLOAD_SCRIPT=scripts/paper/string_drag/local_queue.sh SLURM_CPUS=12 bash scripts/slurm/submit_wrap_l40s_gpu_burn.sh
#   (or, inside a running wrap:  nohup bash scripts/paper/string_drag/local_queue.sh >> logs/local/string_drag_queue.log 2>&1 &)
#
# A lane is a text file outputs/analysis/string_drag_20261113/queue/gpu<k>.txt with one drag per line,
#     <system> <amber|amaro> [further arguments of scripts.paper.string_drag.run]
# read again before every drag, so lines appended while it runs are picked up. A finished line goes to gpu<k>.done,
# a failed one to gpu<k>.failed (delete the line there to try again). A drag continues from the starts already on
# disk, so a new wrap loses at most the starts that were in flight. Only one copy runs at a time: a second copy waits
# until the heartbeat of the first is five minutes old (the first wrap has ended).
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
cd "${ROOT}"
OUT=outputs/analysis/string_drag_20261113
Q="${DRAG_QUEUE_DIR:-${OUT}/queue}"  # another folder only for testing the queue itself
GPUS="${DRAG_GPUS:-0 1}"  # lanes; "1:0" runs lane 1 on GPU 0 (an allocation with one GPU: DRAG_GPUS="0 1:0")
ONLY="${DRAG_ONLY:-}"  # "amber" or "amaro": run only the lines of that force field here, leave the others queued
AMBER_WORKERS="${AMBER_WORKERS:-4}"
AMARO_WORKERS="${AMARO_WORKERS:-2}"
AMBER_PY=/scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python
NVRTC=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13
PY=.pixi/envs/default/bin/python
mkdir -p "${Q}"
me="$(hostname):${SLURM_JOB_ID:-nojob}:$$"

age() { echo $(( $(date +%s) - $(stat -c %Y "$1" 2>/dev/null || echo 0) )); }
while [[ -f "${Q}/heartbeat" && "$(cat "${Q}/heartbeat" 2>/dev/null)" != "${me}" && $(age "${Q}/heartbeat") -lt 300 ]]; do
  echo "$(date '+%F %T') another copy is alive ($(cat "${Q}/heartbeat")); waiting"
  sleep 60
done
echo "${me}" > "${Q}/heartbeat"
( while true; do sleep 60; echo "${me}" > "${Q}/heartbeat"; done ) &
beat=$!
trap 'kill ${beat} $(jobs -p) 2>/dev/null' EXIT  # the heartbeat and the lanes end with this script
echo "$(date '+%F %T') string-drag queue ${me}: lanes on GPUs ${GPUS}"

run_one() {
  local g=$1 sys=$2 be=$3
  shift 3
  local log="${OUT}/${sys}/${be}.wrap.log"
  mkdir -p "${OUT}/${sys}"
  if [[ "${be}" == amber ]]; then
    CUDA_VISIBLE_DEVICES=${g} LD_PRELOAD=${NVRTC} PYTHONPATH=src:. OMP_NUM_THREADS=1 nice -n 5 "${AMBER_PY}" -P \
      -m scripts.paper.string_drag.run "${sys}" --backend amber --platform CUDA --gtol 0.1 --max-inner 3000 \
      --replicates 8 --workers "${AMBER_WORKERS}" --verbose "$@" >> "${log}" 2>&1 || return 1
  elif [[ "${be}" == amaro ]]; then
    CUDA_VISIBLE_DEVICES=${g} PYTHONPATH=src:. OMP_NUM_THREADS=1 nice -n 5 "${PY}" \
      -m scripts.paper.string_drag.run "${sys}" --backend amaro --device cuda --gtol 0.2 --max-inner 1500 \
      --replicates 8 --workers "${AMARO_WORKERS}" --verbose "$@" >> "${log}" 2>&1 || return 1
  else
    echo "unknown force field ${be}" >> "${log}"
    return 1
  fi
  PYTHONPATH=src:. OMP_NUM_THREADS=1 nice -n 5 "${PY}" -m scripts.paper.string_drag.report "${sys}" "${be}" >> "${log}" 2>&1 || return 1
  PYTHONPATH=src:. OMP_NUM_THREADS=1 nice -n 5 "${PY}" -m scripts.paper.string_drag.overview > "${OUT}/overview.log" 2>&1
  return 0
}

lane() {
  local g=$1 dev=$2 line sys be extra rc
  touch "${Q}/gpu${g}.txt" "${Q}/gpu${g}.done" "${Q}/gpu${g}.failed"
  while true; do
    line="$(grep -v -e '^[[:space:]]*#' -e '^[[:space:]]*$' "${Q}/gpu${g}.txt" | grep -vxF -f "${Q}/gpu${g}.done" -f "${Q}/gpu${g}.failed" \
            | awk -v only="${ONLY}" 'only == "" || $2 == only' | head -n 1)"
    if [[ -z "${line}" ]]; then
      sleep 60
      continue
    fi
    read -r sys be extra <<< "${line}"
    echo "$(date '+%F %T') gpu${g} start: ${line}"
    # shellcheck disable=SC2086
    run_one "${dev}" "${sys}" "${be}" ${extra}
    rc=$?
    echo "$(date '+%F %T') gpu${g} end (rc ${rc}): ${line}"
    if [[ ${rc} -eq 0 ]]; then echo "${line}" >> "${Q}/gpu${g}.done"; else echo "${line}" >> "${Q}/gpu${g}.failed"; fi
  done
}

for spec in ${GPUS}; do
  lane "${spec%%:*}" "${spec##*:}" &
done
wait

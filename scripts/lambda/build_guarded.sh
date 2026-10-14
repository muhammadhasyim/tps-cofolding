#!/bin/bash
# Full progress-page rebuild next to a running research cell: low CPU priority, capped threads, and a watchdog that
# stops the build if the GPU it shares runs low on free memory (so the cell is never the one that runs out).
#
#   bash scripts/lambda/build_guarded.sh            # run inside an allocation with a GPU
set -u
WT=/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
BUILD=/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor/progress_build
MIN_FREE_MIB="${MIN_FREE_MIB:-2000}"
export PATH="/scratch/mh7373/.pixi/bin:/usr/bin:/bin:${PATH}"
cd "${WT}" || exit 1
python3 scripts/lambda/fleet_status.py > /dev/null 2>&1 || echo "fleet_status failed; the build uses the last running.json"
cp -f "${BUILD}/build.log" "${BUILD}/build_prev.log" 2>/dev/null
date '+build starts %F %T %Z' > "${BUILD}/build.log"
setsid nice -n 10 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  pixi run python -m scripts.progress_report.build_progress_report --out-dir "${BUILD}" >> "${BUILD}/build.log" 2>&1 &
BP=$!
(
  while kill -0 "${BP}" 2>/dev/null; do
    free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1)
    if [ -n "${free}" ] && [ "${free}" -lt "${MIN_FREE_MIB}" ]; then
      echo "GUARD: GPU has only ${free} MiB free (< ${MIN_FREE_MIB}); stopping the build to protect the running cell" >> "${BUILD}/build.log"
      kill -TERM -- "-${BP}" 2>/dev/null
      break
    fi
    sleep 5
  done
) &
wait "${BP}"
echo "exit=$?" >> "${BUILD}/build.log"

#!/usr/bin/env bash
# Stop overcrowded OneOPES jobs and relaunch one study per GPU on gl061.
#
# Layout (with cofolding-boltzmann DDP also on both GPUs):
#   GPU 0 — trypsin score-tempering (reverse-SDE, cross-gamma RE)
#   GPU 1 — chignolin cv-tempering (thermal RE + OPES explore)
#
# Chignolin+AMARO thermal is queued separately (scripts/queue_chignolin_amaro_oneopes.sh).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

STAMP="${STAMP:-$(date +%Y%m%d_%H%M%S)}"
SIGTERM_WAIT="${SIGTERM_WAIT:-45}"

_stop_pid() {
  local pid="$1"
  local label="$2"
  if [[ -z "${pid}" ]] || ! kill -0 "${pid}" 2>/dev/null; then
    return 0
  fi
  echo "Stopping ${label} (PID ${pid})..."
  kill -TERM "${pid}" 2>/dev/null || true
}

_stop_oneopes_matching() {
  local pattern="$1"
  local label="$2"
  local pid
  while read -r pid; do
    [[ -n "${pid}" ]] || continue
    _stop_pid "${pid}" "${label}:${pid}"
  done < <(pgrep -u "$(id -un)" -f "${pattern}" || true)
}

echo "=== Stopping existing tps-cofolding OneOPES studies ==="
for pf in \
  logs/oneopes/trypsin_explore_cuda0/study.pid \
  logs/oneopes/trypsin_explore_cuda1/study.pid \
  logs/oneopes/trypsin_score_tempering_cuda0/study.pid \
  logs/oneopes/chignolin_explore_cuda1/study.pid \
  logs/oneopes/chignolin_explore_amaro_thermal_cuda0/study.pid; do
  if [[ -f "${pf}" ]]; then
    _stop_pid "$(cat "${pf}")" "$(basename "$(dirname "${pf}")")"
  fi
done

_stop_oneopes_matching "tps_cofolding.evaluation.tps.studies.oneopes" "oneopes"

echo "Waiting ${SIGTERM_WAIT}s for graceful shutdown..."
sleep "${SIGTERM_WAIT}"

for pid in $(pgrep -u "$(id -un)" -f "tps_cofolding.evaluation.tps.studies.oneopes" || true); do
  echo "Force-killing lingering OneOPES PID ${pid}"
  kill -KILL "${pid}" 2>/dev/null || true
done

echo
echo "=== GPU state before relaunch ==="
nvidia-smi --query-gpu=index,memory.used,memory.total,utilization.gpu --format=csv

echo
echo "=== Launching GPU 0: trypsin score-tempering ==="
GPU=0 \
  OUTPUT="outputs/oneopes/trypsin_score_tempering_cuda0_${STAMP}" \
  LOG_DIR="logs/oneopes/trypsin_score_tempering_cuda0" \
  RESUME=never \
  bash scripts/run_trypsin_score_tempering_cuda0.sh

echo
echo "=== Launching GPU 1: chignolin cv-tempering ==="
GPU=1 \
  OUTPUT="outputs/oneopes/chignolin_explore_cuda1_${STAMP}" \
  LOG_DIR="logs/oneopes/chignolin_explore_cuda1" \
  RESUME=never \
  bash scripts/run_chignolin_oneopes_cuda1.sh

echo
echo "=== Relaunch complete ==="
nvidia-smi --query-compute-apps=gpu_bus_id,pid,used_gpu_memory,process_name --format=csv
echo
echo "Monitor:"
echo "  bash scripts/monitor_oneopes_study.sh logs/oneopes/trypsin_score_tempering_cuda0"
echo "  bash scripts/monitor_oneopes_study.sh logs/oneopes/chignolin_explore_cuda1"
echo "Queue chignolin+AMARO when GPU 0 is free:"
echo "  bash scripts/queue_chignolin_amaro_oneopes.sh"

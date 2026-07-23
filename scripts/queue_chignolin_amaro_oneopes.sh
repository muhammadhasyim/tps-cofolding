#!/usr/bin/env bash
# Launch chignolin AMARO production when GPU 0 or 1 is free (no OneOPES study PID).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

POLL_SEC="${POLL_SEC:-300}"

_gpu_busy() {
  local gpu="$1"
  local busy=0
  local pf pid
  for pf in \
    "logs/oneopes/trypsin_explore_cuda${gpu}/study.pid" \
    "logs/oneopes/trypsin_score_tempering_cuda${gpu}/study.pid" \
    "logs/oneopes/chignolin_explore_cuda${gpu}/study.pid" \
    "logs/oneopes/chignolin_explore_amaro_thermal_cuda${gpu}/study.pid"; do
    if [[ -f "${pf}" ]]; then
      pid="$(cat "${pf}")"
      if kill -0 "${pid}" 2>/dev/null; then
        busy=1
      fi
    fi
  done
  return "${busy}"
}

echo "Waiting for a free GPU to launch chignolin AMARO production..."
while true; do
  for GPU in 0 1; do
    if _gpu_busy "${GPU}"; then
      continue
    fi
    echo "GPU ${GPU} free — launching chignolin AMARO production"
    GPU="${GPU}" \
      OUTPUT="outputs/oneopes/chignolin_explore_amaro_thermal_cuda${GPU}" \
      LOG_DIR="logs/oneopes/chignolin_explore_amaro_thermal_cuda${GPU}" \
      bash scripts/run_chignolin_explore_amaro_cuda0.sh
    exit 0
  done
  sleep "${POLL_SEC}"
done

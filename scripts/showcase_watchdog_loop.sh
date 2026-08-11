#!/usr/bin/env bash
# Run a showcase watchdog every 30 minutes for 6 hours (12 ticks after initial run).
#
# MODE=prod (default) or MODE=noise; each track keeps its own logs and state.
#
# Usage:
#   nohup bash scripts/showcase_watchdog_loop.sh >> logs/showcase_watchdog_loop_prod.log 2>&1 &
#   MODE=noise nohup bash scripts/showcase_watchdog_loop.sh >> logs/showcase_watchdog_loop_noise.log 2>&1 &

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

MODE="${MODE:-prod}"
INTERVAL_SEC="${WATCHDOG_INTERVAL_SEC:-1800}"
DURATION_SEC="${WATCHDOG_DURATION_SEC:-21600}"
END=$((SECONDS + DURATION_SEC))
TICK=0

echo "[$(date -Is)] showcase_watchdog_loop start mode=${MODE} interval=${INTERVAL_SEC}s duration=${DURATION_SEC}s"

if [[ "${MODE}" == "noise" ]]; then
  PROMPT="Showcase noise (FDT) watchdog tick TICK: read logs/showcase_watchdog_noise.log and logs/showcase_watchdog_status_noise.json. Check pooled ESS/n via scripts/check_noise_showcase_ess.py; if a ladder is degenerate regenerate at target_kl=0.5, never widen the spacing. NEVER scancel score-tempering sp_ jobs, 15262054, or any gl048 job."
else
  PROMPT="Showcase prod watchdog tick TICK: read logs/showcase_watchdog_prod.log and logs/showcase_watchdog_status_prod.json. Check n_kernels, frac_supported, pace==10, no update_until freeze, ESS/n. NEVER scancel 15262054 or any gl048 job. Refresh kernel-STATE gallery via monitor_showcase.sh."
fi

while (( SECONDS < END )); do
  TICK=$((TICK + 1))
  echo "[$(date -Is)] AGENT_LOOP_TICK_showcase_${MODE} {\"tick\":${TICK},\"mode\":\"${MODE}\",\"prompt\":\"${PROMPT/TICK/${TICK}}\"}"
  MODE="${MODE}" WATCHDOG_TICK="${TICK}" bash scripts/showcase_watchdog.sh || true
  if (( SECONDS >= END )); then
    break
  fi
  sleep "${INTERVAL_SEC}"
done

echo "[$(date -Is)] showcase_watchdog_loop finished mode=${MODE} after ${TICK} ticks"

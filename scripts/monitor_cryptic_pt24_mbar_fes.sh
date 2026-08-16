#!/usr/bin/env bash
# Perpetually recompute r0–r2 MBAR FES for local cryptic PT24 runs every 100 rounds.
#
# Watches checkpoint steps (written every CHECKPOINT_INTERVAL rounds by
# run_local_cryptic_pt24.sh). When a run crosses the next 100-round boundary
# with a fresh all_replicas_cv_dump.json, runs batch_mbar_funnel_fes --r24-bundle.
#
# Usage:
#   bash scripts/monitor_cryptic_pt24_mbar_fes.sh
#   FES_INTERVAL=100 POLL_SEC=30 bash scripts/monitor_cryptic_pt24_mbar_fes.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/cryptic_pt24_local}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/cryptic_pt24_local}"
FES_INTERVAL="${FES_INTERVAL:-100}"
POLL_SEC="${POLL_SEC:-30}"
STATE_DIR="${STATE_DIR:-${LOG_ROOT}/mbar_monitor}"
mkdir -p "${STATE_DIR}"

RUN_DIRS=(
  "${OUT_ROOT}/boltz2/cryptic/opes_pt"
  "${OUT_ROOT}/confornet_phi/cryptic/opes_pt"
)

_step_from_latest() {
  local run_dir="$1"
  local latest="${run_dir}/checkpoints/LATEST"
  if [[ ! -f "${latest}" ]]; then
    echo 0
    return 0
  fi
  local gen
  gen="$(tr -d '[:space:]' < "${latest}")"
  if [[ "${gen}" =~ step_0*([0-9]+) ]]; then
    echo "${BASH_REMATCH[1]}"
  else
    echo 0
  fi
}

_last_processed() {
  local key="$1"
  local state_file="${STATE_DIR}/${key}.last"
  if [[ -f "${state_file}" ]]; then
    cat "${state_file}"
  else
    echo 0
  fi
}

_mark_processed() {
  local key="$1"
  local step="$2"
  echo "${step}" > "${STATE_DIR}/${key}.last"
}

_recompute_fes() {
  local run_dir="$1"
  local step="$2"
  local key
  key="$(echo "${run_dir}" | tr '/' '_')"
  echo "[$(date -Is)] MBAR r0–r2 @ step=${step} for ${run_dir}"
  if pixi run --frozen -e default python scripts/batch_mbar_funnel_fes.py \
    --run-dir "${run_dir}" \
    --epoch-group 0 \
    --max-replica 2 \
    --fes-clip-kbt 25 \
    --uq-overlay \
    >> "${STATE_DIR}/${key}.log" 2>&1; then
    _mark_processed "${key}" "${step}"
    echo "[$(date -Is)] OK step=${step} ${run_dir}"
  else
    echo "[$(date -Is)] FAIL step=${step} ${run_dir} (see ${STATE_DIR}/${key}.log)" >&2
  fi
}

echo "Cryptic PT24 MBAR monitor (interval=${FES_INTERVAL} rounds, poll=${POLL_SEC}s)"
echo "  runs: ${RUN_DIRS[*]}"
echo "  state: ${STATE_DIR}"

while true; do
  for run_dir in "${RUN_DIRS[@]}"; do
    if [[ ! -d "${run_dir}/checkpoints" ]]; then
      continue
    fi
    step="$(_step_from_latest "${run_dir}")"
    key="$(echo "${run_dir}" | tr '/' '_')"
    last="$(_last_processed "${key}")"
    target=$(( (step / FES_INTERVAL) * FES_INTERVAL ))
    if (( target > 0 && target > last )); then
      dump="${run_dir}/checkpoints/step_$(printf '%06d' "${target}")/all_replicas_cv_dump.json"
      if [[ ! -f "${dump}" ]]; then
        # Fall back to whatever LATEST points at once we have enough samples.
        latest_gen="$(tr -d '[:space:]' < "${run_dir}/checkpoints/LATEST" 2>/dev/null || true)"
        dump="${run_dir}/checkpoints/${latest_gen}/all_replicas_cv_dump.json"
      fi
      if [[ -f "${dump}" ]]; then
        _recompute_fes "${run_dir}" "${target}"
      fi
    fi
  done
  sleep "${POLL_SEC}"
done

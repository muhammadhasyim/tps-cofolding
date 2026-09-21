#!/usr/bin/env bash
# Periodic ablation Slurm health check (queue, failures, GPU util, resubmit).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
LOG="${ROOT}/logs/slurm/ablation_watch.log"
mkdir -p "${ROOT}/logs/slurm"
PIXI="pixi run --frozen -e default python"
PY="${ROOT}/.pixi/envs/default/bin/python"
JOB_NAME="${JOB_NAME:-ablation_5x11}"
END_EPOCH="${MONITOR_END_EPOCH:-$(date -d '2026-09-21 08:30:00' +%s 2>/dev/null || date -d 'today 08:30' +%s)}"

_ts() { date -Iseconds; }

_log() {
  echo "$(_ts) $*" | tee -a "${LOG}"
}

_checkpoint_freshness() {
  local idx="$1"
  local exports
  if [[ ! -x "${PY}" ]]; then
    echo "no_python"
    return 0
  fi
  exports="$("${PY}" "${ROOT}/scripts/ablation_matrix.py" --index "${idx}" --export-shell 2>/dev/null)" || {
    echo "decode_fail"
    return 0
  }
  # shellcheck disable=SC1090
  eval "${exports}"
  local out_dir="${OUTPUT:-}"
  if [[ -z "${out_dir}" ]]; then
    echo "no_output"
    return 0
  fi
  if [[ "${out_dir}" != /* ]]; then
    out_dir="${ROOT}/${out_dir}"
  fi
  local latest="${out_dir}/checkpoints/LATEST"
  if [[ ! -f "${latest}" ]]; then
    echo "no_ckpt"
    return 0
  fi
  local step_dir
  step_dir="$(tr -d '[:space:]' < "${latest}")"
  local stamp="${out_dir}/checkpoints/${step_dir}/manifest.json"
  if [[ -f "${stamp}" ]]; then
    stat -c '%Y' "${stamp}" 2>/dev/null || echo "ok"
  else
    stat -c '%Y' "${latest}" 2>/dev/null || echo "ok"
  fi
}

_resubmit_pending() {
  if [[ "${AUTO_RESUBMIT:-1}" != "1" ]]; then
    return 0
  fi
  _log "AUTO_RESUBMIT: running submit_ablation_matrix.sh"
  if bash "${ROOT}/scripts/slurm/submit_ablation_matrix.sh" >>"${LOG}" 2>&1; then
    _log "AUTO_RESUBMIT: submit OK"
  else
    _log "AUTO_RESUBMIT: submit failed (see log)"
  fi
}

tick() {
  _log "=== ablation watch tick ==="
  _log "now=$(_ts) end_epoch=${END_EPOCH}"

  local running pending
  running="$(squeue -u "${USER}" -h -n "${JOB_NAME}" -t RUNNING 2>/dev/null | wc -l | tr -d ' ')"
  pending="$(squeue -u "${USER}" -h -n "${JOB_NAME}" -t PENDING 2>/dev/null | wc -l | tr -d ' ')"
  _log "ablation running=${running} pending=${pending}"

  while read -r jid elapsed _nodes nodelist; do
    [[ -z "${jid}" ]] && continue
    idx="${jid#*_}"
    idx="${idx%%_*}"
    fresh="$(_checkpoint_freshness "${idx}")"
    _log "  RUN ${jid} idx=${idx} elapsed=${elapsed} node=${nodelist} ckpt_mtime=${fresh}"
  done < <(squeue -u "${USER}" -h -n "${JOB_NAME}" -t RUNNING -o '%.18i %.10M %.6D %N' 2>/dev/null)

  local since
  since="$(date -d '2 hours ago' +%Y-%m-%dT%H:%M:%S 2>/dev/null || date -u -d '2 hours ago' +%Y-%m-%dT%H:%M:%S)"
  local failed
  failed="$(sacct -u "${USER}" -S "${since}" -n -X --format=JobIDRaw,State,ExitCode,JobName 2>/dev/null \
    | awk -v n="${JOB_NAME}" '$4 ~ n && $2 ~ /FAILED|TIMEOUT|NODE_FAIL/ {print}' || true)"
  if [[ -n "${failed}" ]]; then
    _log "recent failures (2h):"
    while read -r line; do
      [[ -z "${line}" ]] && continue
      _log "  ${line}"
      local task="${line%% *}"
      local err="${ROOT}/logs/slurm/ablation_${task}.err"
      if [[ -f "${err}" ]]; then
        _log "    err_tail: $(tail -1 "${err}" | tr '\n' ' ')"
      fi
    done <<<"${failed}"
    _resubmit_pending
  fi

  if [[ "${running}" == "0" && "${pending}" == "0" ]]; then
    _log "WARN: no ablation jobs running or pending"
    _resubmit_pending
  fi

  _refresh_convergence_figures
}

_refresh_convergence_figures() {
  if [[ "${AUTO_PLOT_CONVERGENCE:-1}" != "1" ]]; then
    return 0
  fi
  if [[ ! -x "${PY}" ]]; then
    _log "AUTO_PLOT_CONVERGENCE: skip (no ${PY})"
    return 0
  fi
  local out="${ROOT}/outputs/ablation_5x11/convergence_figures"
  if "${PY}" "${ROOT}/scripts/plot_ablation_opes_convergence.py" \
    --auto-refresh --out-dir "${out}" >>"${LOG}" 2>&1; then
    _log "AUTO_PLOT_CONVERGENCE: refresh OK (see plot script stdout in log)"
  else
    _log "AUTO_PLOT_CONVERGENCE: refresh failed"
  fi
}

if [[ "$(date +%s)" -ge "${END_EPOCH}" ]]; then
  _log "monitor end time reached; single tick only"
  tick
  exit 0
fi

tick

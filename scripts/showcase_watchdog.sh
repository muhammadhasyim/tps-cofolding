#!/usr/bin/env bash
# Autonomous showcase watchdog for one track.
#
# MODE=prod  (default) score tempering: sp_* under outputs/showcase_prod
# MODE=noise           variance/FDT:    sp_nt_* under outputs/showcase_noise_prod
#
# The two tracks run concurrently and are strictly partitioned: a watchdog in
# one mode never inspects, resubmits, or cancels the other's jobs.
#
# CRITICAL SAFETY: never cancel job 15262054 (gl048) or 15569008 (wrap/gl003)
# (interactive session host). Cancelling is opt-in via WATCHDOG_ALLOW_SCANCEL=1
# and even then is restricted to this track's own QOS-blocked job names.
#
# Usage (from repo root):
#   bash scripts/showcase_watchdog.sh
#   MODE=noise bash scripts/showcase_watchdog.sh
#   WATCHDOG_TICK=3 MODE=noise bash scripts/showcase_watchdog.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

MODE="${MODE:-prod}"
case "${MODE}" in
  prod)  TREE="outputs/showcase_prod";       PREFIX="sp";    SUBMIT="scripts/slurm/submit_showcase_prod.sh" ;;
  noise) TREE="outputs/showcase_noise_prod"; PREFIX="sp_nt"; SUBMIT="scripts/slurm/submit_showcase_noise_prod.sh" ;;
  *) echo "unknown MODE=${MODE}; expected prod or noise" >&2; exit 2 ;;
esac

mkdir -p logs "outputs/analysis/fes_qc/$(basename "${TREE}")"

TICK="${WATCHDOG_TICK:-0}"
STAMP="$(date -Is)"
LOG="${ROOT}/logs/showcase_watchdog_${MODE}.log"
STATUS="${ROOT}/logs/showcase_watchdog_status_${MODE}.json"
STATE="${ROOT}/logs/showcase_watchdog_state_${MODE}.json"
DRY="${WATCHDOG_DRY_RUN:-0}"
DO_FES="${WATCHDOG_FES:-1}"
DO_RESUBMIT="${WATCHDOG_RESUBMIT:-1}"
# Off by default. The queue holds preserved score-tempering jobs that must
# survive; a blanket cancel of QOS-blocked pending jobs would take them out.
ALLOW_SCANCEL="${WATCHDOG_ALLOW_SCANCEL:-0}"

# Hard denylist — session-hosting job/node.
DENY_JOBIDS=("15262054" "15569008")
DENY_NODES=("gl048" "gl003")

_log() { echo "[${STAMP}] tick=${TICK} $*" | tee -a "${LOG}"; }

_is_denied() {
  local jid="$1"
  local node="$2"
  for d in "${DENY_JOBIDS[@]}"; do
    [[ "${jid}" == "${d}" ]] && return 0
  done
  for n in "${DENY_NODES[@]}"; do
    [[ "${node}" == *"${n}"* ]] && return 0
  done
  return 1
}

_log "=== watchdog cycle start (mode=${MODE} tree=${TREE} prefix=${PREFIX}_) ==="
_log "hostname=$(hostname) deny_jobs=${DENY_JOBIDS[*]} deny_nodes=${DENY_NODES[*]} allow_scancel=${ALLOW_SCANCEL}"

# Match this track only: '^sp_' would also swallow every 'sp_nt_' job.
NAME_RE="^${PREFIX}_(boltz2|confornet_phi)_"

squeue -u "${USER}" -o '%.18i %.12P %.40j %.2t %.10M %R' \
  | grep -E "${PREFIX}_|JOBID" >> "${LOG}" 2>&1 || true

RUNNING="$(squeue -u "${USER}" -h -o '%j' 2>/dev/null | grep -cE "${NAME_RE}" || true)"
RUNNING="${RUNNING:-0}"
_log "running_${MODE}=${RUNNING}"

WATCHDOG_STAMP="${STAMP}" WATCHDOG_TICK="${TICK}" WATCHDOG_RUNNING="${RUNNING}" \
  WATCHDOG_MODE="${MODE}" \
  WATCHDOG_STATUS_OUT="${STATUS}.tmp" \
  pixi run --frozen python scripts/showcase_watchdog_status.py >> "${LOG}" 2>&1
mv "${STATUS}.tmp" "${STATUS}"

GATE_FAIL="$(pixi run --frozen python -c "import json;print(len(json.load(open('${STATUS}')).get('gate_failures',[])))" 2>/dev/null || echo 0)"
GATE_WARN="$(pixi run --frozen python -c "import json;print(len(json.load(open('${STATUS}')).get('gate_warnings',[])))" 2>/dev/null || echo 0)"
_log "gates: fail=${GATE_FAIL} warn=${GATE_WARN}"

if [[ "${DO_RESUBMIT}" == "1" ]]; then
  NEED="$(pixi run --frozen python -c "import json;print(len(json.load(open('${STATUS}'))['needs_resubmit']))" 2>/dev/null || echo 0)"
  QOS_N="$(pixi run --frozen python -c "import json;print(len(json.load(open('${STATUS}'))['pending_qos_blocked']))" 2>/dev/null || echo 0)"
  if [[ "${NEED}" -gt 0 ]] || [[ "${QOS_N}" -gt 3 ]]; then
    _log "auto-resubmit: need=${NEED} qos_blocked=${QOS_N}"
    export SLURM_PARTITION=l40s_public,h200_public
    export SLURM_TRAIN_GRES=gpu:1
    export SLURM_QOS=gpu48
    if [[ "${DRY}" != "1" ]]; then
      if [[ "${QOS_N}" -gt 3 && "${ALLOW_SCANCEL}" == "1" ]]; then
        # Only this track's own QOS-blocked jobs, and never a denylisted one.
        while read -r jid jname reason; do
          if ! [[ "${jname}" =~ ${NAME_RE} ]]; then
            continue
          fi
          node="$(squeue -j "${jid}" -h -o '%R' 2>/dev/null || true)"
          if _is_denied "${jid}" "${node}"; then
            _log "SKIP scancel denylist jid=${jid} node=${node}"
            continue
          fi
          if [[ "${reason}" == *QOS* ]]; then
            _log "scancel qos-blocked ${jid} (${jname})"
            scancel "${jid}" 2>>"${LOG}" || true
          fi
        done < <(squeue -u "${USER}" -t PENDING -h -o '%i %j %R')
      elif [[ "${QOS_N}" -gt 3 ]]; then
        _log "qos_blocked=${QOS_N} but scancel disabled (WATCHDOG_ALLOW_SCANCEL=0)"
      fi
      WATCHDOG_STATUS_PATH="${STATUS}" WATCHDOG_SUBMIT="${SUBMIT}" \
        pixi run --frozen python - <<'PY' >> "${LOG}" 2>&1
import json, os, subprocess
from pathlib import Path

status = json.loads(Path(os.environ["WATCHDOG_STATUS_PATH"]).read_text())
submit = os.environ["WATCHDOG_SUBMIT"]
mode = status.get("mode", "prod")
seen = set()
for item in status.get("needs_resubmit", []):
    key = (item["model"], item["target"])
    if key in seen:
        continue
    seen.add(key)
    model, target = item["model"], item["target"]
    cell = next(
        (c["path"] for c in status["cells"] if c["model"] == model and c["target"] == target),
        None,
    )
    if cell and Path(cell).joinpath("cell_meta.json").is_file():
        meta = json.loads(Path(cell, "cell_meta.json").read_text())
        meta["status"] = "pending_resubmit"
        meta.pop("failed_unix", None)
        Path(cell, "cell_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    # Score track resumes boltz2/chignolin from prod_cuda1; noise cells are
    # always fresh, and their submit script has no such special case.
    resume = (
        "auto" if (mode == "prod" and model == "boltz2" and target == "chignolin") else "never"
    )
    cmd = f"RESUME={resume} TARGETS='{target}' MODELS='{model}' bash {submit}"
    print(f"RESUBMIT[{mode}] {model}/{target}: {cmd}")
    subprocess.run(["bash", "-lc", cmd], check=False)
PY
    else
      _log "DRY_RUN: would resubmit need=${NEED}"
    fi
  fi
fi

if [[ "${DO_FES}" == "1" ]]; then
  PREV_STEPS="{}"
  if [[ -f "${STATE}" ]]; then
    PREV_STEPS="$(pixi run --frozen python -c "import json;print(json.dumps(json.load(open('${STATE}')).get('steps',{})))" 2>/dev/null || echo '{}')"
  fi
  ADVANCED="$(WATCHDOG_PREV="${PREV_STEPS}" WATCHDOG_TREE="${TREE}" \
    WATCHDOG_MODE="${MODE}" WATCHDOG_STATE_PATH="${STATE}" \
    pixi run --frozen python - <<'PY'
import json, os, re
from pathlib import Path

prev = json.loads(os.environ.get("WATCHDOG_PREV", "{}"))
tree = os.environ["WATCHDOG_TREE"]
step_re = re.compile(r"step_0*(\d+)")
advanced = False
steps = {}


def _step(cell: Path) -> int:
    latest = cell / "checkpoints" / "LATEST"
    if latest.is_file():
        m = step_re.search(latest.read_text().strip())
        if m:
            return int(m.group(1))
    return 0


for p in Path(tree).glob("*/*/opes_pt"):
    steps[str(p)] = _step(p)
    if steps[str(p)] > prev.get(str(p), 0) + 4999:
        advanced = True
# The score track's boltz2/chignolin cell lives in the prod_cuda1 tree.
if os.environ.get("WATCHDOG_MODE") == "prod":
    p = Path("outputs/oneopes/chignolin_score_tempering_prod_cuda1")
    if p.is_dir():
        steps[str(p)] = _step(p)
        if steps[str(p)] > prev.get(str(p), 0) + 4999:
            advanced = True
print("yes" if advanced else "no")
Path(os.environ["WATCHDOG_STATE_PATH"]).write_text(
    json.dumps({"steps": steps}, indent=2) + "\n"
)
PY
)"
  GALLERY="outputs/analysis/fes_qc/$(basename "${TREE}")/fes_kernel_state_gallery.png"
  if [[ "${ADVANCED}" == "yes" ]] || [[ ! -f "${GALLERY}" ]]; then
    _log "FES refresh (kernel-STATE primary)"
    if [[ "${DRY}" != "1" ]]; then
      if [[ "${MODE}" == "prod" ]]; then
        bash scripts/monitor_showcase.sh >> "${LOG}" 2>&1 || _log "FES refresh errors (continuing)"
      else
        # Variance ladders live or die on pooled weight quality, so the noise
        # track's periodic check is the ESS gate rather than the FES gallery.
        pixi run --frozen python scripts/check_noise_showcase_ess.py --root "${TREE}" \
          >> "${LOG}" 2>&1 || _log "ESS gate errors (continuing)"
      fi
    fi
  else
    _log "FES skip (no step advance)"
  fi
fi

if [[ "${MODE}" == "noise" ]]; then
  RETUNE="$(pixi run --frozen python scripts/check_noise_showcase_ess.py \
    --root "${TREE}" --json 2>/dev/null \
    | pixi run --frozen python -c "import json,sys;print(json.load(sys.stdin).get('retune_command') or '')" \
    2>/dev/null || echo '')"
  if [[ -n "${RETUNE}" ]]; then
    _log "LADDER DEGENERATE: regenerate at a tighter per-rung budget: ${RETUNE}"
  fi
fi

_log "=== watchdog cycle end ==="

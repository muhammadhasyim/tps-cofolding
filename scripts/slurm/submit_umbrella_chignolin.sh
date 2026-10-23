#!/usr/bin/env bash
# Submit one campaign per umbrella window of a ladder written by
# scripts/umbrella_campaigns.py (see scripts/analyze_umbrella_mbar.py for the
# MBAR analysis once the windows have run).
#
#   bash scripts/slurm/submit_umbrella_chignolin.sh
#   DRY_RUN=1 bash scripts/slurm/submit_umbrella_chignolin.sh
#   N_ROUNDS=500 OUT_ROOT=outputs/umbrella_chignolin_pilot bash scripts/slurm/submit_umbrella_chignolin.sh
#
# Env: LADDER_DIR, OUT_ROOT, N_ROUNDS (2000), SHOOT_BATCH (148), QOS (unset: the
# campaign script's own gpu168 pool, which has the 7-day wall time),
# WINDOWS (space-separated indices; default all), DRY_RUN=1 to only print.
# A window whose output already holds a checkpoint is resumed by the campaign
# script (RESUME=auto); windows already queued under the same job name are skipped.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p logs/slurm

LADDER_DIR="${LADDER_DIR:-data/campaigns/studies/umbrella_chignolin}"
OUT_ROOT="${OUT_ROOT:-outputs/umbrella_chignolin}"
N_ROUNDS="${N_ROUNDS:-2000}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
QOS="${QOS:-}"
DRY_RUN="${DRY_RUN:-0}"
JOB_PREFIX="${JOB_PREFIX:-umb_chig}"

[[ -f "${LADDER_DIR}/ladder.yaml" ]] || {
  echo "missing ${LADDER_DIR}/ladder.yaml; run scripts/umbrella_campaigns.py first" >&2
  exit 1
}

mapfile -t WINDOW_LINES < <(python3 - "${LADDER_DIR}/ladder.yaml" <<'PY'
import sys, yaml
for w in yaml.safe_load(open(sys.argv[1]))["windows"]:
    print(w["index"], w["yaml"], w["output"])
PY
)

queued="$(squeue -u "${USER}" -h -o '%j' 2>/dev/null || true)"
submitted=0
for line in "${WINDOW_LINES[@]}"; do
  read -r idx yaml_name out_name <<<"${line}"
  if [[ -n "${WINDOWS:-}" && " ${WINDOWS} " != *" ${idx} "* ]]; then
    continue
  fi
  name="${JOB_PREFIX}_w$(printf '%02d' "${idx}")"
  if grep -qx "${name}" <<<"${queued}"; then
    echo "skip (queued) ${name}"
    continue
  fi
  cmd=(sbatch --parsable --job-name="${name}"
       ${QOS:+--qos="${QOS}"}
       --export="ALL,YAML=${LADDER_DIR}/${yaml_name},OUTPUT=${OUT_ROOT}/${out_name},N_ROUNDS=${N_ROUNDS},SHOOT_BATCH=${SHOOT_BATCH}"
       scripts/slurm/run_oneopes_campaign.slurm)
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY_RUN:'; printf ' %q' "${cmd[@]}"; printf '\n'
  else
    jid="$("${cmd[@]}")"
    echo "submitted ${name} -> ${jid}"
  fi
  submitted=$((submitted + 1))
done
echo "${submitted} window job(s) $([[ "${DRY_RUN}" == "1" ]] && echo planned || echo submitted); output root ${OUT_ROOT}"

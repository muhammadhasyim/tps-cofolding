#!/usr/bin/env bash
# Submit tempering pilot cells, one GPU job per cell, and the analysis job
# that reads them.
#
# A cell is an unbiased thermal ladder with no exchange, at one noise floor
# and one tilt direction (scripts/generate_tempering_pilot_campaigns.py).
# Stage 1 is chignolin, with the legacy control when the drift direction is
# among the directions; stage 2 is mek1.
#
# The jobs import the package from the checkout this script sits in
# (CODE_ROOT), which may be a git worktree, and take the pixi environment,
# model weights and prep caches from RUN_ROOT: CODE_ROOT itself if it has a
# pixi environment, else the main checkout of the same repository.
#
# This script only submits; it cancels nothing.
#
# Usage:
#   DRY_RUN=1 bash scripts/slurm/submit_tempering_pilot.sh
#   STAGE=2 DIRECTIONS="drift bandpass" FLOORS="0 0p3" bash scripts/slurm/submit_tempering_pilot.sh
#
# Env: STAGE (1), DIRECTIONS (drift), FLOORS ("0 0p1 0p3 1"), N_ROUNDS (8),
# ANALYSIS (1: submit the analysis job after the cells), RUN_ROOT, OUT_ROOT
# (RUN_ROOT/outputs/tempering_pilot), TIME_LIMIT (04:00:00), SLURM_ACCOUNT,
# SLURM_PARTITION, SLURM_QOS (gpu48), JOB_PREFIX (tp), DRY_RUN (0).

set -euo pipefail

CODE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
if [[ -z "${RUN_ROOT:-}" ]]; then
  if [[ -d "${CODE_ROOT}/.pixi/envs/default" ]]; then
    RUN_ROOT="${CODE_ROOT}"
  else
    common="$(git -C "${CODE_ROOT}" rev-parse --path-format=absolute --git-common-dir)"
    RUN_ROOT="$(dirname "${common}")"
  fi
fi

STAGE="${STAGE:-1}"
# shellcheck disable=SC2206
DIRECTIONS=(${DIRECTIONS:-drift})
# shellcheck disable=SC2206
FLOORS=(${FLOORS:-0 0p1 0p3 1})
N_ROUNDS="${N_ROUNDS:-8}"
ANALYSIS="${ANALYSIS:-1}"
OUT_ROOT="${OUT_ROOT:-${RUN_ROOT}/outputs/tempering_pilot}"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
JOB_PREFIX="${JOB_PREFIX:-tp}"
DRY_RUN="${DRY_RUN:-0}"
CAMPAIGNS="${CODE_ROOT}/data/campaigns/studies/tempering_pilot"
RUN_SCRIPT="${CODE_ROOT}/scripts/slurm/run_oneopes_campaign.slurm"
ANALYSIS_SCRIPT="${CODE_ROOT}/scripts/slurm/run_tempering_pilot_analysis.slurm"

case "${STAGE}" in
  1) TARGET="chignolin" ;;
  2) TARGET="mek1_fzc" ;;
  *) echo "STAGE must be 1 (chignolin) or 2 (mek1); got ${STAGE}" >&2; exit 2 ;;
esac

cells=()
for direction in "${DIRECTIONS[@]}"; do
  for floor in "${FLOORS[@]}"; do
    cells+=("oneopes_${TARGET}_pilot_${direction}_floor${floor}")
  done
done
if [[ "${STAGE}" == "1" && " ${DIRECTIONS[*]} " == *" drift "* ]]; then
  cells+=("oneopes_${TARGET}_pilot_legacy_control")
fi
for cell in "${cells[@]}"; do
  if [[ ! -f "${CAMPAIGNS}/${cell}.yaml" ]]; then
    echo "no campaign ${CAMPAIGNS}/${cell}.yaml; floors are written 0, 0p1, 0p3, 1" >&2
    exit 2
  fi
done

if [[ "${DRY_RUN}" != "1" ]]; then
  # Jobs inherit PATH, and the job script needs pixi on it.
  if ! command -v pixi >/dev/null 2>&1; then
    for candidate in "${RUN_ROOT}/.pixi-home/bin" "$(dirname "${RUN_ROOT}")/.pixi/bin" "${HOME}/.pixi/bin"; do
      if [[ -x "${candidate}/pixi" ]]; then
        export PATH="${candidate}:${PATH}"
        break
      fi
    done
  fi
  command -v pixi >/dev/null 2>&1 || { echo "pixi is not on PATH; the jobs would fail" >&2; exit 2; }
  mkdir -p "${RUN_ROOT}/logs/slurm" "${OUT_ROOT}"
fi

_submit() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY_RUN: sbatch' >&2
    printf ' %q' "$@" >&2
    printf '\n' >&2
    printf '%s\n' "DRY_RUN_JOBID"
  else
    sbatch --parsable "$@"
  fi
}

_queued() {
  [[ "${DRY_RUN}" == "1" ]] && return 1
  squeue -u "${USER}" -h -n "$1" 2>/dev/null | grep -q .
}

echo "Tempering pilot stage ${STAGE} (${TARGET})"
echo "  directions=${DIRECTIONS[*]}  floors=${FLOORS[*]}  n_rounds=${N_ROUNDS}"
echo "  code=${CODE_ROOT}"
echo "  environment and caches=${RUN_ROOT}"
echo "  outputs=${OUT_ROOT}"
echo "  partition=${PARTITION}  qos=${QOS}  time=${TIME_LIMIT}"

jobids=()
analysed=()
for cell in "${cells[@]}"; do
  yaml="${CAMPAIGNS}/${cell}.yaml"
  out="${OUT_ROOT}/${cell}"
  job="${JOB_PREFIX}_${cell#oneopes_}"
  analysed+=("${cell}")
  # Structures are dumped under checkpoints/ every round, the checkpoint only
  # after the last; a killed job leaves the directory without a checkpoint.
  if compgen -G "${out}/checkpoints/step_*/rank_*/state.pt" >/dev/null; then
    echo "  skip (finished) ${cell}"
    continue
  fi
  if _queued "${job}"; then
    echo "  skip (queued) ${cell}"
    continue
  fi
  # One batch holds every walker of the cell.
  shoot_batch="$(awk '$1 == "n_walkers:" {total += $2} END {print total}' "${yaml}")"
  jobid="$(_submit \
    --job-name="${job}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --qos="${QOS}" \
    --time="${TIME_LIMIT}" \
    --output="${RUN_ROOT}/logs/slurm/%x_%j.out" \
    --export=ALL,RUN_ROOT="${RUN_ROOT}",CODE_ROOT="${CODE_ROOT}",YAML="${yaml}",OUTPUT="${out}",N_ROUNDS="${N_ROUNDS}",CHECKPOINT_INTERVAL="${N_ROUNDS}",STRUCTURE_DUMP_INTERVAL=1,CHECKPOINT_KEEP_LAST=1,RESUME=auto,SHOOT_BATCH="${shoot_batch}" \
    "${RUN_SCRIPT}")"
  echo "  ${cell} -> ${jobid}  shoot_batch=${shoot_batch}"
  jobids+=("${jobid}")
done

if [[ "${ANALYSIS}" == "1" && "${#analysed[@]}" -gt 0 ]]; then
  dependency=()
  if [[ "${#jobids[@]}" -gt 0 ]]; then
    dependency=(--dependency="afterany:$(IFS=:; echo "${jobids[*]}")")
  fi
  # Commas separate --export entries, so the cell list is space separated.
  jobid="$(_submit \
    --job-name="${JOB_PREFIX}_analysis_${TARGET}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --qos="${QOS}" \
    --time="${ANALYSIS_TIME_LIMIT:-02:00:00}" \
    --output="${RUN_ROOT}/logs/slurm/%x_%j.out" \
    "${dependency[@]}" \
    --export=ALL,RUN_ROOT="${RUN_ROOT}",CODE_ROOT="${CODE_ROOT}",OUT_ROOT="${OUT_ROOT}",CELLS="${analysed[*]}" \
    "${ANALYSIS_SCRIPT}")"
  echo "  analysis -> ${jobid}"
fi
echo "submitted ${#jobids[@]} cell job(s)"

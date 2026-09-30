#!/usr/bin/env bash
# Submit tempering pilot cells, one GPU job per cell, and the analysis job
# that reads them.
#
# The study samples with AF3 Algorithm 18 on every arm. A cell is an unbiased
# ladder with no exchange (scripts/generate_tempering_pilot_campaigns.py):
#   noise  the base rung and five noise rungs (preset thermal, beta 0.9 .. 0.5),
#          one cell per gate;
#   tilt   the base rung and four tilt rungs (preset score, shifts -0.05 ..
#          -0.3), one cell per direction (pv = prefix_velocity, pns =
#          pre_noise_score) and gate.
# A gate is g0 (none) or g3 (band gate: the change is off below sigma = 3 A).
# Stage 1 is chignolin, stage 2 is mek1; both run 148 walkers per cell.
#
# The jobs import the package from the checkout this script sits in
# (CODE_ROOT), which may be a linked worktree, and take the pixi environment,
# model weights and prep caches from RUN_ROOT: CODE_ROOT itself if it has a
# pixi environment, else the main checkout of the same repository.
#
# This script only submits; it cancels nothing.
#
# Usage:
#   DRY_RUN=1 bash scripts/slurm/submit_tempering_pilot.sh
#   STAGE=2 KNOBS=tilt GATES=g3 bash scripts/slurm/submit_tempering_pilot.sh
#
# Env: STAGE (1), KNOBS ("noise tilt"), GATES ("g0 g3"), DIRS (tilt directions,
# "pv pns"), N_ROUNDS (8), ANALYSIS (1: submit the analysis job after the
# cells), RUN_ROOT, OUT_ROOT (RUN_ROOT/outputs/tempering_pilot_af3),
# TIME_LIMIT (04:00:00), SLURM_ACCOUNT, SLURM_PARTITION, SLURM_QOS (gpu48),
# JOB_PREFIX (tp), DRY_RUN (0).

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
KNOBS=(${KNOBS:-noise tilt})
# shellcheck disable=SC2206
GATES=(${GATES:-g0 g3})
# shellcheck disable=SC2206
DIRS=(${DIRS:-pv pns})
N_ROUNDS="${N_ROUNDS:-8}"
ANALYSIS="${ANALYSIS:-1}"
OUT_ROOT="${OUT_ROOT:-${RUN_ROOT}/outputs/tempering_pilot_af3}"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-04:00:00}"
JOB_PREFIX="${JOB_PREFIX:-tp}"
DRY_RUN="${DRY_RUN:-0}"
CAMPAIGNS="${CODE_ROOT}/data/campaigns/studies/tempering_pilot"
MANIFEST="${CAMPAIGNS}/pilot_manifest.json"
RUN_SCRIPT="${CODE_ROOT}/scripts/slurm/run_oneopes_campaign.slurm"
ANALYSIS_SCRIPT="${CODE_ROOT}/scripts/slurm/run_tempering_pilot_analysis.slurm"

case "${STAGE}" in
  1) TARGET="chignolin" ;;
  2) TARGET="mek1_fzc" ;;
  *) echo "STAGE must be 1 (chignolin) or 2 (mek1); got ${STAGE}" >&2; exit 2 ;;
esac

for gate in "${GATES[@]}"; do
  [[ "${gate}" == "g0" || "${gate}" == "g3" ]] || { echo "GATES entries are g0 or g3; got ${gate}" >&2; exit 2; }
done
for dir in "${DIRS[@]}"; do
  [[ "${dir}" == "pv" || "${dir}" == "pns" ]] || { echo "DIRS entries are pv or pns; got ${dir}" >&2; exit 2; }
done
cells=()
for knob in "${KNOBS[@]}"; do
  case "${knob}" in
    noise)
      for gate in "${GATES[@]}"; do
        cells+=("oneopes_${TARGET}_pilot_af3_noise_nodir_${gate}_all")
      done ;;
    tilt)
      for dir in "${DIRS[@]}"; do
        for gate in "${GATES[@]}"; do
          cells+=("oneopes_${TARGET}_pilot_af3_tilt_${dir}_${gate}_all")
        done
      done ;;
    *) echo "KNOBS entries are noise or tilt; got ${knob}" >&2; exit 2 ;;
  esac
done
for cell in "${cells[@]}"; do
  if [[ ! -f "${CAMPAIGNS}/${cell}.yaml" ]]; then
    echo "no campaign ${CAMPAIGNS}/${cell}.yaml; regenerate with scripts/generate_tempering_pilot_campaigns.py" >&2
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
echo "  knobs=${KNOBS[*]}  gates=${GATES[*]}  tilt directions=${DIRS[*]}  n_rounds=${N_ROUNDS}"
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
    --export=ALL,RUN_ROOT="${RUN_ROOT}",CODE_ROOT="${CODE_ROOT}",OUT_ROOT="${OUT_ROOT}",MANIFEST="${MANIFEST}",CELLS="${analysed[*]}" \
    "${ANALYSIS_SCRIPT}")"
  echo "  analysis -> ${jobid}"
fi
echo "submitted ${#jobids[@]} cell job(s)"

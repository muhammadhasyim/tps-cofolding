#!/usr/bin/env bash
# Submit the 5-method × 11-target OneOPES ablation as a Slurm array.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_ablation_matrix.sh
#   DRY_RUN=1 bash scripts/slurm/submit_ablation_matrix.sh
#   ARRAY_THROTTLE=4 N_ROUNDS=10000 bash scripts/slurm/submit_ablation_matrix.sh
# Default throttle is 55 (full 0-54 matrix). Set ARRAY_THROTTLE=0 for no %N cap.
#
# MODE=smoke runs every cell for a handful of rounds with both writer cadences
# forced down, so scripts/check_ablation_artifacts.py has a tree to assert
# against before the production matrix spends ~120 GPU-days:
#   MODE=smoke bash scripts/slurm/submit_ablation_matrix.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
# Any pool the account can use (override with SLURM_PARTITION=single_part if needed).
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
# Empty SLURM_QOS omits --qos so Slurm picks the partition default (multi-pool submit).
QOS="${SLURM_QOS-}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
DRY_RUN="${DRY_RUN:-0}"
MODE="${MODE:-prod}"
case "${MODE}" in
  # Defaults must match run_oneopes_ablation_array.slurm's own MODE table, or
  # the wrapper's N_ROUNDS would silently override the smoke preset and the
  # short run would become a 10,000-round one.
  prod)
    # Run set 3 (AF3 Algorithm 18 on every arm) has its own root; sets 1 and 2 stay put.
    OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/ablation_5x11_af3}"
    N_ROUNDS="${N_ROUNDS:-10000}"
    RESUME="${RESUME:-auto}"
    ;;
  smoke)
    OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/ablation_smoke}"
    N_ROUNDS="${N_ROUNDS:-20}"
    # A smoke cell is meant to be a clean short rollout, and its cadence
    # overrides put it on a different compatibility fingerprint anyway.
    RESUME="${RESUME:-never}"
    export CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-2}"
    export STRUCTURE_DUMP_INTERVAL="${STRUCTURE_DUMP_INTERVAL:-2}"
    ;;
  *)
    echo "ERROR: unknown MODE=${MODE}; expected prod or smoke" >&2
    exit 1
    ;;
esac
SEED="${SEED:-20260724}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-1}"
ARRAY_THROTTLE="${ARRAY_THROTTLE:-55}"
JOB_NAME="${JOB_NAME:-ablation_5x11}"
SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_ablation_array.slurm"
PIXI="pixi run --frozen -e default python"

_submit() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch $*" >&2
    printf '%s\n' "DRY_RUN_JOBID"
  else
    sbatch --parsable "$@"
  fi
}

_cell_done() {
  local cell="$1"
  local target_rounds="$2"
  if [[ -f "${cell}/cell_meta.json" ]]; then
    if grep -q '"status": "done"' "${cell}/cell_meta.json" 2>/dev/null; then
      return 0
    fi
  fi
  local latest="${cell}/checkpoints/LATEST"
  if [[ -f "${latest}" ]]; then
    local step
    step="$(tr -d '[:space:]' < "${latest}" || true)"
    if [[ "${step}" =~ step_0*([0-9]+) ]]; then
      local n="${BASH_REMATCH[1]}"
      n=$((10#${n}))
      if (( n >= target_rounds )); then
        return 0
      fi
    fi
  fi
  return 1
}

_queued_indices() {
  local raw
  raw="$(squeue -u "${USER}" -h -n "${JOB_NAME}" -o '%i' 2>/dev/null || true)"
  if [[ -z "${raw}" ]]; then
    return 0
  fi
  printf '%s\n' "${raw}" | ${PIXI} "${ROOT}/scripts/ablation_matrix.py" --parse-squeue
}

QUEUED_CACHE="$(_queued_indices || true)"

_cell_queued() {
  local index="$1"
  [[ -z "${QUEUED_CACHE}" ]] && return 1
  for qid in ${QUEUED_CACHE}; do
    if [[ "${qid}" == "${index}" ]]; then
      return 0
    fi
  done
  return 1
}

echo "5-method x 11-target ablation matrix"
echo "  mode=${MODE}  n_rounds=${N_ROUNDS}  resume=${RESUME}  seed=${SEED}  throttle=${ARRAY_THROTTLE}  checkpoint_keep_last=${CHECKPOINT_KEEP_LAST}"
echo "  out_root=${OUT_ROOT}"
echo "  partition=${PARTITION}  gres=${GRES}  qos=${QOS}  time=${TIME_LIMIT}"
echo ""
echo "Decoded cells:"
${PIXI} "${ROOT}/scripts/ablation_matrix.py" --list
echo ""

pending=()
skipped_done=0
skipped_queued=0
while IFS=$'\t' read -r idx target method; do
  [[ -z "${idx}" ]] && continue
  cell="${OUT_ROOT}/${target}/${method}"
  if _cell_done "${cell}" "${N_ROUNDS}"; then
    echo "  skip (done) ${idx} ${target}/${method}"
    skipped_done=$((skipped_done + 1))
    continue
  fi
  if _cell_queued "${idx}"; then
    echo "  skip (queued) ${idx} ${target}/${method}"
    skipped_queued=$((skipped_queued + 1))
    continue
  fi
  pending+=("${idx}")
done < <(${PIXI} "${ROOT}/scripts/ablation_matrix.py" --list-pairs)

if [[ "${#pending[@]}" -eq 0 ]]; then
  echo "Nothing to submit (${skipped_done} done, ${skipped_queued} queued)."
  exit 0
fi

ARRAY_SPEC="$(${PIXI} "${ROOT}/scripts/ablation_matrix.py" --throttle "${ARRAY_THROTTLE}" --array-spec "${pending[@]}")"
echo "Pending indices: ${pending[*]}"
echo "Array spec: ${ARRAY_SPEC}"

set +e
_sbatch_extra=()
[[ -n "${PARTITION}" ]] && _sbatch_extra+=(--partition="${PARTITION}")
[[ -n "${QOS}" ]] && _sbatch_extra+=(--qos="${QOS}")
jobid="$(_submit \
  --job-name="${JOB_NAME}" \
  --account="${ACCOUNT}" \
  "${_sbatch_extra[@]}" \
  --gres="${GRES}" \
  --time="${TIME_LIMIT}" \
  --array="${ARRAY_SPEC}" \
  --open-mode=append \
  --output="${ROOT}/logs/slurm/ablation_%A_%a.out" \
  --error="${ROOT}/logs/slurm/ablation_%A_%a.err" \
  --export=ALL,MODE="${MODE}",N_ROUNDS="${N_ROUNDS}",RESUME="${RESUME}",SEED="${SEED}",OUT_ROOT="${OUT_ROOT}",CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST}" \
  "${SBATCH_FILE}" 2>/tmp/ablation_sbatch_err.$$)"
rc=$?
set -e
if [[ "${rc}" -ne 0 || -z "${jobid}" || "${jobid}" == *"error"* ]]; then
  echo "FAIL sbatch: $(tr '\n' ' ' </tmp/ablation_sbatch_err.$$)" >&2
  rm -f /tmp/ablation_sbatch_err.$$
  exit 2
fi
rm -f /tmp/ablation_sbatch_err.$$
echo "Submitted ${jobid} array=${ARRAY_SPEC} (${#pending[@]} pending, ${skipped_done} done, ${skipped_queued} queued)."

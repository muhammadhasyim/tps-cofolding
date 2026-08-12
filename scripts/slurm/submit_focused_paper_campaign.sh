#!/usr/bin/env bash
# Submit the focused paper campaign: 5 models × 5 targets × 3 samplers = 75 cells.
#
# Usage:
#   bash scripts/slurm/submit_focused_paper_campaign.sh
#   DRY_RUN=1 SAMPLERS="opes_pt" TARGETS="chignolin" bash scripts/slurm/submit_focused_paper_campaign.sh
#   MODE=smoke N_ROUNDS=200 bash scripts/slurm/submit_focused_paper_campaign.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

# shellcheck source=scripts/slurm/lib/slurm_defaults.sh
source "${ROOT}/scripts/slurm/lib/slurm_defaults.sh"

ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public}"
# Prefer generic gpu:1 — typed gpu:l40s:1 can trip QOSMaxGRESPerUser when the
# QOS MaxTRESPerUser only allows gres/gpu (not gres/gpu:l40s).
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/focused_paper}"
MODE="${MODE:-prod}"
JOB_CAP="${JOB_CAP:-75}"
RESUME="${RESUME:-auto}"
STAGE="${STAGE:-a}"
JOB_PREFIX="${JOB_PREFIX:-fp}"

MODELS=(${MODELS:-boltz2 of3p protenix decaf confornet_phi})
TARGETS=(${TARGETS:-chignolin cryptic 1qy1 1a9u slc39})
SAMPLERS=(${SAMPLERS:-iid opes opes_pt})
N_ROUNDS="${N_ROUNDS:-500000}"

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

_cell_queued() {
  local model="$1"
  local target="$2"
  local sampler="$3"
  local jname="${JOB_PREFIX}_${model}_${target}_${sampler}"
  squeue -u "${USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

n_planned=$(( ${#MODELS[@]} * ${#TARGETS[@]} * ${#SAMPLERS[@]} ))
if (( n_planned > JOB_CAP )); then
  echo "ERROR: planned jobs ${n_planned} exceeds JOB_CAP=${JOB_CAP}" >&2
  exit 2
fi

echo "Generating focused paper YAMLs..."
pixi run --frozen python scripts/generate_focused_paper_yamls.py

echo "Submitting focused paper campaign"
echo "  models=${MODELS[*]}"
echo "  targets=${TARGETS[*]}"
echo "  samplers=${SAMPLERS[*]}"
echo "  n_planned=${n_planned}  out_root=${OUT_ROOT}"

submitted=0
skipped=0
failed=0
for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    for sampler in "${SAMPLERS[@]}"; do
      cell="${OUT_ROOT}/${model}/${target}/${sampler}"
      mkdir -p "${cell}"
      if _cell_done "${cell}" "${N_ROUNDS}"; then
        echo "  skip (done) ${model}/${target}/${sampler}"
        skipped=$((skipped + 1))
        continue
      fi
      if _cell_queued "${model}" "${target}" "${sampler}"; then
        echo "  skip (queued) ${model}/${target}/${sampler}"
        skipped=$((skipped + 1))
        continue
      fi
      set +e
      jobid="$(_submit \
        --job-name="${JOB_PREFIX}_${model}_${target}_${sampler}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres="${GRES}" \
        --qos="${QOS}" \
        --time="${TIME_LIMIT}" \
        --output="${ROOT}/logs/slurm/fp_%j_${model}_${target}_${sampler}.out" \
        --error="${ROOT}/logs/slurm/fp_%j_${model}_${target}_${sampler}.err" \
        --export=ALL,TARGET="${target}",MODEL="${model}",SAMPLER="${sampler}",STAGE="${STAGE}",OUT_ROOT="${OUT_ROOT}",N_ROUNDS="${N_ROUNDS}",RESUME="${RESUME}",MODE="${MODE}",INTEGRATOR="${INTEGRATOR:-euler}" \
        "${ROOT}/scripts/slurm/run_focused_paper_cell.slurm")"
      rc=$?
      set -e
      if [[ "${rc}" -ne 0 || -z "${jobid}" ]]; then
        echo "  FAIL submit ${model}/${target}/${sampler}" >&2
        failed=$((failed + 1))
        continue
      fi
      echo "  submitted ${jobid} ${model}/${target}/${sampler}"
      submitted=$((submitted + 1))
    done
  done
done

echo ""
echo "Focused submit summary: submitted=${submitted} skipped=${skipped} failed=${failed}"

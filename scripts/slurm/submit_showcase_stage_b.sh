#!/usr/bin/env bash
# Submit production Stage-B TPS-OPES-PT showcase cells for kinase + mek1.
#
# Fresh outputs under outputs/showcase_stage_b/{model}/{target}/ — never
# resumes Stage-A perturbation_ladder trees.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_showcase_stage_b.sh
#   DRY_RUN=1 MODELS="boltz2" TARGETS="kinase" bash scripts/slurm/submit_showcase_stage_b.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/showcase_stage_b}"
N_ROUNDS="${N_ROUNDS:-500000}"
RESUME="${RESUME:-auto}"
MODE="${MODE:-prod}"
JOB_PREFIX="${JOB_PREFIX:-sb}"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 decaf confornet_phi})
# shellcheck disable=SC2206
TARGETS=(${TARGETS:-kinase mek1})

declare -A STAGE_B_YAML=(
  [kinase]="data/campaigns/studies/oneopes_kinase_dfg_score_tempering_stage_b.yaml"
  [mek1]="data/campaigns/studies/oneopes_mek1_fzc_score_tempering_stage_b.yaml"
)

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
  local jname="${JOB_PREFIX}_${model}_${target}"
  squeue -u "${USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

echo "Submitting showcase Stage-B production"
echo "  models=${MODELS[*]}"
echo "  targets=${TARGETS[*]}"
echo "  out_root=${OUT_ROOT}"
echo "  n_rounds=${N_ROUNDS}"

submitted=0
skipped=0
failed=0
for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    yaml="${STAGE_B_YAML[${target}]:-}"
    if [[ -z "${yaml}" ]]; then
      echo "  FAIL ${model}/${target}: no Stage-B YAML mapping" >&2
      failed=$((failed + 1))
      continue
    fi
    if [[ ! -f "${ROOT}/${yaml}" ]]; then
      echo "  FAIL ${model}/${target}: missing ${yaml}" >&2
      failed=$((failed + 1))
      continue
    fi
    cell="${OUT_ROOT}/${model}/${target}"
    mkdir -p "${cell}"
    if _cell_done "${cell}" "${N_ROUNDS}"; then
      echo "  skip (done) ${model}/${target}"
      skipped=$((skipped + 1))
      continue
    fi
    if _cell_queued "${model}" "${target}"; then
      echo "  skip (queued) ${model}/${target}"
      skipped=$((skipped + 1))
      continue
    fi
    set +e
    jobid="$(_submit \
      --job-name="${JOB_PREFIX}_${model}_${target}" \
      --account="${ACCOUNT}" \
      --partition="${PARTITION}" \
      --gres="${GRES}" \
      --qos="${QOS}" \
      --time="${TIME_LIMIT}" \
      --output="${ROOT}/logs/slurm/sb_%j_${model}_${target}.out" \
      --error="${ROOT}/logs/slurm/sb_%j_${model}_${target}.err" \
      --export=ALL,TARGET="${target}",MODEL="${model}",OUTPUT="${cell}",N_ROUNDS="${N_ROUNDS}",MODE="${MODE}",RESUME="${RESUME}",SKIP_PREP=1,YAML_OVERRIDE="${ROOT}/${yaml}" \
      "${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm" 2>/tmp/sb_sbatch_err.$$)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 || -z "${jobid}" || "${jobid}" == *"error"* ]]; then
      echo "  FAIL ${model}/${target}: $(tr '\n' ' ' </tmp/sb_sbatch_err.$$)" >&2
      failed=$((failed + 1))
      rm -f /tmp/sb_sbatch_err.$$
      continue
    fi
    rm -f /tmp/sb_sbatch_err.$$
    echo "  ${model}/${target} -> ${jobid}  yaml=${yaml}"
    submitted=$((submitted + 1))
  done
done

echo ""
echo "Showcase Stage-B summary: submitted=${submitted} skipped=${skipped} failed=${failed}"

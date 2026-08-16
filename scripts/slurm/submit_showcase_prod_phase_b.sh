#!/usr/bin/env bash
# Submit Phase B (prod-resume): freeze at 50k, MBAR FES, extend to 100k total.
#
# Resumes the SAME cell dir as Phase A (outputs/showcase_prod/.../opes_pt/).
# Uses *_prod_phase_b.yaml (estimator: mbar, update_until: 50000, resume: auto).
#
# Do NOT use submit_showcase_stage_b.sh for prod continuation — that starts fresh
# dirs with different seeds and is not publication-compatible with Phase A.
#
# CRITICAL: never cancel job 15262054 (gl048) or 15569008 (wrap/gl003 session).
#
# Usage (from repo root):
#   bash scripts/slurm/submit_showcase_prod_phase_b.sh
#   DRY_RUN=1 MODELS="boltz2" TARGETS="chignolin" bash scripts/slurm/submit_showcase_prod_phase_b.sh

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
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/showcase_prod}"
N_ROUNDS="${N_ROUNDS:-100000}"
PHASE_A_END="${PHASE_A_END:-50000}"
RESUME="${RESUME:-auto}"
MODE="${MODE:-prod}"
JOB_PREFIX="${JOB_PREFIX:-spb}"
PACE="${PACE:-10}"
INTEGRATOR="${INTEGRATOR:-heun}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-2000}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 decaf confornet_phi})
# shellcheck disable=SC2206
TARGETS=(${TARGETS:-chignolin cryptic 1a9u kinase mek1})

declare -A PHASE_B_YAML=(
  [chignolin]="data/campaigns/studies/oneopes_chignolin_score_tempering_prod_phase_b.yaml"
  [cryptic]="data/campaigns/studies/oneopes_cryptic_score_tempering_prod_phase_b.yaml"
  [1a9u]="data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_prod_phase_b.yaml"
  [kinase]="data/campaigns/studies/oneopes_kinase_dfg_score_tempering_prod_phase_b.yaml"
  [mek1]="data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod_phase_b.yaml"
)

_submit() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch $*" >&2
    printf '%s\n' "DRY_RUN_JOBID"
  else
    sbatch --parsable "$@"
  fi
}

_latest_step() {
  local cell="$1"
  local latest="${cell}/checkpoints/LATEST"
  if [[ -f "${latest}" ]]; then
    local step
    step="$(tr -d '[:space:]' < "${latest}" || true)"
    if [[ "${step}" =~ step_0*([0-9]+) ]]; then
      echo "${BASH_REMATCH[1]}"
      return 0
    fi
  fi
  echo "0"
}

_cell_done() {
  local cell="$1"
  local target_rounds="$2"
  if [[ -f "${cell}/cell_meta.json" ]]; then
    if grep -q '"status": "done"' "${cell}/cell_meta.json" 2>/dev/null; then
      return 0
    fi
  fi
  local step
  step="$(_latest_step "${cell}")"
  if (( step >= target_rounds )); then
    return 0
  fi
  return 1
}

_cell_queued() {
  local model="$1"
  local target="$2"
  local jname="${JOB_PREFIX}_${model}_${target}"
  squeue -u "${USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

_manifest_seed() {
  local cell="$1"
  local latest="${cell}/checkpoints/LATEST"
  if [[ ! -f "${latest}" ]]; then
    echo ""
    return
  fi
  local gen
  gen="$(tr -d '[:space:]' < "${latest}")"
  local manifest="${cell}/checkpoints/${gen}/manifest.json"
  if [[ ! -f "${manifest}" ]]; then
    echo ""
    return
  fi
  python3 - <<PY "${manifest}"
import json, sys
data = json.load(open(sys.argv[1]))
print(data.get("master_seed", ""))
PY
}

_resolve_yaml() {
  local target="$1"
  local yaml_rel="${PHASE_B_YAML[${target}]:-}"
  if [[ -z "${yaml_rel}" ]]; then
    echo ""
    return
  fi
  local yaml_abs="${ROOT}/${yaml_rel}"
  if [[ "${PACE}" != "10" ]]; then
    local tmp_dir="${ROOT}/outputs/showcase_prod/_yaml_overrides"
    mkdir -p "${tmp_dir}"
    local override="${tmp_dir}/${target}_phase_b_pace${PACE}.yaml"
    sed -E "s/^(  pace:)[[:space:]]*[0-9]+/\1 ${PACE}/" "${yaml_abs}" > "${override}"
    echo "${override}"
  else
    echo "${yaml_abs}"
  fi
}

echo "Submitting showcase Phase B (prod-resume MBAR + freeze)"
echo "  models=${MODELS[*]}"
echo "  targets=${TARGETS[*]}"
echo "  out_root=${OUT_ROOT}  (same as Phase A)"
echo "  phase_a_end=${PHASE_A_END}  n_rounds=${N_ROUNDS}"
echo "  resume=${RESUME}  job_prefix=${JOB_PREFIX}"

submitted=0
skipped=0
failed=0
for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    yaml="$(_resolve_yaml "${target}")"
    if [[ -z "${yaml}" || ! -f "${yaml}" ]]; then
      echo "  FAIL ${model}/${target}: missing Phase B YAML" >&2
      failed=$((failed + 1))
      continue
    fi

    cell="${OUT_ROOT}/${model}/${target}/opes_pt"
    if [[ ! -d "${cell}/checkpoints" ]]; then
      echo "  skip (no Phase A) ${model}/${target}"
      skipped=$((skipped + 1))
      continue
    fi

    latest_step="$(_latest_step "${cell}")"
    latest_step=$((10#${latest_step}))

    if (( latest_step < PHASE_A_END )); then
      echo "  skip (Phase A incomplete) ${model}/${target} step=${latest_step} need>=${PHASE_A_END}"
      skipped=$((skipped + 1))
      continue
    fi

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

    seed_export="$(_manifest_seed "${cell}")"
    if [[ -z "${seed_export}" ]]; then
      echo "  FAIL ${model}/${target}: no master_seed in checkpoint manifest" >&2
      failed=$((failed + 1))
      continue
    fi

    cell_resume="${RESUME}"
    if [[ "${cell_resume}" == "auto" && ! -d "${cell}/checkpoints" ]]; then
      cell_resume="never"
    fi

    set +e
    jobid="$(_submit \
      --job-name="${JOB_PREFIX}_${model}_${target}" \
      --account="${ACCOUNT}" \
      --partition="${PARTITION}" \
      --gres="${GRES}" \
      --qos="${QOS}" \
      --time="${TIME_LIMIT}" \
      --output="${ROOT}/logs/slurm/spb_%j_${model}_${target}.out" \
      --error="${ROOT}/logs/slurm/spb_%j_${model}_${target}.err" \
      --export=ALL,TARGET="${target}",MODEL="${model}",OUTPUT="${cell}",N_ROUNDS="${N_ROUNDS}",MODE="${MODE}",RESUME="${cell_resume}",SKIP_PREP=1,YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${seed_export}",CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}",COLLECT_INTERVAL="${COLLECT_INTERVAL}" \
      "${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm" 2>/tmp/spb_sbatch_err.$$)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 || -z "${jobid}" || "${jobid}" == *"error"* ]]; then
      echo "  FAIL ${model}/${target}: $(tr '\n' ' ' </tmp/spb_sbatch_err.$$)" >&2
      failed=$((failed + 1))
      rm -f /tmp/spb_sbatch_err.$$
      continue
    fi
    rm -f /tmp/spb_sbatch_err.$$
    echo "  ${model}/${target} -> ${jobid}  step=${latest_step}  seed=${seed_export}  yaml=$(basename "${yaml}")"
    submitted=$((submitted + 1))
  done
done

echo ""
echo "Showcase Phase B summary: submitted=${submitted} skipped=${skipped} failed=${failed}"
echo "NOTE: never scancel 15262054 (gl048) or 15569008 (wrap/gl003 session)."

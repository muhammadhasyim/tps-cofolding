#!/usr/bin/env bash
# Submit prod-track TPS-OPES-PT showcase cells on a 50k-round budget:
# never-freeze continuous deposition (update_until=null), per-system BARRIER,
# burn-in-discard reweighting. Target ~5k kernels/cell at pace=10.
#
# Fresh outputs under outputs/showcase_prod/{model}/{target}/opes_pt/.
#
# The Heun kernel is mandatory here. Every checkpoint tree written before
# 2026-08-10 used reverse_sde_euler, which inflates the score-tempering
# Girsanov cost 40-90x; those manifests are also not Heun-resumable. Archive
# or delete a stale cell before resubmitting it -- _cell_done() skips any cell
# whose LATEST step already exceeds N_ROUNDS.
#
# CRITICAL: never cancel job 15262054 (gl048) or 15569008 (wrap/gl003 session).
# This script only submits; it does not scancel.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_showcase_prod.sh
#   DRY_RUN=1 MODELS="boltz2" TARGETS="chignolin" bash scripts/slurm/submit_showcase_prod.sh
#   PACE=5 bash scripts/slurm/submit_showcase_prod.sh   # max aggression override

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
N_ROUNDS="${N_ROUNDS:-50000}"
RESUME="${RESUME:-never}"
MODE="${MODE:-prod}"
JOB_PREFIX="${JOB_PREFIX:-sp}"
PACE="${PACE:-10}"
INTEGRATOR="${INTEGRATOR:-heun}"
# These override the campaign YAML, so they must be passed through explicitly.
# 2000 gives 10 QC points across the budget; 25 doubles the production sample
# count, which costs CV evaluations rather than rollouts.
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-2000}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
# The prod_cuda1 chignolin tree is reverse_sde_euler with a barrier-80
# saturated bias, so it is neither Heun-resumable nor worth resuming.
CHIGNOLIN_RESUME_CUDA1="${CHIGNOLIN_RESUME_CUDA1:-0}"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 decaf confornet_phi})
# shellcheck disable=SC2206
TARGETS=(${TARGETS:-chignolin cryptic 1a9u kinase mek1})

declare -A PROD_YAML=(
  [chignolin]="data/campaigns/studies/oneopes_chignolin_score_tempering_prod.yaml"
  [cryptic]="data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml"
  [1a9u]="data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_prod.yaml"
  [kinase]="data/campaigns/studies/oneopes_kinase_dfg_score_tempering_prod.yaml"
  [mek1]="data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml"
)

# boltz2/chignolin resumes the proven prod_cuda1 tree (4.8k kernels @ 36k).
PROD_CUDA1_CHIGNOLIN="${ROOT}/outputs/oneopes/chignolin_score_tempering_prod_cuda1"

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

_resolve_yaml() {
  local target="$1"
  local yaml_rel="${PROD_YAML[${target}]:-}"
  if [[ -z "${yaml_rel}" ]]; then
    echo ""
    return
  fi
  local yaml_abs="${ROOT}/${yaml_rel}"
  if [[ "${PACE}" != "10" ]]; then
    local tmp_dir="${ROOT}/outputs/showcase_prod/_yaml_overrides"
    mkdir -p "${tmp_dir}"
    local override="${tmp_dir}/${target}_pace${PACE}.yaml"
    # Override only the top-level bias.pace line (YAML indent = 2 spaces).
    sed -E "s/^(  pace:)[[:space:]]*[0-9]+/\1 ${PACE}/" "${yaml_abs}" > "${override}"
    echo "${override}"
  else
    echo "${yaml_abs}"
  fi
}

echo "Submitting showcase prod-track (aggressive)"
echo "  models=${MODELS[*]}"
echo "  targets=${TARGETS[*]}"
echo "  out_root=${OUT_ROOT}"
echo "  n_rounds=${N_ROUNDS}  pace=${PACE}  integrator=${INTEGRATOR}"
echo "  checkpoint_interval=${CHECKPOINT_INTERVAL}  collect_interval=${COLLECT_INTERVAL}"
echo "  partition=${PARTITION}  gres=${GRES}"

submitted=0
skipped=0
failed=0
for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    yaml="$(_resolve_yaml "${target}")"
    if [[ -z "${yaml}" || ! -f "${yaml}" ]]; then
      echo "  FAIL ${model}/${target}: missing prod YAML" >&2
      failed=$((failed + 1))
      continue
    fi

    cell="${OUT_ROOT}/${model}/${target}/opes_pt"
    cell_resume="${RESUME}"
    # Special-case: resume boltz2/chignolin from prod_cuda1 and symlink for QC.
    if [[ "${CHIGNOLIN_RESUME_CUDA1}" == "1" && "${model}" == "boltz2" && "${target}" == "chignolin" ]]; then
      cell="${PROD_CUDA1_CHIGNOLIN}"
      cell_resume="auto"
      mkdir -p "${OUT_ROOT}/boltz2/chignolin"
      if [[ ! -e "${OUT_ROOT}/boltz2/chignolin/opes_pt" ]]; then
        ln -sfn "${PROD_CUDA1_CHIGNOLIN}" "${OUT_ROOT}/boltz2/chignolin/opes_pt"
      fi
      # Resume seed must match prod_cuda1.
      SEED_EXPORT=20260722
    else
      mkdir -p "${cell}"
      SEED_EXPORT=20260724
      # Fresh cells always start from scratch unless caller overrides.
      if [[ "${RESUME}" == "auto" && ! -d "${cell}/checkpoints" ]]; then
        cell_resume="never"
      fi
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

    set +e
    jobid="$(_submit \
      --job-name="${JOB_PREFIX}_${model}_${target}" \
      --account="${ACCOUNT}" \
      --partition="${PARTITION}" \
      --gres="${GRES}" \
      --qos="${QOS}" \
      --time="${TIME_LIMIT}" \
      --output="${ROOT}/logs/slurm/sp_%j_${model}_${target}.out" \
      --error="${ROOT}/logs/slurm/sp_%j_${model}_${target}.err" \
      --export=ALL,TARGET="${target}",MODEL="${model}",OUTPUT="${cell}",N_ROUNDS="${N_ROUNDS}",MODE="${MODE}",RESUME="${cell_resume}",SKIP_PREP=1,YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${SEED_EXPORT}",CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}",COLLECT_INTERVAL="${COLLECT_INTERVAL}" \
      "${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm" 2>/tmp/sp_sbatch_err.$$)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 || -z "${jobid}" || "${jobid}" == *"error"* ]]; then
      echo "  FAIL ${model}/${target}: $(tr '\n' ' ' </tmp/sp_sbatch_err.$$)" >&2
      failed=$((failed + 1))
      rm -f /tmp/sp_sbatch_err.$$
      continue
    fi
    rm -f /tmp/sp_sbatch_err.$$
    echo "  ${model}/${target} -> ${jobid}  resume=${cell_resume}  yaml=$(basename "${yaml}")  out=${cell}"
    submitted=$((submitted + 1))
  done
done

echo ""
echo "Showcase prod summary: submitted=${submitted} skipped=${skipped} failed=${failed}"
echo "NOTE: never scancel 15262054 (gl048) or 15569008 (wrap/gl003 session)."

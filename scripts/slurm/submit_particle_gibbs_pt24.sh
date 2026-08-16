#!/usr/bin/env bash
# Submit the PT24 TPS-OPES-PT campaign: 5 systems x 2 models x 2 sampler arms.
#
#   arms:   single       -> Metropolis forward shooting   (job prefix pt_)
#           particle_gibbs -> conditional-SMC shooting      (job prefix pg_)
#   models: boltz2, confornet_phi
#   systems: chignolin cryptic 1a9u kinase mek1
#
# 24-rung score ladder per system (data/campaigns/studies/oneopes_*_score_tempering_pt24.yaml)
# with TPS_CROSS_REPLICA_SHOOT_BATCH set so all rungs shoot in one GPU pass. The
# PG arm additionally runs N_PARTICLES particles per shoot. Additive job prefixes:
# never touches wrap / sp_* / fn_* jobs.
#
# Usage:
#   bash scripts/slurm/submit_particle_gibbs_pt24.sh
#   DRY_RUN=1 bash scripts/slurm/submit_particle_gibbs_pt24.sh
#   ARMS="particle_gibbs" TARGETS="1a9u" MODELS="boltz2" bash scripts/slurm/submit_particle_gibbs_pt24.sh
#   SHOOT_BATCH=12 bash scripts/slurm/submit_particle_gibbs_pt24.sh   # dial back if an L40S cell OOMs

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
# H200 first so the 24-wide Boltz-2 shoot batch fits with headroom; L40S fallback.
PARTITION="${SLURM_PARTITION:-h200_public,l40s_public}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
MEM="${MEM:-200G}"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/showcase_pt24}"
N_ROUNDS="${N_ROUNDS:-50000}"
RESUME="${RESUME:-never}"
INTEGRATOR="${INTEGRATOR:-heun}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-2000}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
SEED_EXPORT="${SEED:-20260724}"
# Saturate the GPU: shoot every rung in one batched pass (== n_replicas).
SHOOT_BATCH="${SHOOT_BATCH:-24}"
N_PARTICLES="${N_PARTICLES:-4}"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 confornet_phi})
# shellcheck disable=SC2206
TARGETS_ARR=(${TARGETS:-chignolin cryptic 1a9u kinase mek1})
# shellcheck disable=SC2206
ARMS_ARR=(${ARMS:-single particle_gibbs})

declare -A YAML_NAME=(
  [chignolin]="oneopes_chignolin_score_tempering_pt24.yaml"
  [cryptic]="oneopes_cryptic_score_tempering_pt24.yaml"
  [1a9u]="oneopes_mdd_1a9u_score_tempering_pt24.yaml"
  [kinase]="oneopes_kinase_dfg_score_tempering_pt24.yaml"
  [mek1]="oneopes_mek1_fzc_score_tempering_pt24.yaml"
)

declare -A ARM_PREFIX=(
  [single]="pt"
  [particle_gibbs]="pg"
)
declare -A ARM_DIR=(
  [single]="single"
  [particle_gibbs]="pg"
)

_submit() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch $*" >&2
    printf '%s\n' "DRY_RUN_JOBID"
  else
    sbatch --parsable "$@"
  fi
}

_cell_queued() {
  local jname="$1"
  squeue -u "${USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

echo "Submitting PT24 TPS-OPES-PT campaign"
echo "  models=${MODELS[*]}  targets=${TARGETS_ARR[*]}  arms=${ARMS_ARR[*]}"
echo "  out_root=${OUT_ROOT}  n_rounds=${N_ROUNDS}  shoot_batch=${SHOOT_BATCH}  n_particles=${N_PARTICLES}"
echo "  partition=${PARTITION}  mem=${MEM}  integrator=${INTEGRATOR}"

submitted=0
skipped=0
failed=0
for arm in "${ARMS_ARR[@]}"; do
  prefix="${ARM_PREFIX[${arm}]:-}"
  armdir="${ARM_DIR[${arm}]:-}"
  if [[ -z "${prefix}" || -z "${armdir}" ]]; then
    echo "  FAIL: unknown arm ${arm}" >&2
    failed=$((failed + 1))
    continue
  fi
  for model in "${MODELS[@]}"; do
    for target in "${TARGETS_ARR[@]}"; do
      yaml="${ROOT}/data/campaigns/studies/${YAML_NAME[${target}]:-}"
      if [[ -z "${YAML_NAME[${target}]:-}" || ! -f "${yaml}" ]]; then
        echo "  FAIL ${arm}/${model}/${target}: missing YAML ${yaml}" >&2
        failed=$((failed + 1))
        continue
      fi
      jname="${prefix}_${model}_${target}"
      cell="${OUT_ROOT}/${armdir}/${model}/${target}/opes_pt"
      mkdir -p "${cell}"
      if _cell_queued "${jname}"; then
        echo "  skip (queued) ${jname}"
        skipped=$((skipped + 1))
        continue
      fi
      # PG arm passes SHOOT_MODE/N_PARTICLES; single arm leaves them unset (default single).
      pg_export=""
      if [[ "${arm}" == "particle_gibbs" ]]; then
        pg_export="SHOOT_MODE=particle_gibbs,N_PARTICLES=${N_PARTICLES},"
      fi
      set +e
      jobid="$(_submit \
        --job-name="${jname}" \
        --account="${ACCOUNT}" \
        --partition="${PARTITION}" \
        --gres="${GRES}" \
        --qos="${QOS}" \
        --time="${TIME_LIMIT}" \
        --mem="${MEM}" \
        --output="${ROOT}/logs/slurm/${jname}_%j.out" \
        --error="${ROOT}/logs/slurm/${jname}_%j.err" \
        --export=ALL,TARGET="${target}",MODEL="${model}",OUTPUT="${cell}",\
N_ROUNDS="${N_ROUNDS}",RESUME="${RESUME}",SKIP_PREP=1,\
YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${SEED_EXPORT}",\
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}",COLLECT_INTERVAL="${COLLECT_INTERVAL}",\
TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}",${pg_export}PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
        "${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm" 2>/tmp/pt24_sbatch_err.$$)"
      rc=$?
      set -e
      if [[ "${rc}" -eq 0 && -n "${jobid:-}" ]]; then
        echo "  submitted ${jname} -> jobid=${jobid}"
        submitted=$((submitted + 1))
      else
        echo "  FAIL sbatch ${jname}: $(cat /tmp/pt24_sbatch_err.$$ 2>/dev/null || true)" >&2
        failed=$((failed + 1))
      fi
    done
  done
done

echo "Done: submitted=${submitted}  skipped=${skipped}  failed=${failed}"
[[ "${failed}" -gt 0 ]] && exit 1 || exit 0

#!/usr/bin/env bash
# Submit Boltz-2 local-Explore / guided-regrow cells on any public GPU.
#
# 20k-round A/B for the five class-ladder systems. Occupancy freeze is 0.75
# (YAML + OCCUPANCY_R0_THRESHOLD). Lands on l40s_public, h200_public, or
# a100_chemistry via --gres=gpu:1. Does not scancel wrap 15907642 or the
# denylist jobs, and excludes gl031 / gl048 / gl003.
#
# Usage:
#   bash scripts/slurm/submit_class_ladder_ab.sh
#   DRY_RUN=1 bash scripts/slurm/submit_class_ladder_ab.sh
#   SYSTEMS="chignolin cryptic" VARIANTS="local_explore" bash scripts/slurm/submit_class_ladder_ab.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
EXCLUDE="${SLURM_EXCLUDE:-gl031,gl048,gl003}"
# Dedicated CLASS_LADDER_* knobs so wrap-session N_ROUNDS/SHOOT_BATCH
# (e.g. the live 10k cryptic A/B) do not leak into these cells.
N_ROUNDS="${CLASS_LADDER_N_ROUNDS:-20000}"
RESUME="${RESUME:-auto}"
INTEGRATOR="${INTEGRATOR:-stochastic_heun}"
CHECKPOINT_INTERVAL="${CLASS_LADDER_CHECKPOINT_INTERVAL:-200}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
SHOOT_BATCH="${CLASS_LADDER_SHOOT_BATCH:-32}"
SEED_EXPORT="${SEED:-20260724}"
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD:-0.75}"
SLURM_USER="$(whoami)"
DRY_RUN="${DRY_RUN:-0}"
# Keep artifacts next to the live cryptic A/B tree on the main checkout.
OUT_ROOT="${OUT_ROOT:-/scratch/mh7373/tps-cofolding/outputs/class_ladder_ab_20k}"
LOG_ROOT="${LOG_ROOT:-/scratch/mh7373/tps-cofolding/logs/slurm}"
JOB_PREFIX="${JOB_PREFIX:-shab}"

# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-chignolin mek1 cryptic 1a9u kinase})
# shellcheck disable=SC2206
VARIANTS=(${VARIANTS:-local_explore regrow})

declare -A YAML_STEM=(
  [chignolin]="oneopes_chignolin_stochastic_heun_dense"
  [mek1]="oneopes_mek1_fzc_stochastic_heun_dense"
  [cryptic]="oneopes_cryptic_stochastic_heun_dense"
  [1a9u]="oneopes_mdd_1a9u_stochastic_heun_dense"
  [kinase]="oneopes_kinase_dfg_stochastic_heun_dense"
)

# gpu48 (MaxWall 2d) so cells start on whichever public GPU is free.
# wrap 15907642 already holds 2 of the 4 gpu168 slots. 139-rung cells
# will resume for the rest of 20k after the 47h slice.
declare -A TIME_LIMIT=(
  [chignolin]="24:00:00"
  [mek1]="47:00:00"
  [cryptic]="47:00:00"
  [1a9u]="47:00:00"
  [kinase]="47:00:00"
)
declare -A QOS_FOR=(
  [chignolin]="gpu48"
  [mek1]="gpu48"
  [cryptic]="gpu48"
  [1a9u]="gpu48"
  [kinase]="gpu48"
)
declare -A MEM_FOR=(
  [chignolin]="128G"
  [mek1]="200G"
  [cryptic]="128G"
  [1a9u]="200G"
  [kinase]="128G"
)
declare -A CPUS_FOR=(
  [chignolin]="8"
  [mek1]="16"
  [cryptic]="8"
  [1a9u]="16"
  [kinase]="8"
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
  squeue -u "${SLURM_USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

echo "Submitting stochastic-Heun class-ladder A/B cells"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES} exclude=${EXCLUDE}"
echo "  n_rounds=${N_ROUNDS} freeze=${OCCUPANCY_R0_THRESHOLD} integrator=${INTEGRATOR}"
echo "  systems=${SYSTEMS[*]} variants=${VARIANTS[*]}"
echo "  NOTE: never scancel 15262054, 15569008, 15907642 (wrap), or 15857273 (gl031)."
echo ""

submitted=0
skipped=0
failed=0
for sys in "${SYSTEMS[@]}"; do
  stem="${YAML_STEM[${sys}]:-}"
  if [[ -z "${stem}" ]]; then
    echo "  FAIL ${sys}: unknown system" >&2
    failed=$((failed + 1))
    continue
  fi
  for variant in "${VARIANTS[@]}"; do
    yaml="${ROOT}/data/campaigns/studies/${stem}_${variant}.yaml"
    if [[ ! -f "${yaml}" ]]; then
      echo "  FAIL ${sys}/${variant}: missing YAML ${yaml}" >&2
      failed=$((failed + 1))
      continue
    fi
    jname="${JOB_PREFIX}_${sys}_${variant}"
    if _cell_queued "${jname}"; then
      echo "  skip (queued) ${jname}"
      skipped=$((skipped + 1))
      continue
    fi
    cell="${OUT_ROOT}/${sys}/${variant}"
    mkdir -p "${cell}" "${LOG_ROOT}"
    qos="${QOS_FOR[${sys}]}"
    time_limit="${TIME_LIMIT[${sys}]}"
    mem="${MEM_FOR[${sys}]}"
    cpus="${CPUS_FOR[${sys}]}"
    set +e
    jobid="$(_submit \
      --job-name="${jname}" \
      --account="${ACCOUNT}" \
      --partition="${PARTITION}" \
      --gres="${GRES}" \
      --exclude="${EXCLUDE}" \
      --qos="${qos}" \
      --time="${time_limit}" \
      --mem="${mem}" \
      --cpus-per-task="${cpus}" \
      --output="${LOG_ROOT}/${jname}_%j.out" \
      --error="${LOG_ROOT}/${jname}_%j.err" \
      --export=ALL,USER="${SLURM_USER}",TARGET="${sys}",MODEL=boltz2,OUTPUT="${cell}",\
N_ROUNDS="${N_ROUNDS}",MODE=prod,RESUME="${RESUME}",SKIP_PREP=1,\
YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${SEED_EXPORT}",\
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}",COLLECT_INTERVAL="${COLLECT_INTERVAL}",\
TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}",OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD}",\
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
      "${SBATCH_FILE}")"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 && -n "${jobid:-}" ]]; then
      echo "  submitted ${jname} -> jobid=${jobid}  qos=${qos} time=${time_limit} mem=${mem} cpus=${cpus}"
      submitted=$((submitted + 1))
    else
      echo "  FAIL ${jname} (sbatch rc=${rc})" >&2
      failed=$((failed + 1))
    fi
  done
done

echo ""
echo "submitted=${submitted} skipped=${skipped} failed=${failed}"
if [[ "${DRY_RUN}" != "1" ]]; then
  squeue -u "${SLURM_USER}" -n "${JOB_PREFIX}_chignolin_local_explore,${JOB_PREFIX}_chignolin_regrow,${JOB_PREFIX}_mek1_local_explore,${JOB_PREFIX}_mek1_regrow,${JOB_PREFIX}_cryptic_local_explore,${JOB_PREFIX}_cryptic_regrow,${JOB_PREFIX}_1a9u_local_explore,${JOB_PREFIX}_1a9u_regrow,${JOB_PREFIX}_kinase_local_explore,${JOB_PREFIX}_kinase_regrow" \
    -o '%.18i %.12P %.28j %.8T %.12l %.10M %R'
fi
echo "Done. Monitor: squeue -u ${SLURM_USER} -n ${JOB_PREFIX}_*"
echo "NOTE: never scancel 15262054, 15569008, 15907642, or 15857273."

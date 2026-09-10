#!/usr/bin/env bash
# Deprecated: do not use for the class-ladder panel.
# The 10-job matrix is 5 systems × {unsteered, steer}, not 5 MEK1 seeds.
# Use scripts/slurm/submit_shoot_edm_class_ladder.sh instead.
#
# This script remains as a MEK1 seed sweep only. YAML is tube_prob=0,
# reshuffle_prob=0, shoot_index_mode=edm, bias_sharing=per_group. The SLURM
# wrapper defaults RESHUFFLE_PROB=0.35, so this script forces 0.
#
# Usage:
#   bash scripts/slurm/submit_mek1_shoot_edm.sh
#   DRY_RUN=1 bash scripts/slurm/submit_mek1_shoot_edm.sh
#   SEEDS="20260724 20260725" CONFIGS="unsteered" bash scripts/slurm/submit_mek1_shoot_edm.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
N_ROUNDS="${N_ROUNDS:-10000}"
RESUME="${RESUME:-never}"
INTEGRATOR="${INTEGRATOR:-stochastic_heun}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-200}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-8}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-1}"
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD:-0.75}"
PHASE_TIMING="${TPS_PHASE_TIMING:-1}"
SLURM_USER="$(whoami)"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/shoot_edm_mek1_geom}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/slurm}"
JOB_PREFIX="${JOB_PREFIX:-shed}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
MEM="${SLURM_TRAIN_MEM:-200G}"
CPUS="${SLURM_TRAIN_CPUS:-16}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"

# shellcheck disable=SC2206
SEEDS=(${SEEDS:-20260724 20260725 20260726 20260727 20260728})
# shellcheck disable=SC2206
CONFIGS=(${CONFIGS:-unsteered steer})

declare -A YAML_FOR=(
  [unsteered]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_shoot_edm_mw_geom.yaml"
  [steer]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_shoot_edm_mw_geom_steer.yaml"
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

echo "Submitting MEK1 shoot-EDM sampling (unsteered + steer, ${#SEEDS[@]} seeds)"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES} qos=${QOS}"
echo "  n_rounds=${N_ROUNDS} resume=${RESUME} integrator=${INTEGRATOR}"
echo "  seeds=${SEEDS[*]}"
echo "  configs=${CONFIGS[*]}"
echo "  out_root=${OUT_ROOT}"
echo ""

submitted=0
skipped=0
failed=0
job_names=()
for cfg in "${CONFIGS[@]}"; do
  yaml="${YAML_FOR[${cfg}]:-}"
  if [[ -z "${yaml}" || ! -f "${yaml}" ]]; then
    echo "  FAIL ${cfg}: missing YAML ${yaml}" >&2
    failed=$((failed + 1))
    continue
  fi
  for seed in "${SEEDS[@]}"; do
    jname="${JOB_PREFIX}_mek1_${cfg}_${seed}"
    job_names+=("${jname}")
    if _cell_queued "${jname}"; then
      echo "  skip (queued) ${jname}"
      skipped=$((skipped + 1))
      continue
    fi
    cell="${OUT_ROOT}/${cfg}/seed_${seed}"
    mkdir -p "${cell}" "${LOG_ROOT}"
    timing_path="${cell}/phase_timing.jsonl"
    set +e
    jobid="$(_submit \
      --job-name="${jname}" \
      --account="${ACCOUNT}" \
      --partition="${PARTITION}" \
      --gres="${GRES}" \
      --qos="${QOS}" \
      --time="${TIME_LIMIT}" \
      --mem="${MEM}" \
      --cpus-per-task="${CPUS}" \
      --output="${LOG_ROOT}/${jname}_%j.out" \
      --error="${LOG_ROOT}/${jname}_%j.err" \
      --export=ALL,USER="${SLURM_USER}",TARGET=mek1,MODEL=boltz2,OUTPUT="${cell}",\
N_ROUNDS="${N_ROUNDS}",MODE=prod,RESUME="${RESUME}",SKIP_PREP=1,N_WALKERS=1,\
YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${seed}",\
RESHUFFLE_PROB=0.0,\
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}",CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST}",\
COLLECT_INTERVAL="${COLLECT_INTERVAL}",\
TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}",TPS_COMPILE_BATCH_PAD="${SHOOT_BATCH}",\
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD}",\
TPS_PHASE_TIMING="${PHASE_TIMING}",TPS_PHASE_TIMING_PATH="${timing_path}",\
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
      "${SBATCH_FILE}")"
    rc=$?
    set -e
    if [[ "${rc}" -eq 0 && -n "${jobid:-}" ]]; then
      echo "  submitted ${jname} -> jobid=${jobid}  seed=${seed} cfg=${cfg}"
      submitted=$((submitted + 1))
    else
      echo "  FAIL ${jname} (sbatch rc=${rc})" >&2
      failed=$((failed + 1))
    fi
  done
done

echo ""
echo "submitted=${submitted} skipped=${skipped} failed=${failed}"
if [[ "${DRY_RUN}" != "1" && "${#job_names[@]}" -gt 0 ]]; then
  IFS=','
  squeue -u "${SLURM_USER}" -n "${job_names[*]}" \
    -o '%.18i %.12P %.40j %.8T %.12l %.10M %R' 2>/dev/null || true
  unset IFS
fi
echo "Monitor: squeue -u ${SLURM_USER} -n ${JOB_PREFIX}_*"

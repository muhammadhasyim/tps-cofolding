#!/usr/bin/env bash
# Submit multiple-walker (replicas.mode=mw) cells for all class-ladder systems.
#
# r0 is 10 walkers on one shared OPES kernel; hot rungs stay 1 walker each
# (bias_sharing=per_group). pace=100, deposit_weight_mode=path_weight,
# occupancy-only freeze. No guided regrow (pairs index slots, not groups).
#
# Does NOT touch the live score-tempering + regrow jobs:
#   shpw_* / outputs/class_ladder_path_weight_pace100_occ_only_n50k
# CLI --n-walkers stays 1; walker counts come from the YAML.
#
# Usage:
#   bash scripts/slurm/submit_class_ladder_mw.sh
#   DRY_RUN=1 bash scripts/slurm/submit_class_ladder_mw.sh
#   SYSTEMS="cryptic mek1" bash scripts/slurm/submit_class_ladder_mw.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
N_ROUNDS="${CLASS_LADDER_N_ROUNDS:-50000}"
RESUME="${RESUME:-auto}"
INTEGRATOR="${INTEGRATOR:-stochastic_heun}"
CHECKPOINT_INTERVAL="${CLASS_LADDER_CHECKPOINT_INTERVAL:-200}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-8}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
SEED_EXPORT="${SEED:-20260724}"
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD:-0.75}"
PHASE_TIMING="${TPS_PHASE_TIMING:-1}"
SLURM_USER="$(whoami)"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-/scratch/mh7373/tps-cofolding/outputs/class_ladder_mw_r0x10_pace100_occ_only_n50k}"
LOG_ROOT="${LOG_ROOT:-/scratch/mh7373/tps-cofolding/logs/slurm}"
JOB_PREFIX="${JOB_PREFIX:-shmw}"

# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-chignolin mek1 cryptic 1a9u kinase})

declare -A YAML_NAME=(
  [chignolin]="oneopes_chignolin_mw_r0x10.yaml"
  [mek1]="oneopes_mek1_fzc_mw_r0x10.yaml"
  [cryptic]="oneopes_cryptic_mw_r0x10.yaml"
  [1a9u]="oneopes_mdd_1a9u_mw_r0x10.yaml"
  [kinase]="oneopes_kinase_dfg_mw_r0x10.yaml"
)

# Total MW slots = (n_groups - 1) + 10 r0 walkers.
declare -A SHOOT_BATCH_FOR=(
  [chignolin]=20
  [mek1]=148
  [cryptic]=67
  [1a9u]=148
  [kinase]=67
)

declare -A TIME_LIMIT=(
  [chignolin]="47:00:00"
  [mek1]="6-00:00:00"
  [cryptic]="47:00:00"
  [1a9u]="6-00:00:00"
  [kinase]="47:00:00"
)
declare -A QOS_FOR=(
  [chignolin]="gpu48"
  [mek1]="gpu168"
  [cryptic]="gpu48"
  [1a9u]="gpu168"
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

echo "Submitting MW r0x10 cells (shared r0 kernel, path_weight, occupancy-only freeze)"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES}"
echo "  n_rounds=${N_ROUNDS} resume=${RESUME} integrator=${INTEGRATOR}"
echo "  collect_interval=${COLLECT_INTERVAL} checkpoint_interval=${CHECKPOINT_INTERVAL} keep_last=${CHECKPOINT_KEEP_LAST}"
echo "  systems=${SYSTEMS[*]}"
echo "  out_root=${OUT_ROOT}"
echo ""

submitted=0
skipped=0
failed=0
for sys in "${SYSTEMS[@]}"; do
  yaml_name="${YAML_NAME[${sys}]:-}"
  if [[ -z "${yaml_name}" ]]; then
    echo "  FAIL ${sys}: unknown system" >&2
    failed=$((failed + 1))
    continue
  fi
  yaml="${ROOT}/data/campaigns/studies/${yaml_name}"
  if [[ ! -f "${yaml}" ]]; then
    echo "  FAIL ${sys}: missing YAML ${yaml}" >&2
    echo "       run: pixi run python scripts/generate_stochastic_heun_dense_yamls.py --all --mw" >&2
    failed=$((failed + 1))
    continue
  fi
  jname="${JOB_PREFIX}_${sys}_mw_r0x10"
  if _cell_queued "${jname}"; then
    echo "  skip (queued) ${jname}"
    skipped=$((skipped + 1))
    continue
  fi
  cell="${OUT_ROOT}/${sys}/mw_r0x10"
  mkdir -p "${cell}" "${LOG_ROOT}"
  timing_path="${cell}/phase_timing.jsonl"
  qos="${QOS_FOR[${sys}]}"
  time_limit="${TIME_LIMIT[${sys}]}"
  mem="${MEM_FOR[${sys}]}"
  cpus="${CPUS_FOR[${sys}]}"
  shoot_batch="${SHOOT_BATCH_FOR[${sys}]}"
  set +e
  jobid="$(_submit \
    --job-name="${jname}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres="${GRES}" \
    --qos="${qos}" \
    --time="${time_limit}" \
    --mem="${mem}" \
    --cpus-per-task="${cpus}" \
    --output="${LOG_ROOT}/${jname}_%j.out" \
    --error="${LOG_ROOT}/${jname}_%j.err" \
    --export=ALL,USER="${SLURM_USER}",TARGET="${sys}",MODEL=boltz2,OUTPUT="${cell}",\
N_ROUNDS="${N_ROUNDS}",MODE=prod,RESUME="${RESUME}",SKIP_PREP=1,N_WALKERS=1,\
YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${SEED_EXPORT}",\
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}",CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST}",\
COLLECT_INTERVAL="${COLLECT_INTERVAL}",\
TPS_CROSS_REPLICA_SHOOT_BATCH="${shoot_batch}",TPS_COMPILE_BATCH_PAD="${shoot_batch}",\
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD}",\
TPS_PHASE_TIMING="${PHASE_TIMING}",TPS_PHASE_TIMING_PATH="${timing_path}",\
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    "${SBATCH_FILE}")"
  rc=$?
  set -e
  if [[ "${rc}" -eq 0 && -n "${jobid:-}" ]]; then
    echo "  submitted ${jname} -> jobid=${jobid}  qos=${qos} time=${time_limit} shoot_batch=${shoot_batch}"
    submitted=$((submitted + 1))
  else
    echo "  FAIL ${jname} (sbatch rc=${rc})" >&2
    failed=$((failed + 1))
  fi
done

echo ""
echo "submitted=${submitted} skipped=${skipped} failed=${failed}"
if [[ "${DRY_RUN}" != "1" ]]; then
  squeue -u "${SLURM_USER}" -n "${JOB_PREFIX}_chignolin_mw_r0x10,${JOB_PREFIX}_mek1_mw_r0x10,${JOB_PREFIX}_cryptic_mw_r0x10,${JOB_PREFIX}_1a9u_mw_r0x10,${JOB_PREFIX}_kinase_mw_r0x10" \
    -o '%.18i %.12P %.35j %.8T %.12l %.10M %R' 2>/dev/null || true
fi
echo "Done. Re-run this script after TIMEOUT to resume (RESUME=auto)."
echo "Monitor: squeue -u ${SLURM_USER} -n ${JOB_PREFIX}_*"

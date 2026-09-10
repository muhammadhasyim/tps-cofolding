#!/usr/bin/env bash
# Submit shoot-only EDM-k cells for the class-ladder systems.
#
# 5 systems × {unsteered, steer} = 10 jobs. YAML is tube_prob=0, reshuffle_prob=0,
# shoot_index_mode=edm, bias_sharing=per_group. OPES_FLAVOR=explore|metad selects
# OPES EXPLORE vs OPES METAD YAMLs and a separate output root. The SLURM wrapper
# defaults RESHUFFLE_PROB=0.35, so this script forces 0.
#
# Usage:
#   bash scripts/slurm/submit_shoot_edm_class_ladder.sh
#   OPES_FLAVOR=metad bash scripts/slurm/submit_shoot_edm_class_ladder.sh
#   DRY_RUN=1 bash scripts/slurm/submit_shoot_edm_class_ladder.sh
#   SYSTEMS="cryptic mek1" CONFIGS="unsteered" bash scripts/slurm/submit_shoot_edm_class_ladder.sh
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
SEED_EXPORT="${SEED:-20260724}"
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD:-0.75}"
PHASE_TIMING="${TPS_PHASE_TIMING:-1}"
SLURM_USER="$(whoami)"
DRY_RUN="${DRY_RUN:-0}"
OPES_FLAVOR="${OPES_FLAVOR:-explore}"
if [[ "${OPES_FLAVOR}" == "metad" ]]; then
  DEFAULT_OUT="${ROOT}/outputs/shoot_edm_class_ladder_metad"
  DEFAULT_PREFIX="shedm"
elif [[ "${OPES_FLAVOR}" == "explore" ]]; then
  DEFAULT_OUT="${ROOT}/outputs/shoot_edm_class_ladder"
  DEFAULT_PREFIX="shed"
else
  echo "OPES_FLAVOR must be explore or metad, got '${OPES_FLAVOR}'" >&2
  exit 1
fi
OUT_ROOT="${OUT_ROOT:-${DEFAULT_OUT}}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/slurm}"
JOB_PREFIX="${JOB_PREFIX:-${DEFAULT_PREFIX}}"

# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-chignolin mek1 cryptic 1a9u kinase})
# shellcheck disable=SC2206
CONFIGS=(${CONFIGS:-unsteered steer})

declare -A YAML_UNSTEERED=(
  [chignolin]="oneopes_chignolin_shoot_edm_mw.yaml"
  [mek1]="oneopes_mek1_fzc_shoot_edm_mw_geom.yaml"
  [cryptic]="oneopes_cryptic_shoot_edm_mw.yaml"
  [1a9u]="oneopes_mdd_1a9u_shoot_edm_mw.yaml"
  [kinase]="oneopes_kinase_dfg_shoot_edm_mw.yaml"
)
declare -A YAML_STEER=(
  [chignolin]="oneopes_chignolin_shoot_edm_mw_steer.yaml"
  [mek1]="oneopes_mek1_fzc_shoot_edm_mw_geom_steer.yaml"
  [cryptic]="oneopes_cryptic_shoot_edm_mw_steer.yaml"
  [1a9u]="oneopes_mdd_1a9u_shoot_edm_mw_steer.yaml"
  [kinase]="oneopes_kinase_dfg_shoot_edm_mw_steer.yaml"
)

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
  timeout 15 squeue -u "${SLURM_USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

_yaml_for() {
  local sys="$1" cfg="$2" name=""
  if [[ "${cfg}" == "steer" ]]; then
    name="${YAML_STEER[${sys}]}"
  else
    name="${YAML_UNSTEERED[${sys}]}"
  fi
  if [[ "${OPES_FLAVOR}" == "metad" ]]; then
    printf '%s\n' "${name%.yaml}_metad.yaml"
  else
    printf '%s\n' "${name}"
  fi
}

echo "Submitting class-ladder shoot-EDM (unsteered + steer)"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES}"
echo "  n_rounds=${N_ROUNDS} resume=${RESUME} seed=${SEED_EXPORT}"
echo "  opes_flavor=${OPES_FLAVOR} job_prefix=${JOB_PREFIX}"
echo "  systems=${SYSTEMS[*]}"
echo "  configs=${CONFIGS[*]}"
echo "  out_root=${OUT_ROOT}"
echo ""

submitted=0
skipped=0
failed=0
job_names=()
for sys in "${SYSTEMS[@]}"; do
  for cfg in "${CONFIGS[@]}"; do
    yaml_name="$(_yaml_for "${sys}" "${cfg}")"
    if [[ -z "${yaml_name}" ]]; then
      echo "  FAIL ${sys}/${cfg}: unknown cell" >&2
      failed=$((failed + 1))
      continue
    fi
    yaml="${ROOT}/data/campaigns/studies/${yaml_name}"
    if [[ ! -f "${yaml}" ]]; then
      echo "  FAIL ${sys}/${cfg}: missing YAML ${yaml}" >&2
      failed=$((failed + 1))
      continue
    fi
    jname="${JOB_PREFIX}_${sys}_${cfg}"
    job_names+=("${jname}")
    if [[ "${DRY_RUN}" != "1" ]] && _cell_queued "${jname}"; then
      echo "  skip (queued) ${jname}"
      skipped=$((skipped + 1))
      continue
    fi
    cell="${OUT_ROOT}/${sys}/${cfg}"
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
RESHUFFLE_PROB=0.0,\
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
done

echo ""
echo "submitted=${submitted} skipped=${skipped} failed=${failed}"
if [[ "${DRY_RUN}" != "1" && "${#job_names[@]}" -gt 0 ]]; then
  IFS=','
  timeout 20 squeue -u "${SLURM_USER}" -n "${job_names[*]}" \
    -o '%.18i %.12P %.32j %.8T %.12l %.10M %R' 2>/dev/null || true
  unset IFS
fi
echo "Monitor: squeue -u ${SLURM_USER} -n ${JOB_PREFIX}_*"

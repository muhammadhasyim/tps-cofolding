#!/usr/bin/env bash
# Submit multi-system 100 kBT FES survey (Explore + Metad), unsteered only.
#
# Transfers the MEK1 OPES recipe (barrier 250, Explore γ=50 / Metad γ=10,
# path_weight, global bank, compression_threshold=1.0, Silverman floor) onto
# chignolin / cryptic / 1a9u / kinase / mek1 while keeping each system's bias CVs.
#
# Usage:
#   bash scripts/slurm/submit_fes_survey_class_systems.sh
#   DRY_RUN=1 bash scripts/slurm/submit_fes_survey_class_systems.sh
#   SYSTEMS="cryptic kinase" FLAVORS="explore" bash scripts/slurm/submit_fes_survey_class_systems.sh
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
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-50}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-8}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-1}"
SEED_EXPORT="${SEED:-20260724}"
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD:-0.75}"
PHASE_TIMING="${TPS_PHASE_TIMING:-1}"
SLURM_USER="$(whoami)"
DRY_RUN="${DRY_RUN:-0}"
# Fresh multi-system root (do not collide with local gl031 journal_v3 or mek1fes_*).
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/fes_survey_100kbt_pathweight_journal_v3_slurm}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/slurm}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"

# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-chignolin mek1 cryptic 1a9u kinase})
# shellcheck disable=SC2206
FLAVORS=(${FLAVORS:-explore metad})

declare -A YAML_EXPLORE=(
  [chignolin]="oneopes_chignolin_fes_survey_explore.yaml"
  [mek1]="oneopes_mek1_fzc_fes_survey_explore.yaml"
  [cryptic]="oneopes_cryptic_fes_survey_explore.yaml"
  [1a9u]="oneopes_mdd_1a9u_fes_survey_explore.yaml"
  [kinase]="oneopes_kinase_dfg_fes_survey_explore.yaml"
)
declare -A YAML_METAD=(
  [chignolin]="oneopes_chignolin_fes_survey_metad.yaml"
  [mek1]="oneopes_mek1_fzc_fes_survey_metad.yaml"
  [cryptic]="oneopes_cryptic_fes_survey_metad.yaml"
  [1a9u]="oneopes_mdd_1a9u_fes_survey_metad.yaml"
  [kinase]="oneopes_kinase_dfg_fes_survey_metad.yaml"
)

# Per-system resource map (same as class-ladder shoot-EDM).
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
  local sys="$1" flavor="$2"
  if [[ "${flavor}" == "metad" ]]; then
    printf '%s\n' "${YAML_METAD[${sys}]}"
  else
    printf '%s\n' "${YAML_EXPLORE[${sys}]}"
  fi
}

echo "Submitting multi-system 100 kBT FES survey (unsteered only)"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES}"
echo "  n_rounds=${N_ROUNDS} resume=${RESUME} seed=${SEED_EXPORT}"
echo "  reshuffle_prob=${RESHUFFLE_PROB} integrator=${INTEGRATOR}"
echo "  checkpoint_interval=${CHECKPOINT_INTERVAL}"
echo "  systems=${SYSTEMS[*]}"
echo "  flavors=${FLAVORS[*]}"
echo "  out_root=${OUT_ROOT}"
echo ""

submitted=0
skipped=0
failed=0
job_names=()
for sys in "${SYSTEMS[@]}"; do
  for flavor in "${FLAVORS[@]}"; do
    yaml_name="$(_yaml_for "${sys}" "${flavor}")"
    if [[ -z "${yaml_name}" ]]; then
      echo "  FAIL ${sys}/${flavor}: unknown cell" >&2
      failed=$((failed + 1))
      continue
    fi
    yaml="${ROOT}/data/campaigns/studies/${yaml_name}"
    if [[ ! -f "${yaml}" ]]; then
      echo "  FAIL ${sys}/${flavor}: missing YAML ${yaml}" >&2
      failed=$((failed + 1))
      continue
    fi
    jname="fesv3_${sys}_${flavor}"
    job_names+=("${jname}")
    if [[ "${DRY_RUN}" != "1" ]] && _cell_queued "${jname}"; then
      echo "  skip (queued) ${jname}"
      skipped=$((skipped + 1))
      continue
    fi
    cell="${OUT_ROOT}/${sys}/${flavor}"
    mkdir -p "${cell}" "${LOG_ROOT}"
    timing_path="${cell}/phase_timing.jsonl"
    qos="${QOS_FOR[${sys}]}"
    time_limit="${TIME_LIMIT[${sys}]}"
    mem="${MEM_FOR[${sys}]}"
    cpus="${CPUS_FOR[${sys}]}"
    shoot_batch="${SHOOT_BATCH_FOR[${sys}]}"
    # Map mek1/1a9u TARGET aliases used by the score-tempering wrapper.
    case "${sys}" in
      mek1) target="mek1" ;;
      1a9u) target="1a9u" ;;
      *) target="${sys}" ;;
    esac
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
      --export=ALL,USER="${SLURM_USER}",TARGET="${target}",MODEL=boltz2,OUTPUT="${cell}",\
N_ROUNDS="${N_ROUNDS}",MODE=prod,RESUME="${RESUME}",SKIP_PREP=1,N_WALKERS=1,\
YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${SEED_EXPORT}",\
RESHUFFLE_PROB="${RESHUFFLE_PROB}",\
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
echo "Monitor: squeue -u ${SLURM_USER} -n fesv3_*"
echo "Logs:    ${LOG_ROOT}/fesv3_*_*.{out,err}"

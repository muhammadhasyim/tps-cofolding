#!/usr/bin/env bash
# Submit MEK1 100 kBT FES survey (Explore + Metad) with retuned sigma floor.
#
# Settings only: shared Explore/Metad + path_weight deposits, Silverman shrink
# on, sigma_min=[0.05, 0.02] nm, compression_threshold=1.0. Fresh root —
# do not resume local journal_v2/v3, adaptive-blob, or blog-recovery trees.
#
# Usage:
#   bash scripts/slurm/submit_mek1_fes_survey.sh
#   DRY_RUN=1 bash scripts/slurm/submit_mek1_fes_survey.sh
#   CELLS=replay bash scripts/slurm/submit_mek1_fes_survey.sh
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
# Separate from the local nohup tree on gl031.
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/mek1_fes_survey_100kbt_fixedsigma_pathweight_journal_v3_slurm}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/slurm}"
QOS="${SLURM_QOS:-gpu168}"
TIME_LIMIT="${TIME_LIMIT:-6-00:00:00}"
MEM="${SLURM_TRAIN_MEM:-200G}"
CPUS="${SLURM_TRAIN_CPUS:-16}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"

declare -A YAML_FOR=(
  [replay]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_fes_survey_explore.yaml"
  [metad]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_fes_survey_metad.yaml"
)
declare -A JOB_FOR=(
  [replay]="mek1fes_replay"
  [metad]="mek1fes_metad"
)

# shellcheck disable=SC2206
CELLS=(${CELLS:-replay metad})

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

echo "Submitting MEK1 100 kBT FES survey (Explore + Metad, sigma floor retune)"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES} qos=${QOS}"
echo "  n_rounds=${N_ROUNDS} resume=${RESUME} seed=${SEED_EXPORT}"
echo "  reshuffle_prob=${RESHUFFLE_PROB} integrator=${INTEGRATOR}"
echo "  checkpoint_interval=${CHECKPOINT_INTERVAL} shoot_batch=${SHOOT_BATCH}"
echo "  cells=${CELLS[*]}"
echo "  out_root=${OUT_ROOT}"
echo ""

submitted=0
skipped=0
failed=0
job_names=()
for cell_name in "${CELLS[@]}"; do
  yaml="${YAML_FOR[${cell_name}]:-}"
  jname="${JOB_FOR[${cell_name}]:-}"
  if [[ -z "${yaml}" || -z "${jname}" || ! -f "${yaml}" ]]; then
    echo "  FAIL ${cell_name}: missing YAML ${yaml}" >&2
    failed=$((failed + 1))
    continue
  fi
  job_names+=("${jname}")
  if [[ "${DRY_RUN}" != "1" ]] && _cell_queued "${jname}"; then
    echo "  skip (queued) ${jname}"
    skipped=$((skipped + 1))
    continue
  fi
  cell="${OUT_ROOT}/${cell_name}"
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
YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${SEED_EXPORT}",\
RESHUFFLE_PROB="${RESHUFFLE_PROB}",\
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
    echo "  submitted ${jname} -> jobid=${jobid}  qos=${QOS} time=${TIME_LIMIT} shoot_batch=${SHOOT_BATCH}"
    submitted=$((submitted + 1))
  else
    echo "  FAIL ${jname} (sbatch rc=${rc})" >&2
    failed=$((failed + 1))
  fi
done

echo ""
echo "submitted=${submitted} skipped=${skipped} failed=${failed}"
if [[ "${DRY_RUN}" != "1" && "${#job_names[@]}" -gt 0 ]]; then
  IFS=','
  timeout 20 squeue -u "${SLURM_USER}" -n "${job_names[*]}" \
    -o '%.18i %.12P %.32j %.8T %.12l %.10M %R' 2>/dev/null || true
  unset IFS
fi
echo "Monitor: squeue -u ${SLURM_USER} -n mek1fes_*"
echo "Logs:    ${LOG_ROOT}/mek1fes_{replay,metad}_*.{out,err}"

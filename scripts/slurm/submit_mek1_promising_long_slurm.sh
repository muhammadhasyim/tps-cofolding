#!/usr/bin/env bash
# Submit three fresh long MEK1 GPU jobs (top cut-short ranks #3–#5). RESUME=never.
# Refuses to submit if OUTPUT already contains run artifacts (no overwrite).
#
# Usage:
#   DRY_RUN=1 bash scripts/slurm/submit_mek1_promising_long_slurm.sh
#   bash scripts/slurm/submit_mek1_promising_long_slurm.sh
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
OCCUPANCY_R0_THRESHOLD="${OCCUPANCY_R0_THRESHOLD:-0.75}"
PHASE_TIMING="${TPS_PHASE_TIMING:-1}"
SLURM_USER="$(whoami)"
DRY_RUN="${DRY_RUN:-0}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/slurm}"
QOS="${SLURM_QOS:-gpu168}"
TIME_LIMIT="${TIME_LIMIT:-6-00:00:00}"
MEM="${SLURM_TRAIN_MEM:-200G}"
CPUS="${SLURM_TRAIN_CPUS:-16}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"

if [[ "${RESUME}" != "never" ]]; then
  echo "ERROR: RESUME must be never for this campaign (got ${RESUME})" >&2
  exit 1
fi

declare -a JOB_NAMES=(
  mek1long_replay
  mek1long_metad_pw
  mek1long_comp_metad
)
declare -a OUTPUTS=(
  "${ROOT}/outputs/mek1_fes_survey_fixedsigma_replay_long_slurm"
  "${ROOT}/outputs/mek1_fes_survey_pathweight_metad_long_slurm"
  "${ROOT}/outputs/mek1_opes_composite_pt_v1_metad_long_slurm"
)
declare -a YAMLS=(
  "${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_fes_survey_explore.yaml"
  "${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_fes_survey_metad.yaml"
  "${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_opes_composite_pt_metad.yaml"
)
declare -a SEEDS=(
  20260724
  20260724
  20260725
)

_run_artifacts_present() {
  local output="$1"
  [[ -d "${output}" ]] || return 1
  [[ -d "${output}/checkpoints" ]] && return 0
  [[ -f "${output}/state.pt" ]] && return 0
  [[ -f "${output}/latest_checkpoint.json" ]] && return 0
  if compgen -G "${output}/rank_"* >/dev/null 2>&1; then
    return 0
  fi
  if compgen -G "${output}/**/deposit_journal.jsonl" >/dev/null 2>&1; then
    return 0
  fi
  return 1
}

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

echo "Submitting MEK1 promising long SLURM jobs (#3 replay, #4 metad pw, #5 composite metad)"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES} qos=${QOS}"
echo "  n_rounds=${N_ROUNDS} resume=${RESUME} shoot_batch=${SHOOT_BATCH}"
echo ""

submitted=0
skipped=0
failed=0
for i in "${!JOB_NAMES[@]}"; do
  jname="${JOB_NAMES[$i]}"
  cell="${OUTPUTS[$i]}"
  yaml="${YAMLS[$i]}"
  seed="${SEEDS[$i]}"
  if [[ ! -f "${yaml}" ]]; then
    echo "  FAIL ${jname}: missing YAML ${yaml}" >&2
    failed=$((failed + 1))
    continue
  fi
  if _run_artifacts_present "${cell}"; then
    echo "  FAIL ${jname}: run artifacts present in ${cell} (refuse overwrite)" >&2
    failed=$((failed + 1))
    continue
  fi
  if [[ "${DRY_RUN}" != "1" ]] && _cell_queued "${jname}"; then
    echo "  skip (queued) ${jname}"
    skipped=$((skipped + 1))
    continue
  fi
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
    echo "  submitted ${jname} -> jobid=${jobid}  output=${cell} seed=${seed}"
    submitted=$((submitted + 1))
  else
    echo "  FAIL ${jname} (sbatch rc=${rc})" >&2
    failed=$((failed + 1))
  fi
done

echo ""
echo "submitted=${submitted} skipped=${skipped} failed=${failed}"
if [[ "${DRY_RUN}" != "1" && submitted -gt 0 ]]; then
  timeout 20 squeue -u "${SLURM_USER}" -n mek1long_replay,mek1long_metad_pw,mek1long_comp_metad \
    -o '%.18i %.12P %.32j %.8T %.12l %.10M %R' 2>/dev/null || true
fi
echo "Monitor: squeue -u ${SLURM_USER} -n mek1long_*"
echo "Logs:    ${LOG_ROOT}/mek1long_*_*.{out,err}"

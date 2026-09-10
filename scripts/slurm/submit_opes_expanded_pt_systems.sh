#!/usr/bin/env bash
# Submit OPES-Expanded score-PT (global shared analytic bias) for class systems.
#
# One GPU job per system (no explore/metad split — expanded PT has no kernel bank).
# YAMLs: data/campaigns/studies/oneopes_*_opes_expanded_pt.yaml
#
# Usage:
#   bash scripts/slurm/submit_opes_expanded_pt_systems.sh
#   DRY_RUN=1 SYSTEMS="cryptic kinase" bash scripts/slurm/submit_opes_expanded_pt_systems.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
N_ROUNDS="${N_ROUNDS:-100000}"
RESUME="${RESUME:-never}"
INTEGRATOR="${INTEGRATOR:-stochastic_heun}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-50}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-8}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-1}"
SEED_EXPORT="${SEED:-20260724}"
PHASE_TIMING="${TPS_PHASE_TIMING:-1}"
SLURM_USER="$(whoami)"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/opes_expanded_pt_v1_slurm}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/slurm}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.5}"

# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-chignolin cryptic kinase 1a9u})

declare -A YAML_FOR=(
  [chignolin]="oneopes_chignolin_opes_expanded_pt.yaml"
  [cryptic]="oneopes_cryptic_opes_expanded_pt.yaml"
  [kinase]="oneopes_kinase_dfg_opes_expanded_pt.yaml"
  [1a9u]="oneopes_mdd_1a9u_opes_expanded_pt.yaml"
  [mek1]="oneopes_mek1_fzc_opes_expanded_pt.yaml"
)

declare -A SHOOT_BATCH_FOR=(
  [chignolin]=11
  [cryptic]=58
  [kinase]=58
  [1a9u]=139
  [mek1]=11
)
declare -A TIME_LIMIT=(
  [chignolin]="47:00:00"
  [cryptic]="47:00:00"
  [kinase]="47:00:00"
  [1a9u]="6-00:00:00"
  [mek1]="6-00:00:00"
)
declare -A QOS_FOR=(
  [chignolin]="gpu48"
  [cryptic]="gpu48"
  [kinase]="gpu48"
  [1a9u]="gpu168"
  [mek1]="gpu168"
)
declare -A MEM_FOR=(
  [chignolin]="128G"
  [cryptic]="128G"
  [kinase]="128G"
  [1a9u]="200G"
  [mek1]="200G"
)
declare -A CPUS_FOR=(
  [chignolin]="8"
  [cryptic]="8"
  [kinase]="8"
  [1a9u]="16"
  [mek1]="16"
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

_rung_count() {
  local yaml="$1"
  grep -c 'score_scale:' "${yaml}" || true
}

echo "Submitting OPES-Expanded score-PT (global shared bias)"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES}"
echo "  n_rounds=${N_ROUNDS} resume=${RESUME} seed=${SEED_EXPORT}"
echo "  systems=${SYSTEMS[*]}"
echo "  out_root=${OUT_ROOT}"
echo ""

submitted=0
skipped=0
failed=0
job_names=()
for sys in "${SYSTEMS[@]}"; do
  yaml_name="${YAML_FOR[${sys}]:-}"
  if [[ -z "${yaml_name}" ]]; then
    echo "  FAIL ${sys}: unknown system" >&2
    failed=$((failed + 1))
    continue
  fi
  yaml="${ROOT}/data/campaigns/studies/${yaml_name}"
  if [[ ! -f "${yaml}" ]]; then
    echo "  FAIL ${sys}: missing YAML ${yaml}" >&2
    failed=$((failed + 1))
    continue
  fi
  jname="opespt_${sys}"
  job_names+=("${jname}")
  if [[ "${DRY_RUN}" != "1" ]] && _cell_queued "${jname}"; then
    echo "  skip (queued) ${jname}"
    skipped=$((skipped + 1))
    continue
  fi
  cell="${OUT_ROOT}/${sys}"
  mkdir -p "${cell}" "${LOG_ROOT}"
  timing_path="${cell}/phase_timing.jsonl"
  qos="${QOS_FOR[${sys}]}"
  time_limit="${TIME_LIMIT[${sys}]}"
  mem="${MEM_FOR[${sys}]}"
  cpus="${CPUS_FOR[${sys}]}"
  rungs="$(_rung_count "${yaml}")"
  shoot_batch="${SHOOT_BATCH_FOR[${sys}]:-${rungs}}"
  if [[ "${shoot_batch}" -lt "${rungs}" ]]; then
    shoot_batch="${rungs}"
  fi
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
TPS_PHASE_TIMING="${PHASE_TIMING}",TPS_PHASE_TIMING_PATH="${timing_path}",\
PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
    "${SBATCH_FILE}")"
  rc=$?
  set -e
  if [[ "${rc}" -eq 0 && -n "${jobid:-}" ]]; then
    echo "  submitted ${jname} -> jobid=${jobid} rungs=${rungs} shoot_batch=${shoot_batch} qos=${qos}"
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
echo "Monitor: squeue -u ${SLURM_USER} -n opespt_*"

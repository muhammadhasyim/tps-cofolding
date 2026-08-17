#!/usr/bin/env bash
# Submit Boltz-2 stochastic-Heun class-ladder cells with flexible GPU placement.
#
# Uses the live-sized dense YAMLs (γ_hot / Q / rung count already chosen).
# Walltime and RAM are set per class from the gl056 L40S rates, with headroom
# for a dedicated GPU. Does not scancel anything, does not touch wrap 15907642
# or pg_boltz2_mek1 15857273 on gl031.
#
# Pattern (cav-hoomd style):
#   --partition=l40s_public,h200_public,a100_chemistry
#   --gres=gpu:1
#
# Usage:
#   bash scripts/slurm/submit_class_ladder_dense.sh
#   DRY_RUN=1 bash scripts/slurm/submit_class_ladder_dense.sh
#   SYSTEMS="chignolin cryptic" bash scripts/slurm/submit_class_ladder_dense.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
N_ROUNDS="${N_ROUNDS:-2000}"
RESUME="${RESUME:-auto}"
INTEGRATOR="${INTEGRATOR:-stochastic_heun}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-100}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
SHOOT_BATCH="${SHOOT_BATCH:-32}"
SEED_EXPORT="${SEED:-20260724}"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/class_ladder_dense_slurm}"
JOB_PREFIX="${JOB_PREFIX:-shd}"

# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-chignolin mek1 cryptic 1a9u kinase})

declare -A YAML_NAME=(
  [chignolin]="oneopes_chignolin_stochastic_heun_dense.yaml"
  [mek1]="oneopes_mek1_fzc_stochastic_heun_dense.yaml"
  [cryptic]="oneopes_cryptic_stochastic_heun_dense.yaml"
  [1a9u]="oneopes_mdd_1a9u_stochastic_heun_dense.yaml"
  [kinase]="oneopes_kinase_dfg_stochastic_heun_dense.yaml"
)

# Conservative sec/round from gl056 L40S (shared with gpu-burn). Dedicated
# cards should be faster. gpu168 is only used when 2000 rounds cannot fit
# in gpu48 (MaxWall 2d). Cluster cap: 4 GPUs with wall > 48h; wrap already
# holds one of those slots, so only the 139-rung cells use gpu168.
declare -A TIME_LIMIT=(
  [chignolin]="24:00:00"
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
  squeue -u "${USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

echo "Submitting stochastic-Heun class-ladder dense cells"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES}"
echo "  n_rounds=${N_ROUNDS} integrator=${INTEGRATOR} shoot_batch=${SHOOT_BATCH}"
echo "  systems=${SYSTEMS[*]}"
echo "  NOTE: never scancel 15262054, 15569008, 15907642 (wrap), or 15857273 (gl031)."
echo ""

submitted=0
skipped=0
failed=0
for sys in "${SYSTEMS[@]}"; do
  yaml="${ROOT}/data/campaigns/studies/${YAML_NAME[${sys}]:-}"
  if [[ -z "${YAML_NAME[${sys}]:-}" || ! -f "${yaml}" ]]; then
    echo "  FAIL ${sys}: missing YAML ${yaml}" >&2
    failed=$((failed + 1))
    continue
  fi
  jname="${JOB_PREFIX}_${sys}"
  if _cell_queued "${jname}"; then
    echo "  skip (queued) ${jname}"
    skipped=$((skipped + 1))
    continue
  fi
  cell="${OUT_ROOT}/${sys}"
  mkdir -p "${cell}"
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
    --qos="${qos}" \
    --time="${time_limit}" \
    --mem="${mem}" \
    --cpus-per-task="${cpus}" \
    --output="${ROOT}/logs/slurm/${jname}_%j.out" \
    --error="${ROOT}/logs/slurm/${jname}_%j.err" \
    --export=ALL,TARGET="${sys}",MODEL=boltz2,OUTPUT="${cell}",\
N_ROUNDS="${N_ROUNDS}",MODE=prod,RESUME="${RESUME}",SKIP_PREP=1,\
YAML_OVERRIDE="${yaml}",INTEGRATOR="${INTEGRATOR}",SEED="${SEED_EXPORT}",\
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL}",COLLECT_INTERVAL="${COLLECT_INTERVAL}",\
TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}",PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True" \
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

echo ""
echo "submitted=${submitted} skipped=${skipped} failed=${failed}"
if [[ "${DRY_RUN}" != "1" ]]; then
  squeue -u "${USER}" -o '%.18i %.12P %.20j %.8T %.12l %.10M %R' | head -40
fi
echo "Done. Monitor: squeue -u ${USER} -n ${JOB_PREFIX}_chignolin,${JOB_PREFIX}_mek1,${JOB_PREFIX}_cryptic,${JOB_PREFIX}_1a9u,${JOB_PREFIX}_kinase"
echo "NOTE: never scancel 15262054, 15569008, 15907642, or 15857273."

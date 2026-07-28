#!/usr/bin/env bash
# Submit score-tempering OneOPES smoke + 7-day production jobs for
# kinase DFG, cryptic apo/holo, and MEK1/FZC.
#
# Pattern mirrors cav-hoomd flexible GPU placement:
#   --partition=l40s_public,h200_public,a100_chemistry
#   --gres=gpu:1
#   --qos=gpu48  (48h walltime; use RESUME=auto + stable OUTPUT for restarts)
#
# Does NOT touch interactive/local GPU jobs on gl008.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
#   DRY_RUN=1 bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
#   SMOKE_ONLY=1 bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
#   PROD_ONLY=1 bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
#   STAGE=a PROD_ONLY=1 bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
#   STAGE=b PROD_ONLY=1 bash scripts/slurm/submit_oneopes_score_tempering_studies.sh
#   SYSTEMS="kinase cryptic" bash scripts/slurm/submit_oneopes_score_tempering_studies.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

SBATCH_FILE="${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm"
ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
# Any free GPU among these partitions (cav-hoomd style).
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public,a100_chemistry}"
GRES="${SLURM_TRAIN_GRES:-gpu:1}"
QOS="${SLURM_QOS:-gpu48}"
SMOKE_TIME="${SMOKE_TIME:-04:00:00}"
PROD_TIME="${PROD_TIME:-7-00:00:00}"
DRY_RUN="${DRY_RUN:-0}"
SMOKE_ONLY="${SMOKE_ONLY:-0}"
PROD_ONLY="${PROD_ONLY:-0}"
# Stage A = exploration (aggressive YAML, new output dirs).
# Stage B = frozen-bias production (stage_b YAML).
STAGE="${STAGE:-a}"
# shellcheck disable=SC2206
SYSTEMS=(${SYSTEMS:-kinase cryptic mek1})

_submit() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch $*" >&2
    printf '%s\n' "DRY_RUN_JOBID"
  else
    sbatch --parsable "$@"
  fi
}

echo "Submitting OneOPES score-tempering studies"
echo "  account=${ACCOUNT} partition=${PARTITION} gres=${GRES} qos=${QOS}"
echo "  systems=${SYSTEMS[*]}"
echo "  smoke_time=${SMOKE_TIME} prod_time=${PROD_TIME}"
echo ""

declare -A SMOKE_JOBS

if [[ "${PROD_ONLY}" != "1" ]]; then
  for sys in "${SYSTEMS[@]}"; do
    jobid="$(_submit \
      --job-name="st_smoke_${sys}" \
      --account="${ACCOUNT}" \
      --partition="${PARTITION}" \
      --gres="${GRES}" \
      --qos="${QOS}" \
      --time="${SMOKE_TIME}" \
      --export=ALL,SYSTEM="${sys}",MODE=smoke,RESUME=never,N_ROUNDS="${SMOKE_ROUNDS:-100}",FORCE_PREP=1 \
      "${SBATCH_FILE}")"
    SMOKE_JOBS["${sys}"]="${jobid}"
    echo "  smoke ${sys} -> ${jobid}"
  done
fi

if [[ "${SMOKE_ONLY}" == "1" ]]; then
  echo ""
  echo "SMOKE_ONLY=1; skipping production submits."
  squeue -u "${USER}" -n st_smoke_kinase,st_smoke_cryptic,st_smoke_mek1 2>/dev/null || true
  exit 0
fi

echo ""
echo "Submitting 7-day production jobs ..."
for sys in "${SYSTEMS[@]}"; do
  dep_args=()
  if [[ "${PROD_ONLY}" != "1" && -n "${SMOKE_JOBS[${sys}]:-}" && "${SMOKE_JOBS[${sys}]}" != "DRY_RUN_JOBID" ]]; then
    dep_args=(--dependency="afterok:${SMOKE_JOBS[${sys}]}")
  fi
  # Stable output dir (resume across walltime restarts if requeued).
  case "${STAGE}" in
    a|A|stage_a|explore)
      stage_tag="stage_a"
      yaml_override=""
      resume_mode="${RESUME:-auto}"
      yaml_override=""
      job_prefix="st_a"
      ;;
    b|B|stage_b|prod)
      stage_tag="stage_b"
      yaml_override=""
      resume_mode="${RESUME:-auto}"
      job_prefix="st_b"
      ;;
    *)
      echo "ERROR: unknown STAGE=${STAGE} (expected a|b)" >&2
      exit 2
      ;;
  esac
  case "${sys}" in
    kinase)
      out="outputs/oneopes/kinase_dfg_score_tempering_${stage_tag}"
      if [[ "${stage_tag}" == "stage_b" ]]; then
        yaml_override="data/campaigns/studies/oneopes_kinase_dfg_score_tempering_stage_b.yaml"
      fi
      ;;
    cryptic)
      out="outputs/oneopes/cryptic_score_tempering_${stage_tag}"
      if [[ "${stage_tag}" == "stage_b" ]]; then
        yaml_override="data/campaigns/studies/oneopes_cryptic_score_tempering_stage_b.yaml"
      fi
      ;;
    mek1)
      out="outputs/oneopes/mek1_fzc_score_tempering_${stage_tag}"
      if [[ "${stage_tag}" == "stage_b" ]]; then
        yaml_override="data/campaigns/studies/oneopes_mek1_fzc_score_tempering_stage_b.yaml"
      fi
      ;;
    *)
      out="outputs/oneopes/${sys}_score_tempering_${stage_tag}"
      ;;
  esac
  export_vars="ALL,SYSTEM=${sys},MODE=prod,RESUME=${resume_mode},N_ROUNDS=${PROD_ROUNDS:-500000},OUTPUT=${out},SKIP_PREP=0"
  if [[ -n "${yaml_override}" ]]; then
    export_vars+=",YAML=${yaml_override}"
  fi
  jobid="$(_submit \
    "${dep_args[@]}" \
    --job-name="${job_prefix}_${sys}" \
    --account="${ACCOUNT}" \
    --partition="${PARTITION}" \
    --gres="${GRES}" \
    --qos="${QOS}" \
    --time="${PROD_TIME}" \
    --export="${export_vars}" \
    "${SBATCH_FILE}")"
  if [[ "${#dep_args[@]}" -gt 0 ]]; then
    echo "  prod ${sys} -> ${jobid}  (afterok:${SMOKE_JOBS[${sys}]})"
  else
    echo "  prod ${sys} -> ${jobid}"
  fi
done

echo ""
if [[ "${DRY_RUN}" != "1" ]]; then
  squeue -u "${USER}" -o '%.18i %.12P %.20j %.8T %.10M %.6D %R' | head -40
fi
echo "Done. Monitor: squeue -u ${USER}"
echo "Logs: logs/slurm/oneopes_st_*.out"

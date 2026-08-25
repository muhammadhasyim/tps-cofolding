#!/usr/bin/env bash
# DEPRECATED: `tps-cofolding suite` is unregistered. Prefer replica-exchange study jobs.
# Submit the perturbation-as-model × target TPS-OPES-PT matrix.
#
# Models (7 ready): boltz2, shallow_msa_8, afsample3_p0.2, confornet_phi,
#                   decaf, protenix, of3p
# Targets (17): kinase cryptic chignolin mek1 + MDD×10 + ConforNets crypticpocket×3
#
# Default: 7 × 17 = 119 jobs under outputs/perturbation_ladder/{model}/{target}/
# Does NOT cancel interactive / already-running Stage-A jobs.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_perturbation_ladder_matrix.sh
#   DRY_RUN=1 TARGETS="kinase cryptic" MODELS="boltz2" bash scripts/slurm/submit_perturbation_ladder_matrix.sh
#   STAGE=pilot_hero bash scripts/slurm/submit_perturbation_ladder_matrix.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
PARTITION="${SLURM_PARTITION:-l40s_public,h200_public}"
GRES="${SLURM_TRAIN_GRES:-gpu:l40s:1}"
QOS="${SLURM_QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
DRY_RUN="${DRY_RUN:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/perturbation_ladder}"
MODE="${MODE:-prod}"
JOB_CAP="${JOB_CAP:-120}"
RESUME="${RESUME:-auto}"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 shallow_msa_8 afsample3_p0.2 confornet_phi decaf protenix of3p})

STAGE="${STAGE:-all}"
case "${STAGE}" in
  smoke)
    TARGETS=(${TARGETS:-kinase})
    MODELS=(${MODELS:-boltz2})
    N_ROUNDS="${N_ROUNDS:-100}"
    MODE="smoke"
    ;;
  pilot_hero)
    TARGETS=(${TARGETS:-kinase cryptic chignolin mek1})
    N_ROUNDS="${N_ROUNDS:-500000}"
    ;;
  mdd)
    TARGETS=(${TARGETS:-1a9u 1br5 1dzm 1qy1 1std 1sv3 2nq6 3nwb 4dgm 4huo})
    N_ROUNDS="${N_ROUNDS:-500000}"
    ;;
  confornets)
    TARGETS=(${TARGETS:-O74933 P0AEX9 P79345})
    N_ROUNDS="${N_ROUNDS:-500000}"
    ;;
  all|*)
    TARGETS=(${TARGETS:-kinase cryptic chignolin mek1 1a9u 1br5 1dzm 1qy1 1std 1sv3 2nq6 3nwb 4dgm 4huo O74933 P0AEX9 P79345})
    N_ROUNDS="${N_ROUNDS:-500000}"
    ;;
esac

_submit() {
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch $*" >&2
    printf '%s\n' "DRY_RUN_JOBID"
  else
    sbatch --parsable "$@"
  fi
}

_cell_done() {
  local cell="$1"
  local target_rounds="$2"
  # Done if LATEST checkpoint round >= target_rounds, or cell_meta status=done
  # with a completed_round marker written by the driver.
  if [[ -f "${cell}/cell_meta.json" ]]; then
    if grep -q '"status": "done"' "${cell}/cell_meta.json" 2>/dev/null; then
      return 0
    fi
  fi
  local latest="${cell}/checkpoints/LATEST"
  if [[ -f "${latest}" ]]; then
    local step
    step="$(tr -d '[:space:]' < "${latest}" || true)"
    # LATEST may contain a directory name like step_000000025000-...
    if [[ "${step}" =~ step_0*([0-9]+) ]]; then
      local n="${BASH_REMATCH[1]}"
      # strip leading zeros
      n=$((10#${n}))
      if (( n >= target_rounds )); then
        return 0
      fi
    fi
  fi
  return 1
}

_cell_queued() {
  # True if a pending/running SLURM job already owns this cell name.
  local model="$1"
  local target="$2"
  local jname="pl_${model}_${target}"
  squeue -u "${USER}" -h -n "${jname}" 2>/dev/null | grep -q .
}

n_planned=$(( ${#MODELS[@]} * ${#TARGETS[@]} ))
if (( n_planned > JOB_CAP )); then
  echo "ERROR: planned jobs ${n_planned} exceeds JOB_CAP=${JOB_CAP}. Reduce MODELS/TARGETS or raise JOB_CAP." >&2
  exit 2
fi

echo "Submitting perturbation-as-model matrix"
echo "  models=${MODELS[*]}"
echo "  targets=${TARGETS[*]}"
echo "  n_planned=${n_planned}  job_cap=${JOB_CAP}"
echo "  n_rounds=${N_ROUNDS}  mode=${MODE}"
echo "  out_root=${OUT_ROOT}"
echo ""

# Validate ids early via registry
pixi run --frozen python - <<PY
from tps_cofolding.config.model_registry import require_ready_model
from tps_cofolding.config.target_registry import require_target
models = """${MODELS[*]}""".split()
targets = """${TARGETS[*]}""".split()
for m in models:
    require_ready_model(m)
for t in targets:
    require_target(t)
print(f"validated {len(models)} models × {len(targets)} targets")
PY

submitted=0
skipped_done=0
skipped_queued=0
failed=0
for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    cell="${OUT_ROOT}/${model}/${target}"
    mkdir -p "${cell}"
    if _cell_done "${cell}" "${N_ROUNDS}"; then
      echo "  skip (done) ${model}/${target}"
      skipped_done=$((skipped_done + 1))
      continue
    fi
    if _cell_queued "${model}" "${target}"; then
      echo "  skip (queued) ${model}/${target}"
      skipped_queued=$((skipped_queued + 1))
      continue
    fi
    set +e
    jobid="$(_submit \
      --job-name="pl_${model}_${target}" \
      --account="${ACCOUNT}" \
      --partition="${PARTITION}" \
      --gres="${GRES}" \
      --qos="${QOS}" \
      --time="${TIME_LIMIT}" \
      --output="${ROOT}/logs/slurm/pl_%j_${model}_${target}.out" \
      --error="${ROOT}/logs/slurm/pl_%j_${model}_${target}.err" \
      --export=ALL,TARGET="${target}",MODEL="${model}",OUTPUT="${cell}",N_ROUNDS="${N_ROUNDS}",MODE="${MODE}",RESUME="${RESUME}",SKIP_PREP="${SKIP_PREP:-0}" \
      "${ROOT}/scripts/slurm/run_oneopes_score_tempering.slurm" 2>/tmp/pl_sbatch_err.$$)"
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 || -z "${jobid}" || "${jobid}" == *"error"* ]]; then
      echo "  FAIL ${model}/${target}: $(tr '\n' ' ' </tmp/pl_sbatch_err.$$)" >&2
      failed=$((failed + 1))
      # Stop on QOS submit-limit so we can re-run later without spamming.
      if grep -qi 'QOSMaxSubmitJobPerUserLimit' /tmp/pl_sbatch_err.$$ 2>/dev/null; then
        echo "Stopping early: QOSMaxSubmitJobPerUserLimit reached." >&2
        rm -f /tmp/pl_sbatch_err.$$
        break 2
      fi
      rm -f /tmp/pl_sbatch_err.$$
      continue
    fi
    rm -f /tmp/pl_sbatch_err.$$
    echo "  ${model}/${target} -> ${jobid}"
    submitted=$((submitted + 1))
  done
done

echo ""
echo "Submitted ${submitted} jobs (${skipped_done} skipped as done, ${skipped_queued} already queued, ${failed} failed)."
echo "Score + aggregate later with:"
echo "  pixi run python scripts/score_perturbation_ladder_matrix.py --root ${OUT_ROOT}"
echo "  pixi run tps-cofolding suite aggregate --results-dir ${OUT_ROOT} --output ${OUT_ROOT}/aggregate_report.json"

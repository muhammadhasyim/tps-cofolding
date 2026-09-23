#!/usr/bin/env bash
#SBATCH --job-name=ablation_5x11
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
# Generic --gres=gpu:1; a typed L40S GRES request trips QOSMaxGRESPerUser
# on this cluster and the job never starts.
#SBATCH --gres=gpu:1
#SBATCH --time=47:00:00
#SBATCH --array=0-54%2
# PreemptMode=REQUEUE on this cluster still cancels jobs that omit --requeue.
# QOSGrpGRES / partition-priority preemption then kills a healthy cell instead
# of putting it back in the queue (JobArrayTaskLimit / QOSMaxGRESPerUser still
# need the %N cap above; --requeue does not revive those hard failures).
#SBATCH --requeue
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --mail-user=mh7373@nyu.edu
#SBATCH --output=logs/slurm/ablation_%A_%a.out
#SBATCH --error=logs/slurm/ablation_%A_%a.err
#
# 5-method x 11-target OneOPES ablation (55 cells). Decode table lives in
# scripts/ablation_matrix.py — do not duplicate it here.
#
# Submit from repo root:
#   bash scripts/slurm/submit_ablation_matrix.sh
#   sbatch scripts/slurm/run_oneopes_ablation_array.slurm
#   ARRAY_THROTTLE=4 sbatch --array=0-54%4 scripts/slurm/run_oneopes_ablation_array.slurm
#   (%N is required. Unthrottled 0-54 dies: QOSMaxGRESPerUser,
#   JobArrayTaskLimit, and QOSGrpGRES preemption on l40s_public.)
#
# Override one cell (no array):
#   sbatch --export=ALL,CELL_INDEX=0 --array=0 scripts/slurm/run_oneopes_ablation_array.slurm
#
# Artifact smoke, five methods on one Boltz target, then assert the tree:
#   sbatch --export=ALL,MODE=smoke,OUT_ROOT=outputs/ablation_smoke,RESUME=never \
#     --array=0-4 scripts/slurm/run_oneopes_ablation_array.slurm
#   pixi run python scripts/check_ablation_artifacts.py \
#     --root outputs/ablation_smoke --target chignolin --min-snapshots 2

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

if [[ -n "${TARGET:-}" && -n "${METHOD:-}" ]]; then
  DECODE=(--target "${TARGET}" --method "${METHOD}")
else
  CELL_INDEX="${CELL_INDEX:-${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID or CELL_INDEX or TARGET+METHOD}}"
  DECODE=(--index "${CELL_INDEX}")
fi

SAVED_OUTPUT="${OUTPUT:-}"
SAVED_YAML="${YAML_OVERRIDE:-${YAML:-}}"
eval "$(pixi run --frozen -e default python "${ROOT}/scripts/ablation_matrix.py" "${DECODE[@]}" --export-shell)"
if [[ -n "${SAVED_OUTPUT}" ]]; then
  OUTPUT="${SAVED_OUTPUT}"
elif [[ -n "${OUT_ROOT:-}" ]]; then
  OUTPUT="${OUT_ROOT}/${TARGET}/${METHOD}"
fi
YAML="${SAVED_YAML:-${YAML}}"
RESUME="${RESUME:-auto}"
SEED="${SEED:-20260724}"

# MODE=smoke is the artifact check: a handful of rounds with every writer
# forced to fire, so check_ablation_artifacts.py has something to assert
# against. The campaign YAMLs set both cadences to 250 to match a 10,000-round
# production cell, so without the interval overrides a short run finishes
# before either writer ever triggers and the artifacts look missing for
# reasons that have nothing to do with the writers.
MODE="${MODE:-prod}"
case "${MODE}" in
  prod)
    N_ROUNDS="${N_ROUNDS:-10000}"
    ;;
  smoke)
    N_ROUNDS="${N_ROUNDS:-20}"
    CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-2}"
    STRUCTURE_DUMP_INTERVAL="${STRUCTURE_DUMP_INTERVAL:-2}"
    ;;
  *)
    echo "ERROR: unknown MODE=${MODE}; expected prod or smoke" >&2
    exit 1
    ;;
esac
PIXI_ENV="${PIXI_ENV:-default}"
export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"
PIXI="pixi run --frozen -e ${PIXI_ENV}"

echo "============================================================"
echo "ablation_5x11  cell=${LABEL}  index=${INDEX}"
echo "  host=$(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  MODE=${MODE}  N_ROUNDS=${N_ROUNDS}  RESUME=${RESUME}  SEED=${SEED}  PIXI_ENV=${PIXI_ENV}  MODEL_ID=${MODEL_ID}"
echo "  N_WALKERS=${N_WALKERS:-<yaml>}  SHOOT_BATCH=${SHOOT_BATCH:-<family-vram>}"
echo "  CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-<yaml>}  STRUCTURE_DUMP_INTERVAL=${STRUCTURE_DUMP_INTERVAL:-<yaml>}"
echo "  job=${SLURM_JOB_ID:-local}  array=${SLURM_ARRAY_TASK_ID:-}  qos=${SLURM_JOB_QOS:-}  partition=${SLURM_JOB_PARTITION:-}"
nvidia-smi || true
echo "============================================================"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  echo "       Generate the 55-cell table before submitting (scripts/ablation_matrix.py --list)." >&2
  exit 1
fi
if [[ -n "${QUERY_JSON}" && ! -f "${QUERY_JSON}" ]]; then
  echo "ERROR: missing OF3p query JSON: ${QUERY_JSON}" >&2
  exit 1
fi

pixi run --frozen -e default python - "${MODEL_ID}" <<'PY'
import sys
from tps_cofolding.config.model_registry import get_model

model_id = sys.argv[1]
try:
    spec = get_model(model_id)
except KeyError as exc:
    raise SystemExit(
        f"ERROR: model_id={model_id!r} is not registered; "
        "OF3p ablation cells need of3p_confornet_pf0708 in "
        "src/tps_cofolding/config/model_registry.py"
    ) from exc
print(f"model_ok id={spec.model_id} backend={spec.backend} pixi_env={spec.pixi_env}")
PY

mkdir -p "${OUTPUT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# Family VRAM ceiling (OF3p PF0708 OOM'd at 74; confirmed 32). Inverse-atom
# walker counts can exceed that; SHOOT_BATCH is the chunk, not the slot budget.
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
export TPS_COMPILE_BATCH_PAD="${TPS_COMPILE_BATCH_PAD:-${SHOOT_BATCH}}"
export TPS_COMPILE_BATCH_BUCKETS="${TPS_COMPILE_BATCH_BUCKETS:-4}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"

cat > "${OUTPUT}/cell_meta.json" <<EOF
{
  "target": "${TARGET}",
  "method": "${METHOD}",
  "label": "${LABEL}",
  "index": ${INDEX},
  "model_id": "${MODEL_ID}",
  "campaign_yaml": "${YAML}",
  "shoot_batch": ${SHOOT_BATCH},
  "n_rounds": ${N_ROUNDS},
  "mode": "${MODE}",
  "status": "running",
  "slurm_job_id": "${SLURM_JOB_ID:-}",
  "slurm_array_task_id": "${SLURM_ARRAY_TASK_ID:-}"
}
EOF

EXTRA=()
[[ -n "${QUERY_JSON}" ]] && EXTRA+=(--query-json "${QUERY_JSON}")
# Left unset in prod so the campaign YAML's own cadence stands. Both land in
# the checkpoint compatibility fingerprint, so a smoke cell cannot be resumed
# as a production cell by accident.
[[ -n "${CHECKPOINT_INTERVAL:-}" ]] && EXTRA+=(--checkpoint-interval "${CHECKPOINT_INTERVAL}")
[[ -n "${STRUCTURE_DUMP_INTERVAL:-}" ]] && EXTRA+=(--structure-dump-interval "${STRUCTURE_DUMP_INTERVAL}")

set -x
${PIXI} python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --n-walkers 1 \
  --seed "${SEED}" \
  --resume "${RESUME}" \
  --model-id "${MODEL_ID}" \
  "${EXTRA[@]}"
set +x

export OUTPUT
${PIXI} python - <<'PY'
import json, os, time
from pathlib import Path
out = Path(os.environ["OUTPUT"])
meta_path = out / "cell_meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
meta["status"] = "done"
meta["finished_unix"] = time.time()
cost_path = out / "compute_cost.json"
if cost_path.is_file():
    meta["compute_cost"] = json.loads(cost_path.read_text())
meta_path.write_text(json.dumps(meta, indent=2) + "\n")
print(f"updated {meta_path}")
PY

echo "Finished ${LABEL}: $(date)"
echo "OUTPUT=${OUTPUT}"

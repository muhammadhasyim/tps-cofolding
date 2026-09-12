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
#SBATCH --array=0-54%8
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
#
# Override one cell (no array):
#   sbatch --export=ALL,CELL_INDEX=0 --array=0 scripts/slurm/run_oneopes_ablation_array.slurm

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
N_ROUNDS="${N_ROUNDS:-10000}"
SEED="${SEED:-20260724}"
MODE="${MODE:-prod}"
PIXI_ENV="${PIXI_ENV:-default}"
export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"
PIXI="pixi run --frozen -e ${PIXI_ENV}"

echo "============================================================"
echo "ablation_5x11  cell=${LABEL}  index=${INDEX}"
echo "  host=$(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_ROUNDS=${N_ROUNDS}  RESUME=${RESUME}  SEED=${SEED}  PIXI_ENV=${PIXI_ENV}  MODEL_ID=${MODEL_ID}"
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
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH:-148}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"

cat > "${OUTPUT}/cell_meta.json" <<EOF
{
  "target": "${TARGET}",
  "method": "${METHOD}",
  "label": "${LABEL}",
  "index": ${INDEX},
  "model_id": "${MODEL_ID}",
  "campaign_yaml": "${YAML}",
  "n_rounds": ${N_ROUNDS},
  "status": "running",
  "slurm_job_id": "${SLURM_JOB_ID:-}",
  "slurm_array_task_id": "${SLURM_ARRAY_TASK_ID:-}"
}
EOF

EXTRA=()
[[ -n "${QUERY_JSON}" ]] && EXTRA+=(--query-json "${QUERY_JSON}")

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

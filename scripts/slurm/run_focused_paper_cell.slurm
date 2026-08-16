#!/usr/bin/env bash
#SBATCH --job-name=fp_cell
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public,h200_public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --time=47:00:00
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --mail-user=mh7373@nyu.edu
#SBATCH --output=logs/slurm/fp_%j_%x.out
#SBATCH --error=logs/slurm/fp_%j_%x.err
#
# Focused paper campaign cell: TARGET × MODEL × SAMPLER
#
# Exports:
#   TARGET=chignolin|cryptic|1qy1|1a9u|slc39
#   MODEL=boltz2|of3p|protenix|decaf|confornet_phi
#   SAMPLER=iid|opes|opes_pt
#   N_ROUNDS=500000  RESUME=auto  OUT_ROOT=outputs/focused_paper

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

TARGET="${TARGET:?set TARGET}"
MODEL="${MODEL:?set MODEL}"
SAMPLER="${SAMPLER:?set SAMPLER}"
STAGE="${STAGE:-a}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/focused_paper}"
RESUME="${RESUME:-auto}"
N_ROUNDS="${N_ROUNDS:-500000}"
MODE="${MODE:-prod}"
N_SAMPLES="${N_SAMPLES:-auto}"

eval "$(pixi run --frozen -e default python scripts/slurm/resolve_focused_cell.py \
  --target "${TARGET}" --model "${MODEL}" --sampler "${SAMPLER}" --stage "${STAGE}")"

PIXI_ENV="${PIXI_ENV:-default}"
export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"
PIXI="pixi run --frozen -e ${PIXI_ENV}"
OUTPUT="${OUT_ROOT}/${MODEL}/${TARGET}/${SAMPLER}"
mkdir -p "${OUTPUT}"

_mark_cell_failed() {
  local code=$?
  if [[ "${code}" -eq 0 ]]; then
    return 0
  fi
  export OUTPUT
  pixi run --frozen -e default python - <<'PY' || true
import json, os, time
from pathlib import Path
out = Path(os.environ["OUTPUT"])
meta_path = out / "cell_meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
meta["status"] = "failed"
meta["failed_unix"] = time.time()
meta_path.write_text(json.dumps(meta, indent=2) + "\n")
print(f"marked failed: {meta_path}")
PY
  return "${code}"
}

_write_cell_running_meta() {
  cat > "${OUTPUT}/cell_meta.json" <<EOF
{
  "target": "${TARGET}",
  "model": "${MODEL}",
  "sampler": "${SAMPLER}",
  "stage": "${STAGE}",
  "conditioning_id": "${CONDITIONING_ID}",
  "campaign_yaml": "${YAML}",
  "manifest": "${MANIFEST}",
  "n_rounds": ${N_ROUNDS},
  "status": "running",
  "slurm_job_id": "${SLURM_JOB_ID:-}"
}
EOF
}

echo "Focused cell TARGET=${TARGET} MODEL=${MODEL} SAMPLER=${SAMPLER} STAGE=${STAGE}"
echo "  OUTPUT=${OUTPUT}  YAML=${YAML}"

if [[ "${SAMPLER}" == "iid" ]]; then
  trap _mark_cell_failed EXIT
  _write_cell_running_meta
  ${PIXI} python scripts/run_focused_iid_baseline.py \
    --target "${TARGET}" \
    --model "${MODEL}" \
    --eval-yaml "${YAML}" \
    --output "${OUTPUT}" \
    --out-root "${OUT_ROOT}" \
    --n-rounds "${N_ROUNDS}" \
    --n-samples "${N_SAMPLES}" \
    --device cuda:0 \
    --score
  trap - EXIT
  exit 0
fi

# OPES paths share prep with score-tempering.
# Prep scripts need Boltz (default env), even when MODEL uses of3p/protenix/decaf.
PREP_PIXI="pixi run --frozen -e default"
if [[ "${SKIP_PREP:-0}" != "1" ]]; then
  case "${TARGET}" in
    kinase) ${PREP_PIXI} python scripts/prep_pilot_kinase_dfg.py --device cuda:0 ;;
    cryptic) ${PREP_PIXI} python scripts/prep_pilot_cryptic_apo_holo.py --device cuda:0 ;;
    chignolin) ;;
    slc39) ${PREP_PIXI} python scripts/prep_confornets_slc39.py --ids slc39 --device cuda:0 ;;
    O74933|P0AEX9|P79345)
      ${PREP_PIXI} python scripts/prep_confornets_crypticpocket.py --ids "${TARGET}" --device cuda:0
      ;;
    *)
      if [[ ! -e "${PREP_MARK}" || ! -f "${NATIVE_MARK}" ]]; then
        echo "ERROR: missing prep for ${TARGET}" >&2
        exit 1
      fi
      ;;
  esac
fi

if [[ "${MODE}" == "smoke" ]]; then
  N_ROUNDS="${N_ROUNDS:-200}"
  RESUME="${RESUME:-never}"
fi

_write_cell_running_meta
trap _mark_cell_failed EXIT

EXTRA=()
[[ -n "${OF3P_QUERY_JSON:-}" ]] && EXTRA+=(--query-json "${OF3P_QUERY_JSON}")
[[ -n "${PROTENIX_JSON:-}" ]] && EXTRA+=(--protenix-json "${PROTENIX_JSON}")

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
# DeCAF large proteins (cryptic/1a9u/kinase/mek1) can tip over 80GB; allow
# allocator expansion. Harmless on Boltz chassis.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
INTEGRATOR="${INTEGRATOR:-euler}"
set -x
${PIXI} python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --integrator "${INTEGRATOR}" \
  --seed 20260727 \
  --n-walkers 1 \
  --collect-replica0-interval 50 \
  --checkpoint-interval 5000 \
  --checkpoint-keep-last 4 \
  --resume "${RESUME}" \
  --reshuffle-prob 0.35 \
  --model-id "${MODEL}" \
  "${EXTRA[@]}"
set +x

export OUTPUT="${OUTPUT}"
${PIXI} python - <<PY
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

trap - EXIT
echo "Finished ${TARGET}/${MODEL}/${SAMPLER}: $(date)"

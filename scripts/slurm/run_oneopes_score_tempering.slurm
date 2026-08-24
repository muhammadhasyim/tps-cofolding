#!/usr/bin/env bash
#SBATCH --job-name=oneopes_st
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public,h200_public
# QOS is set by submit scripts via sbatch --qos= (gpu48 default; gpu168 for long A100 runs).
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
# GRES type is set by submit scripts (gpu:l40s:1 on L40S; gpu:1 on A100).
#SBATCH --time=47:00:00
#SBATCH --mail-type=BEGIN,FAIL,END
#SBATCH --mail-user=mh7373@nyu.edu
#SBATCH --output=logs/slurm/oneopes_st_%x_%j.out
#SBATCH --error=logs/slurm/oneopes_st_%x_%j.err
#
# OneOPES score-tempering study for a TARGET (+ optional MODEL perturbation).
#
# Preferred exports (perturbation matrix):
#   TARGET=kinase|cryptic|chignolin|mek1|1a9u|...|P0AEX9
#   MODEL=boltz2|shallow_msa_8|afsample3_p0.2|confornet_phi
#
# Legacy export (still supported):
#   SYSTEM=kinase|cryptic|mek1   (implies MODEL=boltz2)
#
# Optional:
#   N_ROUNDS=500000
#   RESUME=auto|never
#   MODE=smoke|prod
#   SKIP_PREP=0|1
#   OUTPUT=...   (default: outputs/perturbation_ladder/${MODEL}/${TARGET}/)
#   SHOOT_BATCH=256   replicas per generate_suffix launch; lower it only if a
#                     cell runs out of device memory
#   NGPU=2            torchrun data-parallel shoot on N consecutive GPUs

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

MODE="${MODE:-prod}"
SKIP_PREP="${SKIP_PREP:-0}"
RESUME="${RESUME:-auto}"
SEED="${SEED:-20260724}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-50}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-5000}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-4}"
N_WALKERS="${N_WALKERS:-1}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.35}"

# Resolve TARGET / MODEL (legacy SYSTEM → TARGET + boltz2)
if [[ -n "${TARGET:-}" ]]; then
  :
elif [[ -n "${SYSTEM:-}" ]]; then
  TARGET="${SYSTEM}"
else
  echo "ERROR: set TARGET=... or legacy SYSTEM=kinase|cryptic|mek1" >&2
  exit 2
fi
MODEL="${MODEL:-boltz2}"

# Resolve paths from registries (use default env for the resolver itself)
eval "$(pixi run --frozen -e default python scripts/slurm/resolve_matrix_cell.py --target "${TARGET}" --model "${MODEL}")"

# Production Stage-B (and other callers) may force a YAML after registry resolve.
# resolve_matrix_cell always emits Stage-A aggressive campaign paths by default.
if [[ -n "${YAML_OVERRIDE:-}" ]]; then
  YAML="${YAML_OVERRIDE}"
  echo "YAML_OVERRIDE applied: ${YAML}"
fi

# Backend-specific pixi environment (of3p/decaf/protenix vs default Boltz chassis)
PIXI_ENV="${PIXI_ENV:-${TPS_COFOLDING_PIXI_ENV:-default}}"
PIXI="pixi run --frozen -e ${PIXI_ENV}"
echo "Using PIXI_ENV=${PIXI_ENV} BACKEND=${BACKEND:-}"

if [[ "${MODE}" == "smoke" ]]; then
  N_ROUNDS="${N_ROUNDS:-100}"
  OUTPUT="${OUTPUT:-outputs/perturbation_ladder/${MODEL}/${TARGET}_smoke_slurm${SLURM_JOB_ID}}"
  RESUME="${RESUME:-never}"
else
  N_ROUNDS="${N_ROUNDS:-500000}"
  OUTPUT="${OUTPUT:-outputs/perturbation_ladder/${MODEL}/${TARGET}}"
fi

echo "============================================================"
echo "OneOPES score tempering  TARGET=${TARGET}  MODEL=${MODEL}  MODE=${MODE}"
echo "  host=$(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_ROUNDS=${N_ROUNDS}  RESUME=${RESUME}"
echo "  CONDITIONING_ID=${CONDITIONING_ID}"
echo "  job=${SLURM_JOB_ID:-local}  qos=${SLURM_JOB_QOS:-}  partition=${SLURM_JOB_PARTITION:-}"
nvidia-smi || true
echo "============================================================"

need_prep=0
if [[ "${SKIP_PREP}" != "1" ]]; then
  if [[ ! -e "${PREP_MARK}" ]]; then
    need_prep=1
  fi
  if [[ ! -f "${NATIVE_MARK}" ]]; then
    need_prep=1
  fi
fi

FORCE_PREP="${FORCE_PREP:-0}"
if [[ "${need_prep}" == "1" || "${FORCE_PREP}" == "1" ]]; then
  echo "Running prep for TARGET=${TARGET} (FORCE_PREP=${FORCE_PREP}) ..."
  case "${TARGET}" in
    kinase)
      ${PIXI} python scripts/prep_pilot_kinase_dfg.py --device cuda:0 --force-prep --force-natives
      ;;
    cryptic)
      ${PIXI} python scripts/prep_pilot_cryptic_apo_holo.py --device cuda:0 --force-prep --force-natives
      ;;
    mek1)
      if [[ ! -e "${PREP_MARK}" ]]; then
        ${PIXI} python scripts/prep_hero_mek1_fzc_7xlp.py --device cuda:0
      fi
      ${PIXI} python scripts/prep_mek1_heavy_native.py --force
      ;;
    O74933|P0AEX9|P79345)
      ${PIXI} python scripts/prep_confornets_crypticpocket.py --ids "${TARGET}" --device cuda:0 --force-natives
      ;;
    *)
      if [[ "${TARGET_GROUP}" == "mdd" ]]; then
        echo "ERROR: MDD prep for ${TARGET} is missing (${PREP_MARK} / ${NATIVE_MARK})." >&2
        echo "       MDD panel prep is expected to already exist under cache/boltz_prep/mdd/." >&2
        exit 1
      fi
      echo "ERROR: no prep recipe for TARGET=${TARGET}" >&2
      exit 1
      ;;
  esac
  echo "Prep finished: $(date)"
else
  echo "Prep caches present; skipping prep."
fi

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi
if [[ ! -f "${NATIVE_MARK}" ]]; then
  echo "ERROR: missing native marker after prep: ${NATIVE_MARK}" >&2
  exit 1
fi

mkdir -p "${OUTPUT}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
# cross_replica_shoot_batch_cap() defaults to 8, which splits a 58-rung ladder
# into eight sequential denoiser launches per round. Shoot the whole ladder in
# one launch unless a cell asks for less (small-memory GPUs).
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH:-256}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"
NGPU="${NGPU:-1}"
INTEGRATOR="${INTEGRATOR:-euler}"

# Record cell contract for aggregation / compute-cost
cat > "${OUTPUT}/cell_meta.json" <<EOF
{
  "target": "${TARGET}",
  "model": "${MODEL}",
  "conditioning_id": "${CONDITIONING_ID}",
  "campaign_yaml": "${YAML}",
  "manifest": "${MANIFEST}",
  "n_rounds": ${N_ROUNDS},
  "status": "running",
  "slurm_job_id": "${SLURM_JOB_ID:-}"
}
EOF

EXTRA=()
[[ -n "${OF3P_QUERY_JSON:-}" ]] && EXTRA+=(--query-json "${OF3P_QUERY_JSON}")
[[ -n "${PROTENIX_JSON:-}" ]] && EXTRA+=(--protenix-json "${PROTENIX_JSON}")
[[ -n "${CHECKPOINT:-}" ]] && EXTRA+=(--checkpoint "${CHECKPOINT}")
# Particle Gibbs / shoot-mode passthrough (default single when unset).
[[ -n "${SHOOT_MODE:-}" ]] && EXTRA+=(--shoot-mode "${SHOOT_MODE}")
[[ -n "${N_PARTICLES:-}" ]] && EXTRA+=(--n-particles "${N_PARTICLES}")
if [[ -n "${STRICT_LAYOUT:-}" ]]; then
  if [[ "${STRICT_LAYOUT}" == "0" || "${STRICT_LAYOUT}" == "false" ]]; then
    EXTRA+=(--no-strict-layout)
  else
    EXTRA+=(--strict-layout)
  fi
fi

set -x
if [[ "${NGPU}" -gt 1 ]]; then
  export TPS_DETERMINISTIC_ROW_RNG=1
  ${PIXI} python -m torch.distributed.run --nproc_per_node="${NGPU}" \
    -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${YAML}" \
    --output "${OUTPUT}" \
    --n-rounds "${N_ROUNDS}" \
    --device cuda:0 \
    --integrator "${INTEGRATOR}" \
    --seed "${SEED}" \
    --n-walkers "${N_WALKERS}" \
    --collect-replica0-interval "${COLLECT_INTERVAL}" \
    --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
    --checkpoint-keep-last "${CHECKPOINT_KEEP_LAST}" \
    --resume "${RESUME}" \
    --reshuffle-prob "${RESHUFFLE_PROB}" \
    --model-id "${MODEL}" \
    "${EXTRA[@]}"
else
  ${PIXI} python -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${YAML}" \
    --output "${OUTPUT}" \
    --n-rounds "${N_ROUNDS}" \
    --device cuda:0 \
    --integrator "${INTEGRATOR}" \
    --seed "${SEED}" \
    --n-walkers "${N_WALKERS}" \
    --collect-replica0-interval "${COLLECT_INTERVAL}" \
    --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
    --checkpoint-keep-last "${CHECKPOINT_KEEP_LAST}" \
    --resume "${RESUME}" \
    --reshuffle-prob "${RESHUFFLE_PROB}" \
    --model-id "${MODEL}" \
    "${EXTRA[@]}"
fi
set +x

# Mark done + record wall time from SLURM if available
export OUTPUT
${PIXI} python - <<'PY'
import json, os, time
from pathlib import Path
out = Path(os.environ["OUTPUT"])
meta_path = out / "cell_meta.json"
meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
meta["status"] = "done"
meta["finished_unix"] = time.time()
# Prefer driver's own compute-cost artifact if present
cost_path = out / "compute_cost.json"
if cost_path.is_file():
    meta["compute_cost"] = json.loads(cost_path.read_text())
meta_path.write_text(json.dumps(meta, indent=2) + "\n")
print(f"updated {meta_path}")
PY

echo "Finished TARGET=${TARGET} MODEL=${MODEL} MODE=${MODE}: $(date)"
echo "OUTPUT=${OUTPUT}"

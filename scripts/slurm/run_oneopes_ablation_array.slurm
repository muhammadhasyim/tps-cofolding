#!/usr/bin/env bash
#SBATCH --job-name=ablation_5x11
#SBATCH --account=torch_pr_283_chemistry
# Fallback when sbatch'd without submit_ablation_matrix.sh overrides. Prefer any
# eligible GPU pool (submit script passes a comma-separated --partition list).
#SBATCH --partition=l40s_public,h200_public,a100_chemistry
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
# Generic --gres=gpu:1; a typed L40S GRES request trips QOSMaxGRESPerUser
# on this cluster and the job never starts.
#SBATCH --gres=gpu:1
#SBATCH --time=47:00:00
#SBATCH --array=0-54%55
# PreemptMode=REQUEUE on this cluster still cancels jobs that omit --requeue, so
# QOSGrpGRES / partition-priority preemption would kill a healthy cell outright.
# Optional self-throttle: submit_ablation_matrix.sh or ``--array=0-54%N``.
# Cluster QOS (QOSMaxGRESPerUser, JobArrayTaskLimit) still caps concurrency.
#SBATCH --requeue
#SBATCH --open-mode=append
# Early warning 1800s (30 min) before the hard --time limit, sent to the batch
# script only (B:). A round is 60-230s; --signal at the hard limit itself
# already reaches python directly (Slurm signals the whole job cgroup), but
# KillWait=30s there is shorter than one round, so the round-boundary
# checkpoint check in oneopes_checkpoint.py never gets to run. 1800s of slack
# is enough for the in-flight round to finish and checkpoint on SIGUSR1.
#SBATCH --signal=B:USR1@1800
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
#   ARRAY_THROTTLE=4 bash scripts/slurm/submit_ablation_matrix.sh  # optional %N cap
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

# shellcheck source=scripts/slurm/lib/pixi_env.sh
source "${ROOT}/scripts/slurm/lib/pixi_env.sh"

if [[ -n "${TARGET:-}" && -n "${METHOD:-}" ]]; then
  DECODE=(--target "${TARGET}" --method "${METHOD}")
else
  CELL_INDEX="${CELL_INDEX:-${SLURM_ARRAY_TASK_ID:?set SLURM_ARRAY_TASK_ID or CELL_INDEX or TARGET+METHOD}}"
  DECODE=(--index "${CELL_INDEX}")
fi

SAVED_OUTPUT="${OUTPUT:-}"
SAVED_YAML="${YAML_OVERRIDE:-${YAML:-}}"
eval "$(pixi run --frozen -e default python "${ROOT}/scripts/ablation_matrix.py" "${DECODE[@]}" --export-shell)"
export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"
# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"
if [[ -n "${SAVED_OUTPUT}" ]]; then
  OUTPUT="${SAVED_OUTPUT}"
elif [[ -n "${OUT_ROOT:-}" ]]; then
  OUTPUT="${OUT_ROOT}/${TARGET}/${METHOD}"
fi
# shellcheck source=scripts/slurm/lib/offload_guard.sh
source "${ROOT}/scripts/slurm/lib/offload_guard.sh"
offload_guard "${OUTPUT}"
YAML="${SAVED_YAML:-${YAML}}"
RESUME="${RESUME:-auto}"
# One generation on disk. The previous copy is removed before the new one is
# staged, so a long array cannot fill the quota with keep_last history.
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-1}"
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

# shellcheck source=scripts/slurm/lib/gpu_burn_companion.sh
source "${ROOT}/scripts/slurm/lib/gpu_burn_companion.sh"
GPU_BURN_COMPANION_ENABLED=0
GPU_BURN_COMPANION_JSON=false
if gpu_burn_companion_needed; then
  GPU_BURN_COMPANION_ENABLED=1
  GPU_BURN_COMPANION_JSON=true
fi

echo "============================================================"
echo "ablation_5x11  cell=${LABEL}  index=${INDEX}"
echo "  host=$(hostname)  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset}"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  MODE=${MODE}  N_ROUNDS=${N_ROUNDS}  RESUME=${RESUME}  SEED=${SEED}  PIXI_ENV=${PIXI_ENV}  MODEL_ID=${MODEL_ID}  CHECKPOINT_KEEP_LAST=${CHECKPOINT_KEEP_LAST}"
echo "  N_WALKERS=${N_WALKERS:-<yaml>}  SHOOT_BATCH=${SHOOT_BATCH:-<family-vram>}"
echo "  CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL:-<yaml>}  STRUCTURE_DUMP_INTERVAL=${STRUCTURE_DUMP_INTERVAL:-<yaml>}"
echo "  job=${SLURM_JOB_ID:-local}  array=${SLURM_ARRAY_TASK_ID:-}  qos=${SLURM_JOB_QOS:-}  partition=${SLURM_JOB_PARTITION:-}"
echo "  gpu_burn_companion=${GPU_BURN_COMPANION_JSON} target_util=${GPU_BURN_TARGET_UTIL:-75}"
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
export TPS_PHASE_TIMING="${TPS_PHASE_TIMING:-1}"
echo "  SHOOT_BATCH=${SHOOT_BATCH} (TPS_CROSS_REPLICA_SHOOT_BATCH / TPS_COMPILE_BATCH_PAD)"

# Node-local Triton cache per job. Array tasks compiling the same kernels into
# the shared NFS cache under .cache/triton died with ESTALE / errno 521 while
# reading each other's half-replaced .ptx files (OCC_13226 cells 32, 33).
# Inductor's FX cache stays shared, so only the PTX/cubin step is repeated.
# pixi's [activation.env] resets TRITON_CACHE_DIR, so the value is re-applied
# with env(1) inside `pixi run` below. LOCAL_TRITON_CACHE=0 keeps the shared one.
#
# An empty cache also rebuilds Triton's C launcher stubs, which #include
# cuda.h. The pixi envs ship no CUDA headers (the shared cache only works
# because its stubs were built long ago); pixi_env.sh points gcc at the node's
# CUDA toolkit, and nodes without one keep the shared cache.
if [[ "${LOCAL_TRITON_CACHE:-1}" == "1" && ! -f "${CUDA_HEADER_DIR:-/usr/local/cuda/include}/cuda.h" ]]; then
  echo "WARN: no CUDA headers on $(hostname); using the shared Triton cache" >&2
  LOCAL_TRITON_CACHE=0
fi
if [[ "${LOCAL_TRITON_CACHE:-1}" == "1" ]]; then
  # TRITON_CACHE_TAG separates cells packed into one job (run_oneopes_packed.slurm),
  # which share SLURM_JOB_ID and would otherwise remove each other's cache on exit.
  export TRITON_CACHE_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/tps_triton_${SLURM_JOB_ID:-$$}${TRITON_CACHE_TAG:+_${TRITON_CACHE_TAG}}"
  mkdir -p "${TRITON_CACHE_DIR}"
  _cleanup_local_triton() { rm -rf "${TRITON_CACHE_DIR}"; }
else
  _cleanup_local_triton() { :; }
fi
trap '_cleanup_local_triton' EXIT
echo "  TRITON_CACHE_DIR=${TRITON_CACHE_DIR}"

# Quick label for the status page only: the study's own manifest is the
# authority. A missing key or any failure falls back to the af3 default.
INTEGRATOR="$(pixi run --frozen -e default python -c 'import sys, yaml; d = yaml.safe_load(open(sys.argv[1])) or {}; print((d.get("rollout") or {}).get("integrator") or "af3")' "${YAML}" 2>/dev/null | tail -n 1 || true)"
INTEGRATOR="${INTEGRATOR:-af3}"

cat > "${OUTPUT}/cell_meta.json" <<EOF
{
  "target": "${TARGET}",
  "method": "${METHOD}",
  "label": "${LABEL}",
  "index": ${INDEX},
  "model_id": "${MODEL_ID}",
  "integrator": "${INTEGRATOR}",
  "campaign_yaml": "${YAML}",
  "shoot_batch": ${SHOOT_BATCH},
  "n_rounds": ${N_ROUNDS},
  "mode": "${MODE}",
  "status": "running",
  "gpu_burn_companion": ${GPU_BURN_COMPANION_JSON},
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

if (( GPU_BURN_COMPANION_ENABLED )); then
  gpu_burn_companion_start || echo "WARN: gpu_burn companion failed to start" >&2
  trap 'gpu_burn_companion_stop; _cleanup_local_triton' EXIT ERR INT
fi

set -x
${PIXI} env TRITON_CACHE_DIR="${TRITON_CACHE_DIR}" python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --n-walkers 1 \
  --seed "${SEED}" \
  --resume "${RESUME}" \
  --checkpoint-keep-last "${CHECKPOINT_KEEP_LAST}" \
  --model-id "${MODEL_ID}" \
  "${EXTRA[@]}" &
run_pid=$!
set +x

# Forward Slurm's early SIGUSR1 (see --signal above) to the python process.
# Bash's own default disposition for SIGUSR1 is to terminate the script
# without forwarding anything to children, so this trap is required even
# though the run_oneopes_ablation_array.slurm process itself is what Slurm
# signals. Both the direct PID (pixi run typically execs into python,
# replacing itself) and a cmdline-pattern match are signalled, belt and
# suspenders, in case an extra wrapper layer is ever interposed.
_forward_usr1() {
  echo "SIGUSR1 received at $(date); forwarding to run_pid=${run_pid}" >&2
  kill -USR1 "${run_pid}" 2>/dev/null || true
  pkill -USR1 -f 'tps_cofolding.evaluation.tps.studies.oneopes' 2>/dev/null || true
}
trap '_forward_usr1' USR1

# `wait` can return early (with the signal-forwarding trap having fired)
# without the backgrounded run actually exiting; loop until it is gone. See
# https://www.gnu.org/software/bash/manual/bash.html#Job-Control-Builtins.
run_rc=""
while [[ -z "${run_rc}" ]]; do
  # `|| rc=$?`, not a bare wait: the USR1 trap makes wait return >128, and
  # under set -e that exited the script, so Slurm killed python before the
  # requested checkpoint was written.
  rc=0
  wait "${run_pid}" || rc=$?
  if kill -0 "${run_pid}" 2>/dev/null; then
    continue
  fi
  run_rc="${rc}"
done
if [[ "${run_rc}" -ne 0 ]]; then
  exit "${run_rc}"
fi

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

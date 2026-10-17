#!/bin/bash
#SBATCH --job-name=oneopes_campaign
#SBATCH --account=torch_pr_283_chemistry
# gpu168 is a separate per-user GPU pool (4 GPUs, >48 h to 7-day walltime) from the
# gpu48 pool the ablation 5x11 array fills, so these jobs never take its slots.
#SBATCH --partition=a100_chemistry
#SBATCH --qos=gpu168
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
#SBATCH --gres=gpu:1
#SBATCH --time=7-00:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
# Early warning before the hard limit so the in-flight round can finish and
# checkpoint (see run_oneopes_ablation_array.slurm for why 1800 s).
#SBATCH --signal=B:USR1@1800
#SBATCH --output=logs/slurm/campaign_%x_%j.out
#
# Single OneOPES campaign from an explicit YAML.
#
#   sbatch --job-name=rnp_8c3u --export=ALL,YAML=data/campaigns/studies/rnp_duality/oneopes_rnp_8c3u_t9c_composite_metad.yaml,OUTPUT=outputs/rnp_duality/rnp_8c3u_t9c/composite_metad \
#       scripts/slurm/run_oneopes_campaign.slurm
#
# Env: YAML, OUTPUT (required); N_ROUNDS (10000), RESUME (auto), SEED (YAML),
# SHOOT_BATCH (148), MODEL_ID (boltz2), PIXI_ENV (default), CHECKPOINT_INTERVAL
# and STRUCTURE_DUMP_INTERVAL (YAML cadence unless set; smoke runs set both).
#
# RUN_ROOT is the checkout whose pixi environment, weights and prep caches
# the job uses, and its working directory (default: where sbatch was called).
# CODE_ROOT, when set, is another checkout of the repository (a git worktree)
# whose src/ is imported in place of RUN_ROOT's.

set -euo pipefail
ROOT="${RUN_ROOT:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"
# shellcheck source=scripts/slurm/lib/pixi_env.sh
source "${ROOT}/scripts/slurm/lib/pixi_env.sh"

: "${YAML:?set YAML to the campaign file}"
: "${OUTPUT:?set OUTPUT to the run directory}"
# shellcheck source=scripts/slurm/lib/offload_guard.sh
source "${ROOT}/scripts/slurm/lib/offload_guard.sh"
offload_guard "${OUTPUT}"
# shellcheck source=scripts/slurm/lib/quota_guard.sh
source "${ROOT}/scripts/slurm/lib/quota_guard.sh"
quota_guard "${OUTPUT}"
N_ROUNDS="${N_ROUNDS:-10000}"
RESUME="${RESUME:-auto}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
MODEL_ID="${MODEL_ID:-boltz2}"
PIXI_ENV="${PIXI_ENV:-default}"
CHECKPOINT_KEEP_LAST="${CHECKPOINT_KEEP_LAST:-1}"
PIXI="pixi run --frozen -e ${PIXI_ENV}"
export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"

if [[ "${LOCAL_TRITON_CACHE:-1}" == "1" && ! -f "${CUDA_HEADER_DIR:-/usr/local/cuda/include}/cuda.h" ]]; then
  LOCAL_TRITON_CACHE=0
fi
if [[ "${LOCAL_TRITON_CACHE:-1}" == "1" ]]; then
  export TRITON_CACHE_DIR="${SLURM_TMPDIR:-${TMPDIR:-/tmp}}/tps_triton_${SLURM_JOB_ID:-$$}"
  mkdir -p "${TRITON_CACHE_DIR}"
  trap 'rm -rf "${TRITON_CACHE_DIR}"' EXIT
fi

export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
export TPS_COMPILE_BATCH_PAD="${TPS_COMPILE_BATCH_PAD:-${SHOOT_BATCH}}"
export TPS_COMPILE_BATCH_BUCKETS="${TPS_COMPILE_BATCH_BUCKETS:-4}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"
export TPS_PHASE_TIMING="${TPS_PHASE_TIMING:-1}"

echo "============================================================"
echo "oneopes campaign  job=${SLURM_JOB_ID:-local}  host=$(hostname)  $(date)"
echo "  YAML=${YAML}  OUTPUT=${OUTPUT}  N_ROUNDS=${N_ROUNDS}  RESUME=${RESUME}"
echo "  MODEL_ID=${MODEL_ID}  SHOOT_BATCH=${SHOOT_BATCH}  qos=${SLURM_JOB_QOS:-}  partition=${SLURM_JOB_PARTITION:-}"
echo "  ROOT=${ROOT}  CODE_ROOT=${CODE_ROOT:-${ROOT}}"
nvidia-smi || true
echo "============================================================"
[[ -f "${YAML}" ]] || { echo "ERROR: missing ${YAML}" >&2; exit 1; }
mkdir -p "${OUTPUT}"

EXTRA=()
[[ -n "${SEED:-}" ]] && EXTRA+=(--seed "${SEED}")
[[ -n "${CHECKPOINT_INTERVAL:-}" ]] && EXTRA+=(--checkpoint-interval "${CHECKPOINT_INTERVAL}")
[[ -n "${STRUCTURE_DUMP_INTERVAL:-}" ]] && EXTRA+=(--structure-dump-interval "${STRUCTURE_DUMP_INTERVAL}")

# pixi's [activation.env] resets TRITON_CACHE_DIR; re-apply the node-local one.
ENVV=(env)
[[ -n "${TRITON_CACHE_DIR:-}" ]] && ENVV+=(TRITON_CACHE_DIR="${TRITON_CACHE_DIR}")
[[ -n "${CODE_ROOT:-}" ]] && ENVV+=(PYTHONPATH="${CODE_ROOT}/src${PYTHONPATH:+:${PYTHONPATH}}")
${PIXI} "${ENVV[@]}" python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" --output "${OUTPUT}" --n-rounds "${N_ROUNDS}" --device cuda:0 --n-walkers 1 \
  --resume "${RESUME}" --checkpoint-keep-last "${CHECKPOINT_KEEP_LAST}" --model-id "${MODEL_ID}" \
  "${EXTRA[@]}" &
run_pid=$!
_forward_usr1() {
  echo "SIGUSR1 received at $(date); forwarding to run_pid=${run_pid}" >&2
  kill -USR1 "${run_pid}" 2>/dev/null || true
  pkill -USR1 -f 'tps_cofolding.evaluation.tps.studies.oneopes' 2>/dev/null || true
}
trap '_forward_usr1' USR1
run_rc=""
while [[ -z "${run_rc}" ]]; do
  # `|| rc=$?`, not a bare wait: the USR1 trap makes wait return >128, and
  # under set -e that exited the script, so Slurm killed python before the
  # requested checkpoint was written.
  rc=0
  wait "${run_pid}" || rc=$?
  if kill -0 "${run_pid}" 2>/dev/null; then continue; fi
  run_rc="${rc}"
done
echo "Finished: $(date) rc=${run_rc}"
exit "${run_rc}"

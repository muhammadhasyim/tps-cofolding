#!/usr/bin/env bash
# Submit a long-lived 2-GPU wrap job (any GPU type): in-job gpu-burn monitor (~100% util) + sleep infinity.
# Always use this script — a bare `--wrap="sleep infinity"` has no burn and gets cancelled as idle.
#
# Usage (from repo root):
#   bash scripts/slurm/submit_wrap_l40s_gpu_burn.sh
#
# SSH into the allocation after BEGIN mail:
#   srun --jobid=<JOBID> --pty bash
#
# Optional verify-only watcher (does not start burn — monitor runs in the batch job):
#   JOB_ID=<id> nohup bash scripts/slurm/watch_wrap_job_gpu_burn.sh >> logs/gpu_burn/wrap_watch.log 2>&1 &
#
# Environment overrides:
#   SLURM_ACCOUNT SLURM_PARTITION SLURM_TIME SLURM_CPUS SLURM_MEM SLURM_GRES
#   GPU_BURN_GPUS GPU_BURN_MAX_VRAM_MB GPU_BURN_TARGET_UTIL GPU_BURN_PIXI_ENV
#   MAIL_USER  DRY_RUN=1  SLURM_DEPENDENCY
#   WRAP_PAYLOAD_SCRIPT  a script (path from the repo root) started with nohup once the burn is verified, beside it,
#                        e.g. scripts/paper/string_drag/local_queue.sh; its output goes to logs/slurm/wrap/payload-<job>.log

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

SLURM_ACCOUNT="${SLURM_ACCOUNT:-torch_pr_283_chemistry}"
SLURM_PARTITION="${SLURM_PARTITION:-}"  # empty = let the cluster pick any GPU partition (L40S/A100/H200...)
SLURM_TIME="${SLURM_TIME:-72:00:00}"
SLURM_CPUS="${SLURM_CPUS:-4}"
SLURM_MEM="${SLURM_MEM:-64G}"
SLURM_GRES="${SLURM_GRES:-gpu:2}"
JOB_NAME="${JOB_NAME:-wrap}"
MAIL_USER="${MAIL_USER:-${USER}@nyu.edu}"
SLURM_DEPENDENCY="${SLURM_DEPENDENCY:-}"
GPU_BURN_GPUS="${GPU_BURN_GPUS:-0,1}"
GPU_BURN_MAX_VRAM_MB="${GPU_BURN_MAX_VRAM_MB:-0}"
GPU_BURN_TARGET_UTIL="${GPU_BURN_TARGET_UTIL:-100}"
GPU_BURN_PIXI_ENV="${GPU_BURN_PIXI_ENV:-default}"
DRY_RUN="${DRY_RUN:-0}"
WRAP_PAYLOAD_SCRIPT="${WRAP_PAYLOAD_SCRIPT:-}"

WRAP_CMD=$(cat <<EOF
set -euo pipefail
ROOT='${ROOT}'
cd "\${ROOT}"
export ROOT
source scripts/pixi/env.sh
export PATH="/scratch/\${USER}/.pixi/bin:\${PATH}"
command -v pixi >/dev/null || { echo "ERROR: pixi not on PATH" >&2; exit 1; }
export GPU_BURN_GPUS='${GPU_BURN_GPUS}'
export GPU_BURN_TARGET_UTIL='${GPU_BURN_TARGET_UTIL}'
export GPU_BURN_MAX_VRAM_MB='${GPU_BURN_MAX_VRAM_MB}'
export GPU_BURN_PIXI_ENV='${GPU_BURN_PIXI_ENV}'
export GPU_BURN_ALLOW_PAUSE=0
mkdir -p logs/gpu_burn cache
rm -f logs/gpu_burn/PAUSE logs/gpu_burn/monitor.lock
for gpu in \$(echo "\${GPU_BURN_GPUS}" | tr ',' ' '); do
  bash scripts/monitor_gpu_burn.sh --reset-block "\${gpu}" 2>/dev/null || true
done
nohup bash scripts/monitor_gpu_burn.sh >> logs/gpu_burn/wrap_sbatch.log 2>&1 &
mon_pid=\$!
echo "\${mon_pid}" > logs/gpu_burn/monitor.pid
echo "gpu-burn monitor pid=\${mon_pid} (gpus=\${GPU_BURN_GPUS}, target=\${GPU_BURN_TARGET_UTIL}%, max_vram_mb=\${GPU_BURN_MAX_VRAM_MB})"
sleep 120
n_burn=\$(pgrep -fc "scripts/gpu_burn.py" || true)
nvidia-smi --query-gpu=index,name,utilization.gpu --format=csv >&2
if (( n_burn < \$(echo "\${GPU_BURN_GPUS}" | tr ',' '\n' | wc -l) )); then
  echo "ERROR: gpu-burn not running on all GPUs after 120s (found \${n_burn}); see logs/gpu_burn/gpu_burn_device*.log" >&2
  exit 1
fi
echo "gpu-burn verified on \$(hostname): \${n_burn} burn processes"
payload='${WRAP_PAYLOAD_SCRIPT}'
if [[ -n "\${payload}" ]]; then
  nohup bash "\${payload}" >> "logs/slurm/wrap/payload-\${SLURM_JOB_ID}.log" 2>&1 &
  echo "payload \${payload} pid=\$!"
fi
sleep infinity
EOF
)

SBATCH_ARGS=(
  --account="${SLURM_ACCOUNT}"
  --cpus-per-task="${SLURM_CPUS}"
  --mem="${SLURM_MEM}"
  --gres="${SLURM_GRES}"
  --time="${SLURM_TIME}"
  --job-name="${JOB_NAME}"
  --chdir="${ROOT}"
  --output="${ROOT}/logs/slurm/wrap/slurm-%j.out"
  --error="${ROOT}/logs/slurm/wrap/slurm-%j.err"
  --mail-type=BEGIN
  --mail-user="${MAIL_USER}"
  --wrap "${WRAP_CMD}"
)

mkdir -p "${ROOT}/logs/slurm/wrap"

if [[ -n "${SLURM_PARTITION}" ]]; then
  SBATCH_ARGS+=(--partition="${SLURM_PARTITION}")
fi

if [[ -n "${SLURM_DEPENDENCY}" ]]; then
  SBATCH_ARGS+=(--dependency="${SLURM_DEPENDENCY}")
fi

if [[ "${DRY_RUN}" == "1" ]]; then
  printf 'DRY_RUN: sbatch'
  printf ' %q' "${SBATCH_ARGS[@]}"
  printf '\n'
  exit 0
fi

sbatch "${SBATCH_ARGS[@]}"

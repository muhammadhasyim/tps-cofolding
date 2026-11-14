#!/usr/bin/env bash
#SBATCH --job-name=drag
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public,h200_public,a100_chemistry
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --gres=gpu:1
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/string_drag_%x_%j.out

# One system dragged along its model string on one GPU (scripts/paper/string_drag). A start that is already on disk
# is kept, so a job that is preempted or follows an interrupted run continues where it stopped.
# NOT the usual route (14 Nov 2026): a drag alone leaves the GPU far below 100% utilization, and idle GPU jobs get
# cancelled, so the drags run inside a wrap beside its gpu-burn (scripts/paper/string_drag/local_queue.sh). The
# 16-GPU gpu48 pool is also usually full of production cells; the 4-GPU pool needs --qos=gpu168 --time=49:00:00.
#   sbatch --job-name=drag_p38_apo_amber --export=ALL,SYSTEM=p38_apo,BACKEND=amber scripts/slurm/run_string_drag.slurm
# Optional: REPS (8), TAG, EXTRA (further arguments of scripts.paper.string_drag.run).
set -euo pipefail
cd "${CODE_ROOT:-/scratch/mh7373/tps-cofolding}"
SYSTEM=${SYSTEM:?}
BACKEND=${BACKEND:?}
TAG=${TAG:-}
export OMP_NUM_THREADS=1 PYTHONPATH=src:.
echo "string drag ${SYSTEM} ${BACKEND}${TAG} host=$(hostname) job=${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader
if [ "${BACKEND}" = amber ]; then
  # OpenMM lives in its own environment and needs NVRTC 13.3 preloaded for CUDA.
  LD_PRELOAD=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13 \
    /scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python -P -m scripts.paper.string_drag.run "${SYSTEM}" \
    --backend amber --platform CUDA --gtol 0.1 --max-inner 3000 --replicates "${REPS:-8}" --workers 4 --verbose \
    ${TAG:+--tag "${TAG}"} ${EXTRA:-}
else
  .pixi/envs/default/bin/python -m scripts.paper.string_drag.run "${SYSTEM}" \
    --backend amaro --device cuda --gtol 0.2 --max-inner 1500 --replicates "${REPS:-8}" --workers "${WORKERS:-2}" --verbose \
    ${TAG:+--tag "${TAG}"} ${EXTRA:-}
fi
.pixi/envs/default/bin/python -m scripts.paper.string_drag.report "${SYSTEM}" "${BACKEND}" ${TAG:+--tag "${TAG}"}

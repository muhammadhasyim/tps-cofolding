#!/usr/bin/env bash
# Run AMBER string-scoring shards on one GPU of a running wrap job, beside its gpu-burn (which keeps the GPU at
# 100%). Launch from the login/compute shell as a long-lived job step:
#   nohup srun --jobid=<wrap> --overlap -N1 -n1 -c4 bash scripts/slurm/run_amber_strings_wrap.sh <gpu> cond:shard:nshards ... &
# -c4 gives the step the whole job cpuset; -c1 pins every step to the same core, so two loops share one CPU.
# Shards are resumable (amber_strings_job skips scored frames), so a killed wrap loses at most one frame per step.
set -uo pipefail
cd /scratch/mh7373/tps-cofolding
gpu=$1; shift
export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1
if [[ "$(nvidia-smi)" =~ CUDA\ (UMD\ )?Version:\ 13\.3 ]]; then  # no pipe: grep -q under pipefail is always false
  export LD_PRELOAD=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13
fi
for spec in "$@"; do
  IFS=: read -r cond shard n <<< "$spec"
  echo "[$(date +%F' '%T)] gpu $gpu: $cond shard $shard/$n"
  .pixi/envs/default/bin/python -W ignore -m scripts.analysis.eftu_pooled_mbar.amber_strings_job \
    --cond "$cond" --shard "$shard" --n-shards "$n" --platform CUDA
done
echo "[$(date +%F' '%T)] gpu $gpu: all shards done"

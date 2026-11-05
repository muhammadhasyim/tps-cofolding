#!/usr/bin/env bash
# Restrained-AMBER scoring of a case-figure route frame list (scripts/analysis/eftu_pooled_mbar/route_frames.py) on
# one GPU, either as a step on another running job's GPU or inside its own GPU job:
#   nohup srun --jobid=<job> --overlap -N1 -n1 -c2 bash scripts/slurm/run_amber_route.sh <gpu> <root> cond:shard:nshards ... &
# Shards are resumable (amber_strings_job skips scored frames). A separate file from run_amber_strings_wrap.sh, which
# running wrap loops are executing (bash reads a running script by offset, so it must not be edited under them).
set -uo pipefail
cd /scratch/mh7373/tps-cofolding
gpu=$1; root=$2; shift 2
export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1
if [[ "$(nvidia-smi)" =~ CUDA\ (UMD\ )?Version:\ 13\.3 ]]; then  # no pipe: grep -q under pipefail is always false
  export LD_PRELOAD=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13
fi
for spec in "$@"; do
  IFS=: read -r cond shard n <<< "$spec"
  echo "[$(date +%F' '%T)] gpu $gpu: $cond shard $shard/$n"
  .pixi/envs/default/bin/python -W ignore -m scripts.analysis.eftu_pooled_mbar.amber_strings_job \
    --root "$root" --cond "$cond" --shard "$shard" --n-shards "$n" --platform CUDA ${LIMIT:+--limit "$LIMIT"}
done
echo "[$(date +%F' '%T)] gpu $gpu: all shards done"

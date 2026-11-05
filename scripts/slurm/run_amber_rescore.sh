#!/usr/bin/env bash
# Assembly re-score (amber_strings_job --rescore-assembly) of one condition's string/AMARO frames on one GPU, as a step
# on another running job's GPU:
#   nohup srun --jobid=<job> --overlap -N1 -n1 -c2 bash scripts/slurm/run_amber_rescore.sh <gpu> <cond> <protocol> <tag> shard:nshards ... &
# Resumable and safe beside other writers: the job skips frames already scored under <protocol> in any shard file and
# re-checks before every batch. A separate file from run_amber_strings_wrap.sh and run_amber_route.sh, which running
# loops execute (bash reads a running script by offset, so it must not be edited under them).
set -uo pipefail
cd /scratch/mh7373/tps-cofolding
gpu=$1; cond=$2; protocol=$3; tag=$4; shift 4
export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1
if [[ "$(nvidia-smi)" =~ CUDA\ (UMD\ )?Version:\ 13\.3 ]]; then  # no pipe: grep -q under pipefail is always false
  export LD_PRELOAD=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13
fi
for spec in "$@"; do
  IFS=: read -r shard n <<< "$spec"
  echo "[$(date +%F' '%T)] $(hostname -s) gpu $gpu: $cond rescore $protocol shard $shard/$n"
  .pixi/envs/default/bin/python -W ignore -m scripts.analysis.eftu_pooled_mbar.amber_strings_job \
    --cond "$cond" --shard "$shard" --n-shards "$n" --platform CUDA --tag "$tag" --rescore-assembly "$protocol"
done
echo "[$(date +%F' '%T)] $(hostname -s) gpu $gpu: all shards done"

#!/usr/bin/env bash
# Restrained-AMBER scoring of string/AMARO frames as a step on another running job's GPU, from a frame-list root of its
# own (e.g. amber_strings_hop: frames chosen to avoid the slices running wrap loops are scoring; results/ is a link to
# amber_strings/results, so finished frames count everywhere):
#   nohup srun --jobid=<job> --overlap -N1 -n1 -c2 bash scripts/slurm/run_amber_hop.sh <gpu> <root> <tag> cond:shard:nshards ... &
# Resumable; the job re-checks every shard file before each batch. A separate file from run_amber_strings_wrap.sh,
# which running wrap loops execute (bash reads a running script by offset, so it must not be edited under them).
set -uo pipefail
cd /scratch/mh7373/tps-cofolding
gpu=$1; root=$2; tag=$3; shift 3
export CUDA_VISIBLE_DEVICES=$gpu PYTHONPATH=src:. OMP_NUM_THREADS=1 OPENMM_CPU_THREADS=1
if [[ "$(nvidia-smi)" =~ CUDA\ (UMD\ )?Version:\ 13\.3 ]]; then  # no pipe: grep -q under pipefail is always false
  export LD_PRELOAD=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13
fi
for spec in "$@"; do
  IFS=: read -r cond shard n <<< "$spec"
  echo "[$(date +%F' '%T)] $(hostname -s) gpu $gpu: $cond shard $shard/$n ($root)"
  .pixi/envs/default/bin/python -W ignore -m scripts.analysis.eftu_pooled_mbar.amber_strings_job \
    --root "$root" --cond "$cond" --shard "$shard" --n-shards "$n" --platform CUDA --tag "$tag"
done
echo "[$(date +%F' '%T)] $(hostname -s) gpu $gpu: all shards done"

#!/bin/bash
#SBATCH --job-name=md_basins
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=10
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/local/energetics/md_%j.log
# Basin-persistence MD (scripts/energetics/md_run.py): every "NAME:NS" argument runs as its own process on the one GPU
# (implicit-solvent systems of a few thousand atoms leave most of a GPU idle). Wall budget per start: MINUTES.
#   sbatch scripts/energetics/run_md.slurm 200 mek1_pose1_crystal_0:30 chignolin_folded_0:200 ...
set -u
cd /scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2
PY=/scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python
MINUTES=$1; shift
export OMP_NUM_THREADS=1
pids=()
for spec in "$@"; do
  name=${spec%%:*}; ns=${spec##*:}
  $PY scripts/energetics/md_run.py "$name" --ns "$ns" --minutes "$MINUTES" --platform CUDA \
    > "logs/local/energetics/md_${SLURM_JOB_ID}_${name}.log" 2>&1 &
  pids+=($!)
done
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
for p in "${pids[@]}"; do wait "$p" || echo "process $p exited $?"; done
nvidia-smi --query-gpu=name,utilization.gpu,memory.used --format=csv
# MM/GBSA of the ligand runs on this GPU (the login node is too busy); persistence is rerun anywhere later
if [[ "$*" == *mek1_* ]]; then
  $PY scripts/energetics/md_analyze.py --platform CUDA > "logs/local/energetics/md_${SLURM_JOB_ID}_analyze.log" 2>&1
fi
echo done

#!/bin/bash
#SBATCH --job-name=energ_amber
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=a100_chemistry,h200_public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=32G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/energ_amber_%j.out
#
# AMBER ff14SB + GAFF 2.11 scoring of the complexes (200 drawn rows per cell) and the all-atom configurational
# temperature on 40 of them (scripts/progress_report/energetics_ensemble.py, stage amber; amber_ff env, OpenMM CUDA).
# Resumable; rerun to continue. The CUDA 13.3 nvrtc preload is only needed when the node's driver reports CUDA 13.3.
#
#   sbatch scripts/slurm/run_energetics_amber.slurm
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 PYTHONPATH="${ROOT}/src:${ROOT}"
nvidia-smi --query-gpu=name,driver_version,memory.used --format=csv
if nvidia-smi | grep -qE "CUDA (UMD )?Version: 13\.3"; then
  export LD_PRELOAD=/scratch/mh7373/envs/nvrtc_cuda133/.pixi/envs/default/lib/libnvrtc.so.13
fi
CELLS="p38_gg5:iid p38_sb2_gg5:iid mek1:iid 1a9u:iid p38_gg5:composite_metad p38_sb2_gg5:composite_metad mek1:composite_metad 1a9u:composite_metad p38_gg5:composite_explore p38_sb2_gg5:composite_explore mek1:composite_explore 1a9u:composite_explore p38_gg5:opes_metad p38_sb2_gg5:opes_metad mek1:opes_metad 1a9u:opes_metad p38_gg5:opes_explore p38_sb2_gg5:opes_explore 1a9u:opes_explore 1a9u:opes_metad_nofreeze 1a9u:opes_explore_nofreeze"
/scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python -P -m scripts.slurm.energetics_queue --stage amber \
    --python /scratch/mh7373/envs/amber_ff/.pixi/envs/default/bin/python --cells ${CELLS} --wait-minutes 180 \
    --extra --platform CUDA --amber-n 200 --tconf-n 40

#!/bin/bash
#SBATCH --job-name=energ_amaro
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=a100_chemistry,h200_public
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=48G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/energ_amaro_%j.out
#
# AMARO energy, |grad U|^2, virial and Hutchinson Laplacian on the drawn rows of the frozen matrix
# (scripts/progress_report/energetics_ensemble.py, stage amaro). Resumable; rerun to continue after a timeout.
# Cells are passed as arguments after the group name:
#
#   sbatch scripts/slurm/run_energetics_amaro.slurm protein
#   sbatch scripts/slurm/run_energetics_amaro.slurm complex
set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 PYTHONPATH="${ROOT}/src:${ROOT}"
case "${1:-protein}" in
  protein) CELLS="p38_apo:iid kinase:composite_metad kinase:composite_explore cryptic:composite_metad cryptic:composite_explore p38_apo:composite_metad p38_apo:composite_explore chignolin:iid chignolin:opes_metad chignolin:opes_explore chignolin:composite_metad chignolin:composite_explore kinase:opes_metad kinase:opes_explore cryptic:opes_metad cryptic:opes_explore" ;;
  complex) CELLS="p38_gg5:iid p38_sb2_gg5:iid mek1:iid 1a9u:iid p38_gg5:composite_metad p38_sb2_gg5:composite_metad mek1:composite_metad 1a9u:composite_metad p38_gg5:composite_explore p38_sb2_gg5:composite_explore mek1:composite_explore 1a9u:composite_explore p38_gg5:opes_metad p38_sb2_gg5:opes_metad mek1:opes_metad 1a9u:opes_metad p38_gg5:opes_explore p38_sb2_gg5:opes_explore 1a9u:opes_explore 1a9u:opes_metad_nofreeze 1a9u:opes_explore_nofreeze" ;;
  *) echo "group must be protein or complex"; exit 2 ;;
esac
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv
/scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python -P -m scripts.slurm.energetics_queue --stage amaro \
    --python /scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python --cells ${CELLS} --wait-minutes 120 \
    --extra --device cuda:0 --chunk 64 --max-atoms 65536 --probes 1 --lap-n 3000

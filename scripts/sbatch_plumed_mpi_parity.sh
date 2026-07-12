#!/usr/bin/env bash
#SBATCH --job-name=plumed-mpi-parity
#SBATCH --nodes=1
#SBATCH --ntasks=2
#SBATCH --cpus-per-task=1
#SBATCH --time=00:10:00
#SBATCH --output=outputs/plumed_mpi_parity_%j.log

set -euo pipefail
REPO="${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
cd "$REPO"

export PLUMED_KERNEL="$REPO/.cache/plumed_mpi/lib/libplumedKernel.so"
export PATH="$REPO/.cache/plumed_mpi/bin:$REPO/.pixi/envs/plumed-build/bin:$REPO/.pixi/envs/default/bin:$PATH"
export LD_LIBRARY_PATH="$REPO/.pixi/envs/default/lib:$REPO/.pixi/envs/plumed-build/lib:${LD_LIBRARY_PATH:-}"

OUT="$REPO/outputs/plumed_walkers_mpi_${SLURM_JOB_ID:-local}"
mkdir -p "$OUT"

echo "PLUMED_KERNEL=$PLUMED_KERNEL"
grep -i '^has mpi' "$REPO/.cache/plumed_mpi/lib/plumed/src/config/config.txt"

# Prefer Slurm-native launch on the cluster; fall back to mpirun.
if command -v srun >/dev/null 2>&1 && [[ -n "${SLURM_JOB_ID:-}" ]]; then
  srun --mpi=pmix -n 2 python scripts/run_plumed_walkers_mpi_parity.py --output "$OUT"
else
  mpirun -n 2 --oversubscribe python scripts/run_plumed_walkers_mpi_parity.py --output "$OUT"
fi

echo "== summary =="
cat "$OUT/walkers_mpi_parity.json"

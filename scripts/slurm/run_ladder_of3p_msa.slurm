#!/usr/bin/env bash
#SBATCH --job-name=ladder_of3p_msa
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/slurm/ladder_of3p_msa_%x_%j.out
#SBATCH --error=logs/slurm/ladder_of3p_msa_%x_%j.err
#
# Local AF2 jackhmmer/hhblits MSA for one transfer-ladder rung.
# All I/O is on $SCRATCH. Set RUNG=TM_0287v2 (etc).
set -euo pipefail

ROOT="${ROOT:-/scratch/mh7373/tps-cofolding}"
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"

export TMPDIR="${SCRATCH}/tmp/ladder-msa/${SLURM_JOB_ID:-local}"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export SINGULARITY_CACHEDIR="${SCRATCH}/.singularity"
export APPTAINER_CACHEDIR="${SCRATCH}/.singularity"
export SINGULARITY_TMPDIR="${SCRATCH}/tmp/singularity"
export APPTAINER_TMPDIR="${SCRATCH}/tmp/singularity"
export PYTHONPATH="${WT}/src:${WT}${PYTHONPATH:+:$PYTHONPATH}"
unset LD_PRELOAD

mkdir -p "${TMPDIR}" "${SINGULARITY_CACHEDIR}" "${SINGULARITY_TMPDIR}" \
  "${WT}/logs/slurm" "${XDG_CACHE_HOME}"
cd "${WT}"

if [[ -z "${RUNG:-}" ]]; then
  echo "ERROR: set RUNG=TM_0287v2|TT_C0976|CYME_CMD148C_out|wlaB_out|P60338" >&2
  exit 2
fi

echo "============================================================"
echo "ladder AF2 MSA  RUNG=${RUNG}  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "  ncpu=${SLURM_CPUS_PER_TASK:-}  mem=${SLURM_MEM_PER_NODE:-}  TMPDIR=${TMPDIR}"
echo "============================================================"

PY="${ROOT}/.pixi/envs/default/bin/python"
if [[ ! -x "${PY}" ]]; then
  PY="${ROOT}/.pixi/envs/of3p/bin/python"
fi

"${PY}" -u scripts/search_ladder_of3p_msa_af2.py --rungs "${RUNG}" ${FORCE:+--force}
echo "Finished RUNG=${RUNG}: $(date)"

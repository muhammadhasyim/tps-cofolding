#!/usr/bin/env bash
#SBATCH --job-name=colabfold_db
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=256G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm/colabfold_db_%j.out
#SBATCH --error=logs/slurm/colabfold_db_%j.err
#
# Download and index ColabFold MMseqs2 databases on $SCRATCH.
# Resume-safe via *_READY markers. Re-submit the same sbatch if it times out.
#
# Default SKIP_TEMPLATES=1: UniRef30 + ColabFold env DB + pdb100 sequences only.
# That skips PDB mmCIF rsync, which is what used to stall the old installer.
#
# After success:
#   ls $COLABFOLD_DB_DIR/{UNIREF30_READY,COLABDB_READY,PDB_READY}
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/../.." && pwd)}"
WT="${WT:-${ROOT}}"
SCRATCH="${SCRATCH:-/scratch/mh7373}"
export COLABFOLD_DB_DIR="${COLABFOLD_DB_DIR:-${SCRATCH}/colabfolddb}"
export SKIP_TEMPLATES="${SKIP_TEMPLATES:-1}"
export FAST_PREBUILT_DATABASES="${FAST_PREBUILT_DATABASES:-1}"
export ARIA_NUM_CONN="${ARIA_NUM_CONN:-8}"
export MMSEQS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-32}"
export MMSEQS_FORCE_MERGE=1
unset LD_PRELOAD

mkdir -p "${WT}/logs/slurm" "${COLABFOLD_DB_DIR}"
cd "${COLABFOLD_DB_DIR}"

GENAI_BIN="${GENAI_BIN:-${SCRATCH}/miniforge3/envs/genai-tps/bin}"
if [[ -x "${GENAI_BIN}/mmseqs" ]]; then
  export PATH="${GENAI_BIN}:${PATH}"
fi

if ! command -v mmseqs >/dev/null 2>&1; then
  echo "ERROR: mmseqs not found. Expected ${GENAI_BIN}/mmseqs" >&2
  exit 2
fi
if ! command -v aria2c >/dev/null 2>&1 && ! command -v wget >/dev/null 2>&1 && ! command -v curl >/dev/null 2>&1; then
  echo "ERROR: need aria2c, wget, or curl" >&2
  exit 2
fi

SETUP_SH="${SETUP_SH:-${WT}/scripts/vendor/colabfold_setup_databases.sh}"
if [[ ! -f "${SETUP_SH}" ]]; then
  echo "ERROR: missing ${SETUP_SH}" >&2
  exit 2
fi

if [[ -f "${COLABFOLD_DB_DIR}/uniref30_2302.tar.gz" ]] \
    && ! gzip -t "${COLABFOLD_DB_DIR}/uniref30_2302.tar.gz" 2>/dev/null; then
  echo "Removing corrupt uniref30_2302.tar.gz"
  rm -f "${COLABFOLD_DB_DIR}/uniref30_2302.tar.gz"
fi
if [[ -f "${COLABFOLD_DB_DIR}/colabfold_envdb_202108.tar.gz" ]] \
    && ! gzip -t "${COLABFOLD_DB_DIR}/colabfold_envdb_202108.tar.gz" 2>/dev/null; then
  echo "Removing corrupt colabfold_envdb_202108.tar.gz"
  rm -f "${COLABFOLD_DB_DIR}/colabfold_envdb_202108.tar.gz"
fi

echo "============================================================"
echo "ColabFold DB  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "  dir=${COLABFOLD_DB_DIR}"
echo "  skip_templates=${SKIP_TEMPLATES}  fast_prebuilt=${FAST_PREBUILT_DATABASES}"
echo "  mmseqs=$(command -v mmseqs)  aria2c=$(command -v aria2c || true)"
echo "============================================================"
mmseqs version 2>&1 | head -1 || true

if [[ "${SKIP_TEMPLATES}" == "1" ]]; then
  touch "${COLABFOLD_DB_DIR}/SKIP_TEMPLATES"
fi

bash "${SETUP_SH}" "${COLABFOLD_DB_DIR}"

echo ""
echo "Ready markers:"
ls -la "${COLABFOLD_DB_DIR}"/*_READY 2>/dev/null || echo "(none)"
echo "Finished: $(date)"

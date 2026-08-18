#!/usr/bin/env bash
# Submit ColabFold pieces for TM_0287v2 official diversity.
# msa: public API align-msa-server + rebuild OF3 batch (cs, hours).
# db:  local UniRef30 + env DB download/index (cs, up to 24 h, resume-safe).
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"

MODE="${1:-msa}"
case "${MODE}" in
  msa)
    sbatch --export=ALL,FORCE="${FORCE:-0}" \
      "${WT}/scripts/slurm/run_tm0287v2_colabfold_msa.slurm"
    ;;
  db)
    sbatch --export=ALL \
      "${WT}/scripts/slurm/setup_colabfold_databases.slurm"
    ;;
  *)
    echo "usage: $0 msa|db" >&2
    exit 2
    ;;
esac

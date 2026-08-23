# Resolve the tps-cofolding checkout for membrane Slurm jobs.
# Greene copies the #SBATCH script under /opt/slurm/data. BASH_SOURCE then
# points at the spool, so dirname/../.. is /opt/slurm/data and
# mkdir logs/slurm fails with Permission denied (jobs 15993861-15993894).
#
# Source this file; it sets ROOT and WT. Do not use BASH_SOURCE of the
# #SBATCH file. Prefer SLURM_SUBMIT_DIR (submitter cwd) or an exported ROOT
# that actually contains the runner.
_membrane_is_repo() {
  local cand="$1"
  [[ -n "${cand}" && -f "${cand}/scripts/run_membrane_official_diversity.sh" && -f "${cand}/scripts/membrane_targets.py" ]]
}

_membrane_resolve_root() {
  local cand
  for cand in "${SLURM_SUBMIT_DIR:-}" "${ROOT:-}" "${WT:-}"; do
    if _membrane_is_repo "${cand}"; then
      (cd "${cand}" && pwd)
      return 0
    fi
  done
  echo "ERROR: cannot find tps-cofolding checkout (SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-unset} ROOT=${ROOT:-unset})" >&2
  echo "Greene may have copied this script to a spool dir; pass ROOT= via sbatch --export." >&2
  return 2
}

if ! ROOT="$(_membrane_resolve_root)"; then
  return 2 2>/dev/null || exit 2
fi
WT="${ROOT}"

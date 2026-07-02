#!/usr/bin/env bash
# Submit paper production SLURM jobs (F2 panel + F5 memorization).
#
# Usage (from repo root, after pilot is green):
#   bash scripts/slurm/submit_paper_production.sh
#
# Env overrides:
#   CHAIN_F5=1          submit F5 with afterok dependency on F2 array (default: 1)
#   DRY_RUN=1           print sbatch commands without submitting

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

mkdir -p "${ROOT}/logs"

# shellcheck source=scripts/slurm/lib/slurm_defaults.sh
source "${ROOT}/scripts/slurm/lib/slurm_defaults.sh"

DRY_RUN="${DRY_RUN:-0}"
CHAIN_F5="${CHAIN_F5:-0}"
# afterok on a job array requires every array task to succeed; use afterany if
# CHAIN_F5=1 and you only need F2 to finish (including partial failures).
F5_DEPENDENCY="${F5_DEPENDENCY:-afterany}"

_submit() {
    if [[ "${DRY_RUN}" == "1" ]]; then
        echo "DRY_RUN: $*"
    else
        "$@"
    fi
}

echo "Submitting F2 MDD panel array (10 targets) ..."
F2_JOB="$(_submit sbatch \
    --account="${SLURM_ACCOUNT}" \
    --partition="${SLURM_PARTITION}" \
    scripts/slurm/run_paper_f2_panel.slurm)"
echo "${F2_JOB}"

F2_JOBID="${F2_JOB##* }"

if [[ "${CHAIN_F5}" == "1" ]]; then
    echo "Submitting F5 memorization array (${F5_DEPENDENCY} F2 job ${F2_JOBID}) ..."
    F5_JOB="$(_submit sbatch \
        --dependency="${F5_DEPENDENCY}:${F2_JOBID}" \
        --account="${SLURM_ACCOUNT}" \
        --partition="${SLURM_PARTITION}" \
        scripts/slurm/run_paper_f5_memorization.slurm)"
else
    echo "Submitting F5 memorization array (no dependency) ..."
    F5_JOB="$(_submit sbatch \
        --account="${SLURM_ACCOUNT}" \
        --partition="${SLURM_PARTITION}" \
        scripts/slurm/run_paper_f5_memorization.slurm)"
fi
echo "${F5_JOB}"

if [[ "${DRY_RUN}" != "1" ]]; then
    echo ""
    echo "Submitted jobs:"
    squeue -u "${USER:-mh7373}" -n paper_f2,paper_f5 2>/dev/null || squeue -u "${USER:-mh7373}"
fi

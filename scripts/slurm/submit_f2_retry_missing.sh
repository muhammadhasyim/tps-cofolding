#!/usr/bin/env bash
# Retry plain-tps + enhanced for panel targets that only completed iid.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
mkdir -p logs

for CASE_ID in 1br5 1qy1; do
    echo "Submitting F2 retry for ${CASE_ID} (plain-tps, enhanced) ..."
    sbatch \
        --job-name="paper_f2_${CASE_ID}" \
        --export=ALL,CASE_ID="${CASE_ID}",MODES=plain-tps,enhanced \
        --array=0 \
        scripts/slurm/run_paper_f2_panel.slurm
done

echo "Done. Monitor: squeue -u ${USER:-mh7373}"

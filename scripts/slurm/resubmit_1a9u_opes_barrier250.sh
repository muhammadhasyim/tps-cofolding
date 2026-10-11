#!/bin/bash
# Restart the 1a9u single-rung OPES cells (MetaD and Explore) of run set 3 after their barrier went from 40 back to
# 250 kJ/mol (scripts/ablation_5x11_campaigns.py, OPES_COMPOSITE_BARRIER keeps the composite cells at 40). At 40 the
# walkers left the region the i.i.d. cell resolves for good by round ~400 and the reweighted surface collapsed to
# ESS 20 / 8. Same submission settings as the originals: array tasks 11 (opes_metad) and 12 (opes_explore).
# The barrier-40 output is kept under outputs/ablation_5x11_af3_barrier40.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${R}"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"
for cell in 1a9u/opes_metad 1a9u/opes_explore; do
  [[ -e "outputs/ablation_5x11_af3/${cell}" ]] && { echo "outputs/ablation_5x11_af3/${cell} exists: archive it first" >&2; exit 1; }
done
echo "array $(sbatch --parsable --job-name=ablation_5x11_af3 --array=11,12 \
  --output="${R}/logs/slurm/ablation_%A_%a.out" --error="${R}/logs/slurm/ablation_%A_%a.err" \
  --export=ALL,MODE=prod,N_ROUNDS=10000,RESUME=auto,SEED=20260724,OUT_ROOT="${R}/outputs/ablation_5x11_af3",CHECKPOINT_KEEP_LAST=1 \
  scripts/slurm/run_oneopes_ablation_array.slurm)"

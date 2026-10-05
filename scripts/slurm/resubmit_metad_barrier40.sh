#!/bin/bash
# Resubmit the cryptic and kinase MetaD-kernel cells of run set 3 after their OPES barrier went from 250 to
# 40 kJ/mol (scripts/ablation_5x11_campaigns.py, OPES_BARRIER). Same submission settings as the originals:
# the single-rung cells as array tasks 16 (kinase) and 21 (cryptic), the composite cells as campaign jobs.
# The barrier-250 output is kept under outputs/ablation_5x11_af3_barrier250.
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${R}"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"
for cell in cryptic/opes_metad cryptic/composite_metad kinase/opes_metad kinase/composite_metad; do
  [[ -e "outputs/ablation_5x11_af3/${cell}" ]] && { echo "outputs/ablation_5x11_af3/${cell} exists: archive it first" >&2; exit 1; }
done
echo "array $(sbatch --parsable --job-name=ablation_5x11_af3 --array=16,21 \
  --output="${R}/logs/slurm/ablation_%A_%a.out" --error="${R}/logs/slurm/ablation_%A_%a.err" \
  --export=ALL,MODE=prod,N_ROUNDS=10000,RESUME=auto,SEED=20260724,OUT_ROOT="${R}/outputs/ablation_5x11_af3",CHECKPOINT_KEEP_LAST=1 \
  scripts/slurm/run_oneopes_ablation_array.slurm)"
for pair in cryptic:cryptic kinase:kinase_dfg; do
  tg="${pair%%:*}"; slug="${pair##*:}"
  echo "ab_${tg}_composite_metad_tilt $(sbatch --parsable --job-name="ab_${tg}_composite_metad_tilt" \
    --partition=l40s_public,h200_public,a100_chemistry --qos=gpu48 --time=47:00:00 \
    --output="${R}/logs/slurm/campaign_%x_%j.out" \
    --export="ALL,RUN_ROOT=${R},CODE_ROOT=${R},YAML=${R}/data/campaigns/studies/ablation_5x11_tilt/oneopes_${slug}_opes_composite_pt_metad_tilt.yaml,OUTPUT=${R}/outputs/ablation_5x11_af3/${tg}/composite_metad,N_ROUNDS=10000,RESUME=auto,SHOOT_BATCH=148,MODEL_ID=boltz2,PIXI_ENV=default,CHECKPOINT_KEEP_LAST=1" \
    "${R}/scripts/slurm/run_oneopes_campaign.slurm")"
done

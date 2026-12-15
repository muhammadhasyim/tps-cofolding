#!/usr/bin/env bash
# Submit the 4-method MAP2K1-FZC (mek1_fzc) benchmark for branch `fixed-tps`:
#   - OPES MetaD, OPES Explore, Composite MetaD, Composite Explore
#   - study.pcn.augmentation=pcn (unified Gaussian SE(3) + body-frame co-rotated pCN)
#   - study.shoot_p_zero=0.02 (refreshes x_0 and step 0 under EDM)
#   - study.independent_shoot_index=true (per-walker independent shoot index k_r)
#   - Isolated output tree: outputs/fixed_tps_benchmark_20261212/mek1_fzc/<method>
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-2000}"
SHOOT_BATCH="${SHOOT_BATCH:-148}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
OUT_BASE="${OUT_BASE:-outputs/fixed_tps_benchmark_20261212/mek1_fzc}"
QUOTA_GUARD_MAX_PCT="${QUOTA_GUARD_MAX_PCT:-95}"
YAML_DIR="data/campaigns/studies/fixed_tps_mek1_fzc"
DRY_RUN="${DRY_RUN:-0}"

for method in opes_metad opes_explore composite_metad composite_explore; do
  yaml="${YAML_DIR}/oneopes_mek1_fzc_${method}_fixed_tps.yaml"
  output="${OUT_BASE}/${method}"
  job_name="ftps_mek1_${method}"
  cmd=(
    sbatch
    --job-name="${job_name}"
    --partition="${PARTITION}"
    --qos="${QOS}"
    --time="${TIME_LIMIT}"
    --export="ALL,YAML=${yaml},OUTPUT=${output},N_ROUNDS=${N_ROUNDS},SHOOT_BATCH=${SHOOT_BATCH},QUOTA_GUARD_MAX_PCT=${QUOTA_GUARD_MAX_PCT},RUN_ROOT=${ROOT},CODE_ROOT=${ROOT}"
    scripts/slurm/run_oneopes_campaign.slurm
  )
  if [[ "${DRY_RUN}" == "1" ]]; then
    printf 'DRY_RUN:'
    printf ' %q' "${cmd[@]}"
    printf '\n'
  else
    "${cmd[@]}"
  fi
done

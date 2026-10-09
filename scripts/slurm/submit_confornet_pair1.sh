#!/bin/bash
# The second PF0708 ConforNet (of3p_confornet_pf0708_1, inward-facing steer) on the six ConforNet targets, five
# arms each (scripts/generate_confornet_pair1_campaigns.py), in run set 3's layout under its own root
# (outputs/confornet_pair1_af3/{target}/{method}, job ab_{target}_{method}_cn1).
#
#   scripts/slurm/submit_confornet_pair1.sh
#   TARGETS=PF0708 METHODS=iid DRY_RUN=1 scripts/slurm/submit_confornet_pair1.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

TARGETS="${TARGETS:-PF0708 OCC_13226 TSIB_1728 TM_1701 mdfA ptsG}"
METHODS="${METHODS:-iid opes_metad opes_explore composite_metad composite_explore}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/confornet_pair1_af3}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
N_ROUNDS="${N_ROUNDS:-10000}"

for target in ${TARGETS}; do
for method in ${METHODS}; do
  case "${method}" in
    composite_metad) suffix=opes_composite_pt_metad_tilt ;;
    composite_explore) suffix=opes_composite_pt_explore_tilt ;;
    *) suffix="${method}" ;;
  esac
  yaml="${ROOT}/data/campaigns/studies/confornet_pair1/oneopes_confornet1_${target}_${suffix}.yaml"
  [[ -f "${yaml}" ]] || { echo "missing ${yaml}" >&2; exit 1; }
  cmd=(sbatch --parsable --job-name="ab_${target}_${method}_cn1"
    --partition="${PARTITION}" --qos="${QOS}" --time="${TIME_LIMIT}"
    --output="${ROOT}/logs/slurm/campaign_%x_%j.out"
    --export="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/${target}/${method},N_ROUNDS=${N_ROUNDS},RESUME=auto,SHOOT_BATCH=148,MODEL_ID=of3p_confornet_pf0708_1,PIXI_ENV=of3p,CHECKPOINT_KEEP_LAST=1"
    "${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "ab_${target}_${method}_cn1 $(cd "${ROOT}" && "${cmd[@]}")"
  fi
done
done

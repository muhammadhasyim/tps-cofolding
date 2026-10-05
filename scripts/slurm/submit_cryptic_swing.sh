#!/bin/bash
# EF-Tu (cryptic) biased on the domain-swing CVs (scripts/generate_cryptic_swing_campaigns.py): five arms for
# each of two seeds, in run set 3's layout (outputs/ablation_5x11_af3/{target}/{method}, job ab_{target}_{method}).
#
#   scripts/slurm/submit_cryptic_swing.sh
#   TARGETS=cryptic_swing METHODS="opes_metad" DRY_RUN=1 scripts/slurm/submit_cryptic_swing.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

TARGETS="${TARGETS:-cryptic_swing cryptic_swing_s2}"
METHODS="${METHODS:-iid opes_metad opes_explore composite_metad composite_explore}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/ablation_5x11_af3}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
N_ROUNDS="${N_ROUNDS:-100000}"

for target in ${TARGETS}; do
for method in ${METHODS}; do
  case "${method}" in
    composite_metad) suffix=opes_composite_pt_metad ;;
    composite_explore) suffix=opes_composite_pt_explore ;;
    *) suffix="${method}" ;;
  esac
  yaml="${ROOT}/data/campaigns/studies/cryptic_swing/oneopes_${target}_${suffix}.yaml"
  [[ -f "${yaml}" ]] || { echo "missing ${yaml}" >&2; exit 1; }
  cmd=(sbatch --parsable --job-name="ab_${target}_${method}"
    --partition="${PARTITION}" --qos="${QOS}" --time="${TIME_LIMIT}"
    --output="${ROOT}/logs/slurm/campaign_%x_%j.out"
    --export="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/${target}/${method},N_ROUNDS=${N_ROUNDS},RESUME=auto,SHOOT_BATCH=148,MODEL_ID=boltz2,PIXI_ENV=default,CHECKPOINT_KEEP_LAST=1"
    "${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "ab_${target}_${method} $(cd "${ROOT}" && "${cmd[@]}")"
  fi
done
done

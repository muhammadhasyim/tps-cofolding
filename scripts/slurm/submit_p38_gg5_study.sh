#!/bin/bash
# p38α with 4-FPP (two-site ligand, PDB 2P5A) as a Boltz-2 target of the method study:
# the five arms, in run set 3's layout (outputs/ablation_5x11_af3/p38_gg5/{method}, job ab_p38_gg5_{method}_tilt).
#
#   scripts/slurm/submit_p38_gg5_study.sh
#   METHODS="iid opes_metad" DRY_RUN=1 scripts/slurm/submit_p38_gg5_study.sh
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

METHODS="${METHODS:-iid opes_metad opes_explore composite_metad composite_explore}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/ablation_5x11_af3}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"

for method in ${METHODS}; do
  case "${method}" in
    composite_metad) suffix=opes_composite_pt_metad ;;
    composite_explore) suffix=opes_composite_pt_explore ;;
    *) suffix="${method}" ;;
  esac
  yaml="${ROOT}/data/campaigns/studies/twosite/oneopes_twosite_p38_gg5_${suffix}.yaml"
  [[ -f "${yaml}" ]] || { echo "missing ${yaml}" >&2; exit 1; }
  cmd=(sbatch --parsable --job-name="ab_p38_gg5_${method}_tilt"
    --partition="${PARTITION}" --qos="${QOS}" --time="${TIME_LIMIT}"
    --output="${ROOT}/logs/slurm/campaign_%x_%j.out"
    --export="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/p38_gg5/${method},N_ROUNDS=10000,RESUME=auto,SHOOT_BATCH=148,MODEL_ID=boltz2,PIXI_ENV=default,CHECKPOINT_KEEP_LAST=1"
    "${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "ab_p38_gg5_${method}_tilt $(cd "${ROOT}" && "${cmd[@]}")"
  fi
done

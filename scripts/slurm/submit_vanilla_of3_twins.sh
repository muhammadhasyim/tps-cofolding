#!/bin/bash
# Vanilla OpenFold3 twins of the run-set-3 ConforNet cells.
#
# Same campaign files as the ConforNet cells (same CVs, reference states,
# dump grids and tilt ladders); only MODEL_ID changes, from
# of3p_confornet_pf0708 to of3p, so no ConforNet affine is applied to the pair
# channel. Comparing the two surfaces on the state plane shows whether
# ConforNet deepens a basin the base model already has or creates a new one.
#
#   scripts/slurm/submit_vanilla_of3_twins.sh            # all 18 cells
#   TARGETS="PF0708 mdfA" METHODS=iid scripts/slurm/submit_vanilla_of3_twins.sh
#   DRY_RUN=1 scripts/slurm/submit_vanilla_of3_twins.sh  # print, do not submit
#   METHODS="opes_metad opes_explore" scripts/slurm/submit_vanilla_of3_twins.sh
#
# The ConforNet cells themselves go through the same script:
#   MODEL_ID=of3p_confornet_pf0708 OUT_ROOT=$ROOT/outputs/ablation_5x11_af3 SUFFIX=tilt \
#     METHODS="opes_metad opes_explore" scripts/slurm/submit_vanilla_of3_twins.sh
#
# Output: ${OUT_ROOT}/{target}/{method}; job name ab_{target}_{method}_${SUFFIX}.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

TARGETS="${TARGETS:-PF0708 OCC_13226 TSIB_1728 TM_1701 mdfA ptsG}"
METHODS="${METHODS:-iid composite_metad composite_explore}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/ablation_5x11_af3_of3_vanilla}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
MODEL_ID="${MODEL_ID:-of3p}"
SUFFIX="${SUFFIX:-vanilla}"

for target in ${TARGETS}; do
  for method in ${METHODS}; do
    case "${method}" in
      iid|opes_metad|opes_explore) yaml="${ROOT}/data/campaigns/studies/ablation_5x11/oneopes_confornets_${target}_${method}.yaml" ;;
      composite_metad) yaml="${ROOT}/data/campaigns/studies/ablation_5x11_tilt/oneopes_confornets_${target}_opes_composite_pt_metad_tilt.yaml" ;;
      composite_explore) yaml="${ROOT}/data/campaigns/studies/ablation_5x11_tilt/oneopes_confornets_${target}_opes_composite_pt_explore_tilt.yaml" ;;
      *) echo "unknown method ${method}" >&2; exit 1 ;;
    esac
    [[ -f "${yaml}" ]] || { echo "missing ${yaml}" >&2; exit 1; }
    cmd=(sbatch --parsable --job-name="ab_${target}_${method}_${SUFFIX}"
      --partition="${PARTITION}" --qos="${QOS}" --time="${TIME_LIMIT}"
      --output="${ROOT}/logs/slurm/campaign_%x_%j.out"
      --export="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/${target}/${method},N_ROUNDS=10000,RESUME=auto,SHOOT_BATCH=148,MODEL_ID=${MODEL_ID},PIXI_ENV=of3p,CHECKPOINT_KEEP_LAST=1"
      "${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      printf '%q ' "${cmd[@]}"; echo
    else
      echo "ab_${target}_${method}_${SUFFIX} $(cd "${ROOT}" && "${cmd[@]}")"
    fi
  done
done

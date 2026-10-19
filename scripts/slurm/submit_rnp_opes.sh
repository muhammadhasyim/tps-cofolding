#!/bin/bash
# Single-ladder OPES MetaD / Explore twins of the Runs N' Poses composite cells (Boltz-2,
# Algorithm 18). Campaigns from scripts/generate_rnp_duality_campaigns.py.
#
#   scripts/slurm/submit_rnp_opes.sh                       # 2 systems x 2 methods
#   DRY_RUN=1 SYSTEMS=rnp_8a3a_kyr scripts/slurm/submit_rnp_opes.sh
#
# Output: ${OUT_ROOT}/{system}/{method}; job name {system}_{method}.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

SYSTEMS="${SYSTEMS:-rnp_8a3a_kyr rnp_8c3u_t9c}"
METHODS="${METHODS:-opes_metad opes_explore}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/rnp_duality_af3}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"

for system in ${SYSTEMS}; do
  for method in ${METHODS}; do
    yaml="${ROOT}/data/campaigns/studies/rnp_duality/oneopes_${system}_${method}.yaml"
    [[ -f "${yaml}" ]] || { echo "missing ${yaml}" >&2; exit 1; }
    cmd=(sbatch --parsable --job-name="${system}_${method}"
      --partition="${PARTITION}" --qos=gpu48 --time=47:00:00
      --output="${ROOT}/logs/slurm/campaign_%x_%j.out"
      --export="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/${system}/${method},N_ROUNDS=10000,RESUME=auto,SHOOT_BATCH=148,MODEL_ID=boltz2,PIXI_ENV=default,CHECKPOINT_KEEP_LAST=1"
      "${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
    if [[ "${DRY_RUN:-0}" == "1" ]]; then
      printf '%q ' "${cmd[@]}"; echo
    else
      echo "${system}_${method} $(cd "${ROOT}" && "${cmd[@]}")"
    fi
  done
done

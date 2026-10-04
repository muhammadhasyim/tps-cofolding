#!/bin/bash
# Two-site ligand study (p38α with 4-FPP, PDB 2P5A): campaigns from
# scripts/generate_twosite_campaigns.py.
#
#   scripts/slurm/submit_twosite.sh                      # all five cells, gpu48 pool
#   CELLS="p38_gg5/iid p38_sb2_gg5/iid" QOS=gpu168 PARTITION=a100_chemistry \
#     TIME_LIMIT=3-00:00:00 EXTRA=CHECKPOINT_INTERVAL=25,STRUCTURE_DUMP_INTERVAL=25 \
#     scripts/slurm/submit_twosite.sh                    # early look on the long-job pool
#
# Output: outputs/twosite/{system}/{method}; job name ts_{system}_{method}.

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

CELLS="${CELLS:-p38_gg5/iid p38_gg5/opes_metad p38_gg5/opes_explore p38_sb2_gg5/iid p38_sb2_gg5/opes_metad}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/twosite}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
EXTRA="${EXTRA:-}"

for cell in ${CELLS}; do
  system="${cell%/*}"; method="${cell#*/}"
  yaml="${ROOT}/data/campaigns/studies/twosite/oneopes_twosite_${system}_${method}.yaml"
  [[ -f "${yaml}" ]] || { echo "missing ${yaml}" >&2; exit 1; }
  export_vars="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/${system}/${method},N_ROUNDS=10000,RESUME=auto,SHOOT_BATCH=148,MODEL_ID=boltz2,PIXI_ENV=default,CHECKPOINT_KEEP_LAST=1"
  [[ -n "${EXTRA}" ]] && export_vars="${export_vars},${EXTRA}"
  cmd=(sbatch --parsable --job-name="ts_${system}_${method}"
    --partition="${PARTITION}" --qos="${QOS}" --time="${TIME_LIMIT}"
    --output="${ROOT}/logs/slurm/campaign_%x_%j.out" --export="${export_vars}"
    "${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "ts_${system}_${method} $(cd "${ROOT}" && "${cmd[@]}")"
  fi
done

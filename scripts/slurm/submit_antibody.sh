#!/bin/bash
# Antibody studies: campaigns from scripts/generate_antibody_campaigns.py.
#
#   N_ROUNDS=20 CELLS="rituximab_igg1/opes_explore" SHOOT_BATCH=40 scripts/slurm/submit_antibody.sh
#                                                       # the IgG memory probe (see --igg-walkers)
#   DRY_RUN=1 scripts/slurm/submit_antibody.sh           # print the sbatch commands only
#   scripts/slurm/submit_antibody.sh                     # the full set, Fv cells first
#
# Output: outputs/antibody_af3/{system}/{method}; job name ab_{system}_{method}, which the job monitor
# (scripts/slurm/monitor_loop.sh) requeues like the matrix cells.
#
# The IgG (about 10,400 atoms, twice the largest system run so far) goes to the 80 GB+ partitions and takes its
# walker count from SHOOT_BATCH; run the 20-round probe before the full cells, and keep SHOOT_BATCH equal to the
# --igg-walkers the campaigns were generated with.
#
# LAUNCH GATE: the full cells are about 0.5 TB. Check `myquota` first; the campaigns are meant to start only with
# at least 1 TB free on /scratch (the 12 Oct quota fill killed every running job).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

FV="rituximab_fv nistmab_fv"
default_cells() {
  local s
  for s in ${FV}; do echo "${s}/opes_explore"; done
  for s in ${FV}; do echo "${s}/iid"; done
  echo "rituximab_igg1/opes_explore rituximab_igg1/iid"
  for s in ${FV}; do echo "${s}/composite_explore"; done
}
CELLS="${CELLS:-$(default_cells | tr '\n' ' ')}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/antibody_af3}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
BIG_PARTITION="${BIG_PARTITION:-h200_public,a100_chemistry}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
N_ROUNDS="${N_ROUNDS:-5000}"
EXTRA="${EXTRA:-}"
DEPEND="${DEPEND:-}"

for cell in ${CELLS}; do
  system="${cell%/*}"; method="${cell#*/}"
  case "${method}" in
    composite_metad) suffix=opes_composite_pt_metad ;;
    composite_explore) suffix=opes_composite_pt_explore ;;
    *) suffix="${method}" ;;
  esac
  yaml="${ROOT}/data/campaigns/studies/antibody/oneopes_${system}_${suffix}.yaml"
  [[ -f "${yaml}" ]] || { echo "missing ${yaml} (run scripts/generate_antibody_campaigns.py)" >&2; exit 1; }
  part="${PARTITION}"; batch="${SHOOT_BATCH:-148}"
  [[ "${system}" == "rituximab_igg1" ]] && { part="${BIG_PARTITION}"; batch="${SHOOT_BATCH:-40}"; }
  export_vars="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/${system}/${method},N_ROUNDS=${N_ROUNDS},RESUME=auto,SHOOT_BATCH=${batch},MODEL_ID=boltz2,PIXI_ENV=default,CHECKPOINT_KEEP_LAST=1"
  [[ -n "${EXTRA}" ]] && export_vars="${export_vars},${EXTRA}"
  cmd=(sbatch --parsable --job-name="ab_${system}_${method}"
    --partition="${part}" --qos="${QOS}" --time="${TIME_LIMIT}"
    --output="${ROOT}/logs/slurm/campaign_%x_%j.out" --export="${export_vars}")
  [[ -n "${DEPEND}" ]] && cmd+=(--dependency="${DEPEND}")
  cmd+=("${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "ab_${system}_${method} $(cd "${ROOT}" && "${cmd[@]}")"
  fi
done

#!/bin/bash
# EF-Tu switch study: campaigns from scripts/generate_eftu_switch_campaigns.py (5 conditions x 5 methods).
#
#   scripts/slurm/submit_eftu_switch.sh                         # the 21 Slurm cells, OPES MetaD first
#   CELLS="eftu_gnp/iid" DEPEND=afterany:<wrap id> scripts/slurm/submit_eftu_switch.sh
#                                                               # continuation of a cell running in a wrap
#   DRY_RUN=1 scripts/slurm/submit_eftu_switch.sh               # print the sbatch commands only
#
# Output: outputs/eftu_switch_af3/{condition}/{method}; job name ab_{condition}_{method}, which the job monitor
# (scripts/slurm/monitor_loop.sh) requeues like the matrix cells. The ternary complex (~4,800 atoms) runs on the
# 80 GB+ partitions only. By default the i.i.d. cells of the four smaller conditions are left out: they run on the
# wrap's local GPU (logs/local/eftu_switch/), each with a continuation submitted through DEPEND.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

CONDS="eftu_apo eftu_gnp eftu_gdp eftu_ternary eftu_aurodox"
default_cells() {
  local c
  for c in ${CONDS}; do echo "${c}/opes_metad"; done
  echo "eftu_ternary/iid"
  for c in ${CONDS}; do echo "${c}/opes_explore"; done
  for c in ${CONDS}; do echo "${c}/composite_metad ${c}/composite_explore"; done
}
CELLS="${CELLS:-$(default_cells | tr '\n' ' ')}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/eftu_switch_af3}"
PARTITION="${PARTITION:-l40s_public,h200_public,a100_chemistry}"
BIG_PARTITION="${BIG_PARTITION:-h200_public,a100_chemistry}"
QOS="${QOS:-gpu48}"
TIME_LIMIT="${TIME_LIMIT:-47:00:00}"
EXTRA="${EXTRA:-}"
DEPEND="${DEPEND:-}"

for cell in ${CELLS}; do
  cond="${cell%/*}"; method="${cell#*/}"
  case "${method}" in
    composite_metad) suffix=opes_composite_pt_metad ;;
    composite_explore) suffix=opes_composite_pt_explore ;;
    *) suffix="${method}" ;;
  esac
  yaml="${ROOT}/data/campaigns/studies/eftu_switch/oneopes_${cond}_${suffix}.yaml"
  [[ -f "${yaml}" ]] || { echo "missing ${yaml}" >&2; exit 1; }
  part="${PARTITION}"; batch=148
  # ternary: 86 walkers x ~4,800 atoms per batch is the atom budget of 148 x 2,784 (the walker-count rule); its
  # 296-walker composites at 148 per batch would need ~1.7x that, marginal on an 80 GB A100
  [[ "${cond}" == "eftu_ternary" ]] && { part="${BIG_PARTITION}"; batch=86; }
  export_vars="ALL,RUN_ROOT=${ROOT},CODE_ROOT=${ROOT},YAML=${yaml},OUTPUT=${OUT_ROOT}/${cond}/${method},N_ROUNDS=10000,RESUME=auto,SHOOT_BATCH=${batch},MODEL_ID=boltz2,PIXI_ENV=default,CHECKPOINT_KEEP_LAST=1"
  [[ -n "${EXTRA}" ]] && export_vars="${export_vars},${EXTRA}"
  cmd=(sbatch --parsable --job-name="ab_${cond}_${method}"
    --partition="${part}" --qos="${QOS}" --time="${TIME_LIMIT}"
    --output="${ROOT}/logs/slurm/campaign_%x_%j.out" --export="${export_vars}")
  [[ -n "${DEPEND}" ]] && cmd+=(--dependency="${DEPEND}")
  cmd+=("${ROOT}/scripts/slurm/run_oneopes_campaign.slurm")
  if [[ "${DRY_RUN:-0}" == "1" ]]; then
    printf '%q ' "${cmd[@]}"; echo
  else
    echo "ab_${cond}_${method} $(cd "${ROOT}" && "${cmd[@]}")"
  fi
done

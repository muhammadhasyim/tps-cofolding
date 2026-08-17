#!/usr/bin/env bash
# Submit one GPU IID-sampling job per transfer-ladder rung.
set -euo pipefail
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
cd "${WT}"
mkdir -p logs/slurm
RUNGS=(${RUNGS:-TM_0287v2 TT_C0976 CYME_CMD148C_out wlaB_out P60338})
DRY_RUN="${DRY_RUN:-0}"
N_SAMPLES="${N_SAMPLES:-32}"
for rung in "${RUNGS[@]}"; do
  extra=(--export=ALL,RUNG="${rung}",N_SAMPLES="${N_SAMPLES}")
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch --job-name=ladder_iid_${rung} ${extra[*]} scripts/slurm/run_ladder_of3p_iid.slurm"
    continue
  fi
  jid=$(sbatch --parsable --job-name="ladder_iid_${rung}" \
    --export=ALL,RUNG="${rung}",N_SAMPLES="${N_SAMPLES}" \
    scripts/slurm/run_ladder_of3p_iid.slurm)
  echo "submitted ${rung} job ${jid}"
done

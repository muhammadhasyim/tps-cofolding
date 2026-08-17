#!/usr/bin/env bash
# Submit one GPU OneOPES FES job per transfer-ladder rung.
set -euo pipefail
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
cd "${WT}"
mkdir -p logs/slurm
RUNGS=(${RUNGS:-TM_0287v2 TT_C0976 CYME_CMD148C_out wlaB_out P60338})
DRY_RUN="${DRY_RUN:-0}"
N_ROUNDS="${N_ROUNDS:-500000}"
for rung in "${RUNGS[@]}"; do
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch --job-name=ladder_fes_${rung} --export=ALL,RUNG=${rung},N_ROUNDS=${N_ROUNDS} scripts/slurm/run_ladder_of3p_fes.slurm"
    continue
  fi
  jid=$(sbatch --parsable --job-name="ladder_fes_${rung}" \
    --export=ALL,RUNG="${rung}",N_ROUNDS="${N_ROUNDS}" \
    scripts/slurm/run_ladder_of3p_fes.slurm)
  echo "submitted ${rung} job ${jid}"
done

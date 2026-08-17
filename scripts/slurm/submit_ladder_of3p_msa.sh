#!/usr/bin/env bash
# Submit one CPU MSA job per transfer-ladder rung (scratch-only AF2 search).
set -euo pipefail
WT="${WT:-/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes}"
cd "${WT}"
mkdir -p logs/slurm
RUNGS=(${RUNGS:-TM_0287v2 TT_C0976 CYME_CMD148C_out wlaB_out P60338})
DRY_RUN="${DRY_RUN:-0}"
for rung in "${RUNGS[@]}"; do
  if [[ "${DRY_RUN}" == "1" ]]; then
    echo "DRY_RUN: sbatch --job-name=ladder_msa_${rung} --export=ALL,RUNG=${rung} scripts/slurm/run_ladder_of3p_msa.slurm"
    continue
  fi
  jid=$(sbatch --parsable --job-name="ladder_msa_${rung}" \
    --export=ALL,RUNG="${rung}" \
    scripts/slurm/run_ladder_of3p_msa.slurm)
  echo "submitted ${rung} job ${jid}"
done

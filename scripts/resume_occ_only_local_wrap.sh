#!/usr/bin/env bash
# Resume local pace100 occ_only path_weight cells on a 2-GPU wrap node.
#
# Usage (after srun --jobid=<WRAP> --pty bash on gl063):
#   touch /scratch/mh7373/cofolding-boltzmann/logs/gpu_burn/PAUSE
#   bash /scratch/mh7373/tps-cofolding/scripts/resume_occ_only_local_wrap.sh
set -euo pipefail

ROOT="/scratch/mh7373/tps-cofolding"
cd "${ROOT}"

# Optional multi-GPU data-parallel shoot (torchrun). Example:
#   NGPU=2 GPU=0 bash scripts/resume_occ_only_local_wrap.sh
N_ROUNDS="${N_ROUNDS:-20000}"
SEED="${SEED:-20260724}"
RESUME="${RESUME:-auto}"

bash scripts/run_cryptic_stochastic_heun_dense.sh \
  YAML=data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_regrow_path_weight.yaml \
  OUTPUT=outputs/oneopes/cryptic_heun_dense_regrow_path_weight_pace100_occ_only_n200 \
  LOG_DIR=logs/oneopes/cryptic_heun_dense_regrow_path_weight_pace100_occ_only_n200 \
  N_ROUNDS="${N_ROUNDS}" SEED="${SEED}" RESUME="${RESUME}" GPU=0 \
  COLLECT_INTERVAL=10 CHECKPOINT_INTERVAL=200 SHOOT_BATCH=58 &

bash scripts/run_mek1_stochastic_heun_dense.sh \
  YAML=data/campaigns/studies/oneopes_mek1_fzc_stochastic_heun_dense_regrow_path_weight.yaml \
  OUTPUT=outputs/oneopes/mek1_heun_dense_regrow_path_weight_pace100_occ_only_n200 \
  LOG_DIR=logs/oneopes/mek1_heun_dense_regrow_path_weight_pace100_occ_only_n200 \
  N_ROUNDS="${N_ROUNDS}" SEED="${SEED}" RESUME="${RESUME}" GPU=1 \
  COLLECT_INTERVAL=10 CHECKPOINT_INTERVAL=200 SHOOT_BATCH=139 &

wait

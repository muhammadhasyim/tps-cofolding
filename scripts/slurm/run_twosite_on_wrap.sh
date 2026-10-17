#!/bin/bash
# Run one two-site campaign inside a wrap allocation, next to its GPU burn (nothing is stopped).
# Launch from the login node as a long-lived step:
#
#   setsid nohup srun --jobid=<wrap> --overlap -N1 -n1 bash scripts/slurm/run_twosite_on_wrap.sh \
#       <gpu> <system> <method> <n_rounds> <shoot_batch> > logs/local/twosite/<system>_<method>.log 2>&1 &
#
# The burn keeps the GPU busy, so rounds are slower than in a batch job; size
# <shoot_batch> to the free VRAM (about 28 GiB on an L40S with the burn loaded). YAML overrides the campaign
# (default: the two-site campaign for <system>/<method>); output goes to ${OUT_ROOT:-outputs/twosite_wrap}.
# CKPT sets the checkpoint interval (default 5) and DUMP the structure-dump interval (default CKPT): a short CKPT
# loses little when the wrap ends, but every structure dump is kept (about 40 MB for 130 EF-Tu walkers).
set -euo pipefail
GPU="$1"; SYSTEM="$2"; METHOD="$3"; N_ROUNDS="$4"; SHOOT_BATCH="$5"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"
source scripts/slurm/lib/pixi_env.sh
# An srun --overlap step exports PMIx variables that make MPI_Init fail in the default env.
for v in $(env | grep -oE '^(PMIX|PMI)_[A-Za-z0-9_]*' || true); do unset "$v"; done
export CUDA_VISIBLE_DEVICES="${GPU}"
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_MAX_THREADS=1 PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}" TPS_COMPILE_BATCH_PAD="${SHOOT_BATCH}" TPS_COMPILE_BATCH_BUCKETS=4
export TPS_ASYNC_CHECKPOINT=1 TPS_PHASE_TIMING=1 TPS_COFOLDING_PIXI_ENV=default
OUT="${OUT_ROOT:-outputs/twosite_wrap}/${SYSTEM}/${METHOD}"
mkdir -p "${OUT}"
echo "twosite on wrap: host=$(hostname -s) gpu=${GPU} ${SYSTEM}/${METHOD} rounds=${N_ROUNDS} batch=${SHOOT_BATCH} $(date)"
pixi run --frozen -e default python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML:-data/campaigns/studies/twosite/oneopes_twosite_${SYSTEM}_${METHOD}.yaml}" --output "${OUT}" \
  --n-rounds "${N_ROUNDS}" --device cuda:0 --n-walkers 1 --resume auto --checkpoint-keep-last 1 --model-id boltz2 \
  --checkpoint-interval "${CKPT:-5}" --structure-dump-interval "${DUMP:-${CKPT:-5}}"
echo "finished $(date) rc=$?"

#!/usr/bin/env bash
# 2-GPU DDP shoot bench on a wrap node (gl054: 2x L40S).
#
# Rank 0 owns exchange/deposit/collect; ranks shard generate_suffix rows.
# Pause gpu-burn first so both devices are free.
#
# Usage (from repo root, on the allocated node):
#   bash scripts/run_of3p_ddp_bench.sh
#   NPROC=2 YAML=... REPORT_DIR=... bash scripts/run_of3p_ddp_bench.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

NPROC="${NPROC:-2}"
YAML="${YAML:-data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_opes_composite_pt_metad.yaml}"
REPORT_DIR="${REPORT_DIR:-outputs/profile/of3p_pf0708_ddp2}"
ROUNDS="${ROUNDS:-2}"
WARMUP="${WARMUP:-1}"
SHOOT_BATCH="${TPS_CROSS_REPLICA_SHOOT_BATCH:-148}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export TPS_PHASE_TIMING=1
export TPS_ASYNC_CHECKPOINT=1
export TPS_DDP_SHOOT=1
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
export TPS_COMPILE_BATCH_PAD="${TPS_COMPILE_BATCH_PAD:-}"
export TPS_COMPILE_BATCH_BUCKETS="${TPS_COMPILE_BATCH_BUCKETS:-4}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

mkdir -p "${REPORT_DIR}"

echo "of3p DDP bench nproc=${NPROC} shoot_batch=${SHOOT_BATCH} yaml=${YAML}"
nvidia-smi --query-gpu=index,utilization.gpu,memory.used --format=csv || true

pixi run --frozen -e of3p torchrun --standalone --nproc_per_node="${NPROC}" \
  scripts/bench_oneopes_round.py \
  --yaml "${YAML}" \
  --rounds "${ROUNDS}" \
  --warmup "${WARMUP}" \
  --device cuda:0 \
  --report-dir "${REPORT_DIR}" \
  --collect-replica0-interval 10 \
  --no-profiler \
  --no-trace

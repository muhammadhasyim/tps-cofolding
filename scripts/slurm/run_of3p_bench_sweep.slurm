#!/usr/bin/env bash
#SBATCH --job-name=of3p_bench
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=l40s_public
#SBATCH --qos=gpu48
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128G
# Generic --gres=gpu:1; a typed L40S GRES request trips QOSMaxGRESPerUser
# on this cluster and the job never starts.
#SBATCH --gres=gpu:1
#SBATCH --time=04:00:00
#SBATCH --output=logs/slurm/of3p_bench_%j.out
#SBATCH --error=logs/slurm/of3p_bench_%j.err
#
# Size the ConforNet ladder: sweep TPS_CROSS_REPLICA_SHOOT_BATCH on one L40S
# until VRAM saturates. This must NOT run on the submit node's GPU -- a
# saturation sweep would OOM whatever else is resident there.
#
# n_sde_steps is fixed at 200 by the convergence gate, so batch size is the only
# throughput lever and the cost is absorbed in rung count.
#
# Submit from repo root:
#   sbatch scripts/slurm/run_of3p_bench_sweep.slurm
#   BATCHES="8 16 32 74 148" sbatch scripts/slurm/run_of3p_bench_sweep.slurm

set -euo pipefail

ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/slurm"

# shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"

YAML="${YAML:-data/campaigns/studies/ablation_5x11/oneopes_confornets_PF0708_opes_composite_pt_metad.yaml}"
REPORT_DIR="${REPORT_DIR:-outputs/profile/of3p_pf0708}"
BATCHES="${BATCHES:-8 16 32 74 148}"
# Short sizing budget; the sweep confirms the winning batch at 3+5.
ROUNDS="${ROUNDS:-2}"
WARMUP="${WARMUP:-1}"
IN_PROCESS="${IN_PROCESS:-1}"
COMPILE_MODE="${COMPILE_MODE:-eager}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TPS_PHASE_TIMING=1

echo "============================================================"
echo "of3p shoot-batch sweep"
echo "  host=$(hostname)  job=${SLURM_JOB_ID:-local}"
echo "  YAML=${YAML}"
echo "  BATCHES=${BATCHES}  ROUNDS=${ROUNDS}  WARMUP=${WARMUP}"
echo "  IN_PROCESS=${IN_PROCESS}  COMPILE_MODE=${COMPILE_MODE}"
echo "  REPORT_DIR=${REPORT_DIR}"
nvidia-smi || true
echo "============================================================"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

IN_PROCESS_FLAG=()
if [[ "${IN_PROCESS}" == "1" ]]; then
  IN_PROCESS_FLAG=(--in-process)
fi

# shellcheck disable=SC2086 — BATCHES is an intentional word-split list.
pixi run --frozen -e of3p python scripts/sweep_of3p_shoot_batch.py sweep \
  --yaml "${YAML}" \
  --batches ${BATCHES} \
  --rounds "${ROUNDS}" \
  --warmup "${WARMUP}" \
  --compile-mode "${COMPILE_MODE}" \
  --report-dir "${REPORT_DIR}" \
  "${IN_PROCESS_FLAG[@]}"

echo "Finished of3p bench sweep: $(date)"

#!/usr/bin/env bash
# OneOPES alanine dipeptide: 5×10^5 MC steps on physical GPU 1.
#
# Logs replica-0 samples every 1000 steps (~500 FES points) and checkpoints
# every 10k rounds for resume. On completion writes:
#   outputs/oneopes/alanine_explore_v2_cuda1/oneopes_summary.json
#   outputs/oneopes/alanine_explore_v2_cuda1/replica0_reweight_fes.json
#   outputs/oneopes/alanine_explore_v2_cuda1/checkpoints/
#
# Throughput notes (see docs/oneopes_throughput.md):
#   - 1 MC round = 8 replica shoots (serial unless cross-replica batching applies)
#   - Prefer SLURM --cpus-per-task >= n_replicas * N_WALKERS (default 8)
#   - N_WALKERS>1 changes the checkpoint fingerprint (use RESUME=never + new OUTPUT)
#
# Usage:
#   bash scripts/run_alanine_1m_cuda1.sh
#   N_ROUNDS=500000 bash scripts/run_alanine_1m_cuda1.sh
#   N_WALKERS=4 RESUME=never OUTPUT=outputs/oneopes/alanine_1m_w4 bash scripts/run_alanine_1m_cuda1.sh
#   CHECKPOINT_INTERVAL=100 bash scripts/run_alanine_1m_cuda1.sh  # visibility while validating
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-500000}"
SEED="${SEED:-20260716}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-50}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-10000}"
RESUME="${RESUME:-never}"
# Keep 1 for resume-compatible runs; set 4+ only for fresh studies.
N_WALKERS="${N_WALKERS:-1}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.2}"
YAML="${YAML:-data/campaigns/studies/oneopes_alanine_cv_tempering.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/alanine_explore_v2_cuda1}"
LOG_DIR="${LOG_DIR:-logs/oneopes/alanine_explore_v2_cuda1}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  exit 1
fi

if [[ ! -d "cache/boltz_prep/alanine_capped" ]]; then
  echo "ERROR: missing cache/boltz_prep/alanine_capped; run scripts/prep_alanine_oneopes.py first" >&2
  exit 1
fi

mkdir -p "${LOG_DIR}" "${OUTPUT}"

# Thread caps: SLURM wrap jobs often have only 4 CPUs; uncapped BLAS/NumExpr thrashes.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES=1
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-${ROOT}/.cache/torch_extensions_${RUN_TAG}}"

CPUSET=""
if [[ -f /proc/self/cpuset ]]; then
  CPUSET="$(tr -d '\n' < /proc/self/cpuset)"
fi

NPROC="$(nproc 2>/dev/null || echo 1)"
# Prefer affinity list over /proc/self/cpuset (that file is a cgroup path).
CPU_AFFINITY="$(awk -F': ' '/^Cpus_allowed_list:/ {print $2}' /proc/self/status 2>/dev/null || true)"
echo "Alanine OneOPES 500k on cuda:1"
echo "  YAML=${YAML}"
echo "  OUTPUT=${OUTPUT}"
echo "  N_ROUNDS=${N_ROUNDS}  SEED=${SEED}  N_WALKERS=${N_WALKERS}"
echo "  RESHUFFLE_PROB=${RESHUFFLE_PROB}"
echo "  COLLECT_INTERVAL=${COLLECT_INTERVAL}  CHECKPOINT_INTERVAL=${CHECKPOINT_INTERVAL}"
echo "  RESUME=${RESUME}"
echo "  CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} (job uses --device cuda:0)"
echo "  nproc=${NPROC}  Cpus_allowed_list=${CPU_AFFINITY:-unknown}  cpuset_path=${CPUSET:-unknown}"
echo "  OMP_NUM_THREADS=${OMP_NUM_THREADS}  NUMEXPR_MAX_THREADS=${NUMEXPR_MAX_THREADS}"
echo "  TORCH_EXTENSIONS_DIR=${TORCH_EXTENSIONS_DIR}"
echo "  LOG=${LOG_FILE}"
if [[ "${NPROC}" -lt 8 ]]; then
  echo "WARNING: nproc=${NPROC} < 8 replicas; request more CPUs (e.g. SLURM --cpus-per-task=8)" >&2
  echo "         to avoid host-side stalls between GPU shoots. See docs/oneopes_throughput.md" >&2
fi

# Warn if another OneOPES study already holds physical GPU 1.
if command -v nvidia-smi >/dev/null 2>&1; then
  OTHER_ONEOPES="$(nvidia-smi --query-compute-apps=pid,process_name,used_memory --format=csv,noheader -i 1 2>/dev/null \
    | rg 'python' || true)"
  if [[ -n "${OTHER_ONEOPES}" ]]; then
    echo "WARNING: cuda:1 already has Python compute processes:" >&2
    echo "${OTHER_ONEOPES}" >&2
    echo "WARNING: launching another OneOPES on the same undersized CPU allocation causes livelock." >&2
    echo "         Stop existing jobs first (kill PIDs above) or use a different node." >&2
  fi
fi

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing study PID ${OLD_PID} still running (see ${PID_FILE})" >&2
    echo "       Stop it first: kill ${OLD_PID}" >&2
    exit 1
  fi
fi

nohup pixi run python -m tps_cofolding.evaluation.tps.studies.oneopes \
  --yaml "${YAML}" \
  --output "${OUTPUT}" \
  --n-rounds "${N_ROUNDS}" \
  --device cuda:0 \
  --seed "${SEED}" \
  --n-walkers "${N_WALKERS}" \
  --collect-replica0-interval "${COLLECT_INTERVAL}" \
  --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
  --checkpoint-keep-last 3 \
  --resume "${RESUME}" \
  --reshuffle-prob "${RESHUFFLE_PROB}" \
  >> "${LOG_FILE}" 2>&1 &

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: tail -f ${LOG_FILE}"
echo "         nvidia-smi -i 1"

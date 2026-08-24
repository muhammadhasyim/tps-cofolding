#!/usr/bin/env bash
# Cryptic dense stochastic-Heun score ladder on one GPU.
#
# Uses data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense.yaml
# (58 rungs, γ=1.0 -> 0.85). Architecture siblings:
#   *_local_explore.yaml  unshared per-replica Explore, no regrow
#   *_regrow.yaml         shared V + guided (Mode G) regrow
#   *_explore.yaml        shared V, hill cap removed
#
# Requires:
#   pixi run python scripts/prep_pilot_cryptic_apo_holo.py
#
# Usage:
#   bash scripts/run_cryptic_stochastic_heun_dense.sh
#   N_ROUNDS=200 bash scripts/run_cryptic_stochastic_heun_dense.sh
#   YAML=data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_local_explore.yaml \
#     OUTPUT=outputs/oneopes/cryptic_heun_dense_local_explore_n200 \
#     LOG_DIR=logs/oneopes/cryptic_heun_dense_local_explore_n200 \
#     GPU=0 bash scripts/run_cryptic_stochastic_heun_dense.sh
#   YAML=data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense_regrow.yaml \
#     OUTPUT=outputs/oneopes/cryptic_heun_dense_regrow_n200 \
#     LOG_DIR=logs/oneopes/cryptic_heun_dense_regrow_n200 \
#     GPU=1 bash scripts/run_cryptic_stochastic_heun_dense.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

N_ROUNDS="${N_ROUNDS:-2000}"
SEED="${SEED:-20260724}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-100}"
RESUME="${RESUME:-auto}"
N_WALKERS="${N_WALKERS:-1}"
RESHUFFLE_PROB="${RESHUFFLE_PROB:-0.35}"
GPU="${GPU:-1}"
NGPU="${NGPU:-1}"
SHOOT_BATCH="${SHOOT_BATCH:-58}"
YAML="${YAML:-data/campaigns/studies/oneopes_cryptic_stochastic_heun_dense.yaml}"
OUTPUT="${OUTPUT:-outputs/oneopes/cryptic_stochastic_heun_dense}"
LOG_DIR="${LOG_DIR:-logs/oneopes/cryptic_stochastic_heun_dense}"
LOG_FILE="${LOG_DIR}/study.log"
PID_FILE="${LOG_DIR}/study.pid"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

if [[ ! -f "${YAML}" ]]; then
  echo "ERROR: missing campaign YAML: ${YAML}" >&2
  echo "       run: pixi run python scripts/generate_stochastic_heun_dense_yamls.py --system cryptic" >&2
  exit 1
fi
if [[ ! -d cache/boltz_prep/pilot/boltz_prep_eftu_cryptic ]]; then
  echo "ERROR: missing cache/boltz_prep/pilot/boltz_prep_eftu_cryptic; run scripts/prep_pilot_cryptic_apo_holo.py" >&2
  exit 1
fi
for native in cache/bm_targets/pilot/cryptic_apo_native_x1.npz \
              cache/bm_targets/pilot/cryptic_holo_native_x1.npz; do
  if [[ ! -f "${native}" ]]; then
    echo "ERROR: missing ${native}; run scripts/prep_pilot_cryptic_apo_holo.py" >&2
    exit 1
  fi
done

mkdir -p "${LOG_DIR}" "${OUTPUT}"

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export CUDA_VISIBLE_DEVICES="${GPU}"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-/scratch/mh7373/tps-cofolding/.cache/torch_extensions}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
export TPS_ASYNC_CHECKPOINT="${TPS_ASYNC_CHECKPOINT:-1}"

echo "Cryptic dense stochastic-Heun score ladder on cuda:${GPU} (NGPU=${NGPU})"
echo "  YAML=${YAML}  OUTPUT=${OUTPUT}  N_ROUNDS=${N_ROUNDS}"
echo "  SHOOT_BATCH=${SHOOT_BATCH}  INTEGRATOR=stochastic_heun"

if [[ -f "${PID_FILE}" ]]; then
  OLD_PID="$(cat "${PID_FILE}")"
  if kill -0 "${OLD_PID}" 2>/dev/null; then
    echo "ERROR: existing study PID ${OLD_PID} still running" >&2
    exit 1
  fi
fi

PIXI_PYTHON="${PIXI_PYTHON:-}"
if [[ -z "${PIXI_PYTHON}" ]]; then
  if [[ -x "${ROOT}/.pixi/envs/default/bin/python" ]]; then
    PIXI_PYTHON="${ROOT}/.pixi/envs/default/bin/python"
  elif [[ -x /scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python ]]; then
    PIXI_PYTHON="/scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python"
  fi
fi
export PYTHONPATH="${ROOT}/src:${ROOT}${PYTHONPATH:+:${PYTHONPATH}}"
if [[ -n "${PIXI_PYTHON}" ]]; then
  PY=( "${PIXI_PYTHON}" )
  # Raw env python does not activate pixi PATH; Triton needs ptxas.
  export PATH="$(dirname "${PIXI_PYTHON}"):${PATH}"
else
  PY=( pixi run --frozen -e default python )
fi

STUDY_ARGS=(
  --yaml "${YAML}"
  --output "${OUTPUT}"
  --n-rounds "${N_ROUNDS}"
  --device cuda:0
  --integrator stochastic_heun
  --seed "${SEED}"
  --n-walkers "${N_WALKERS}"
  --collect-replica0-interval "${COLLECT_INTERVAL}"
  --checkpoint-interval "${CHECKPOINT_INTERVAL}"
  --checkpoint-keep-last 8
  --resume "${RESUME}"
  --reshuffle-prob "${RESHUFFLE_PROB}"
)

if [[ "${NGPU}" -gt 1 ]]; then
  export TPS_DETERMINISTIC_ROW_RNG=1
  GPU_IDS=()
  for ((gi=0; gi<NGPU; gi++)); do
    GPU_IDS+=("$((GPU + gi))")
  done
  export CUDA_VISIBLE_DEVICES="$(
    IFS=,
    echo "${GPU_IDS[*]}"
  )"
  nohup "${PY[@]}" -m torch.distributed.run --nproc_per_node="${NGPU}" \
    -m tps_cofolding.evaluation.tps.studies.oneopes \
    "${STUDY_ARGS[@]}" \
    >> "${LOG_FILE}" 2>&1 &
else
  export CUDA_VISIBLE_DEVICES="${GPU}"
  nohup "${PY[@]}" -m tps_cofolding.evaluation.tps.studies.oneopes \
    "${STUDY_ARGS[@]}" \
    >> "${LOG_FILE}" 2>&1 &
fi

echo $! > "${PID_FILE}"
echo "Launched PID=$(cat "${PID_FILE}")"
echo "Monitor: bash scripts/monitor_oneopes_study.sh ${LOG_DIR}"

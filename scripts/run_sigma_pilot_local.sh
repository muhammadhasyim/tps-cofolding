#!/usr/bin/env bash
# Short local-GPU i.i.d. pilots to fill derived_sigma0.json (rough σ₀ / dump box).
#
# Usage (repo root):
#   bash scripts/run_sigma_pilot_local.sh
#   N_ROUNDS=10 bash scripts/run_sigma_pilot_local.sh
#   MAX_PARALLEL=8 GPUS="0 1 2 3 4 5 6 7" bash scripts/run_sigma_pilot_local.sh
#   TARGETS="1a9u PF0708" bash scripts/run_sigma_pilot_local.sh
#
# Uses every visible GPU by default (``nvidia-smi -L``). At most **one** OneOPES
# study runs per GPU at a time (avoids OOM from stacked Boltz/ConforNet jobs).
# Gpu-burn companion is off by default (OneOPES already saturates L40S).

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/sigma_pilot" "${ROOT}/outputs/sigma_pilot"

SIGMA_PILOT_ROOT="${SIGMA_PILOT_ROOT:-${ROOT}/outputs/sigma_pilot}"
N_ROUNDS="${N_ROUNDS:-5}"
SEED="${SEED:-20260724}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-1}"
STRUCTURE_DUMP_INTERVAL="${STRUCTURE_DUMP_INTERVAL:-1}"
GPU_BURN_COMPANION="${GPU_BURN_COMPANION:-0}"
GPU_BURN_TARGET_UTIL="${GPU_BURN_TARGET_UTIL:-92}"
GPU_BURN_MAX_VRAM_MB="${GPU_BURN_MAX_VRAM_MB:-512}"
COEXIST_GPU_BURN_MONITOR="${COEXIST_GPU_BURN_MONITOR:-0}"
REGENERATE_YAMLS="${REGENERATE_YAMLS:-1}"
MERGE_INTO="${MERGE_INTO:-data/campaigns/studies/ablation_5x11/derived_sigma0.json}"

# Default: targets not yet in derived_sigma0 (pilot fills gaps).
if [[ -z "${TARGETS:-}" ]]; then
  TARGETS="$(
    pixi run --frozen -e default python - <<'PY'
import json
from pathlib import Path
from scripts.ablation_matrix import TARGETS as ALL

into = Path("data/campaigns/studies/ablation_5x11/derived_sigma0.json")
have = set()
if into.is_file():
    payload = json.loads(into.read_text())
    have = set((payload.get("targets") or {}).keys())
missing = [t for t in ALL if t not in have]
print(" ".join(missing))
PY
  )"
fi

read -r -a TARGET_ARR <<< "${TARGETS}"
if [[ "${#TARGET_ARR[@]}" -eq 0 || -z "${TARGET_ARR[0]:-}" ]]; then
  echo "No targets to pilot (all present in ${MERGE_INTO}). Set TARGETS= explicitly to force."
  exit 0
fi

if [[ -z "${GPUS:-}" ]]; then
  mapfile -t GPU_ARR < <(
    nvidia-smi -L 2>/dev/null | sed -n 's/^GPU \([0-9]*\):.*/\1/p'
  )
  if [[ "${#GPU_ARR[@]}" -eq 0 ]]; then
    GPU_ARR=(0)
  fi
else
  read -r -a GPU_ARR <<< "${GPUS}"
fi
echo "sigma pilot: targets=${TARGET_ARR[*]} rounds=${N_ROUNDS} gpus=${GPU_ARR[*]} root=${SIGMA_PILOT_ROOT}"

EXTERNAL_GPU_BURN_PAUSE="${SCRATCH:-/scratch/${USER}}/cofolding-boltzmann/logs/gpu_burn/PAUSE"
_pilot_pause_external_burn() {
  if [[ "${COEXIST_GPU_BURN_MONITOR}" == "1" ]]; then
    return 0
  fi
  mkdir -p "$(dirname "${EXTERNAL_GPU_BURN_PAUSE}")"
  touch "${EXTERNAL_GPU_BURN_PAUSE}"
  echo "paused cofolding-boltzmann monitor gpu-burn (${EXTERNAL_GPU_BURN_PAUSE})"
}
_pilot_unpause_external_burn() {
  if [[ "${COEXIST_GPU_BURN_MONITOR}" == "1" ]]; then
    return 0
  fi
  rm -f "${EXTERNAL_GPU_BURN_PAUSE}"
}
_pilot_pause_external_burn
trap _pilot_unpause_external_burn EXIT

# shellcheck source=scripts/slurm/lib/gpu_burn_companion.sh
source "${ROOT}/scripts/slurm/lib/gpu_burn_companion.sh"
export TPS_COFOLDING_REPO_ROOT="${ROOT}"
export GPU_BURN_COMPANION="${GPU_BURN_COMPANION}"
export GPU_BURN_TARGET_UTIL GPU_BURN_MAX_VRAM_MB
export SCRATCH="${SCRATCH:-/scratch/${USER}}"

_run_one() {
  local gpu="$1"
  local target="$2"
  local log="${ROOT}/logs/sigma_pilot/${target}_gpu${gpu}.log"
  local out="${SIGMA_PILOT_ROOT}/${target}/iid"

  eval "$(pixi run --frozen -e default python "${ROOT}/scripts/ablation_matrix.py" \
    --target "${target}" --method iid --export-shell)"

  export CUDA_VISIBLE_DEVICES="${gpu}"
  export TARGET="${target}"
  # Avoid inheriting a Slurm job id (e.g. from a login-shell export) for gpu-burn paths.
  export SLURM_JOB_ID="sigma_pilot_${target}_gpu${gpu}"
  export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
  export TPS_COMPILE_BATCH_PAD="${TPS_COMPILE_BATCH_PAD:-${SHOOT_BATCH}}"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export MKL_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

  local burn_pidfile="${ROOT}/logs/sigma_pilot/.gpu_burn_${target}_gpu${gpu}.pid"
  export GPU_BURN_COMPANION_PIDFILE="${burn_pidfile}"

  local extra=()
  [[ -n "${QUERY_JSON}" ]] && extra+=(--query-json "${QUERY_JSON}")

  {
    : > "${log}"
    echo "=== ${target} on GPU ${gpu} env=${PIXI_ENV} model=${MODEL_ID} ==="
    echo "yaml=${YAML} out=${out} rounds=${N_ROUNDS} shoot_batch=${SHOOT_BATCH}"
    if [[ "${GPU_BURN_COMPANION}" == "1" ]]; then
      gpu_burn_companion_start || echo "WARN: gpu_burn start failed"
    fi
    cleanup_burn() {
      if [[ "${GPU_BURN_COMPANION}" == "1" ]]; then
        gpu_burn_companion_stop || true
      fi
    }
    trap cleanup_burn EXIT

    # Fresh i.i.d. pilots must not leave partial checkpoints from earlier attempts.
    if [[ -d "${out}" ]]; then
      echo "removing stale pilot output ${out} (resume=never)"
      rm -rf "${out}"
    fi

    if ! pixi run --frozen -e "${PIXI_ENV}" python -m tps_cofolding.evaluation.tps.studies.oneopes \
      --yaml "${YAML}" \
      --output "${out}" \
      --n-rounds "${N_ROUNDS}" \
      --device cuda:0 \
      --n-walkers 1 \
      --seed "${SEED}" \
      --resume never \
      --model-id "${MODEL_ID}" \
      --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
      --structure-dump-interval "${STRUCTURE_DUMP_INTERVAL}" \
      "${extra[@]}"; then
      echo "ERROR: oneopes failed for ${target}"
      exit 1
    fi

    pixi run --frozen -e default python "${ROOT}/scripts/derive_oneopes_sigma_from_checkpoints.py" \
      --run-dir "${out}" \
      --out-json "${out}/sigma_pilot_record.json"
    cleanup_burn
    trap - EXIT
    echo "=== done ${target} ==="
  } >> "${log}" 2>&1
}

declare -A GPU_JOB_PID=()
fail=0

_reap_finished_gpu_jobs() {
  local g pid
  for g in "${GPU_ARR[@]}"; do
    pid="${GPU_JOB_PID[$g]:-}"
    if [[ -n "${pid}" ]] && ! kill -0 "${pid}" 2>/dev/null; then
      wait "${pid}" || fail=1
      unset "GPU_JOB_PID[$g]"
    fi
  done
}

_wait_for_free_gpu() {
  local g
  while true; do
    _reap_finished_gpu_jobs
    for g in "${GPU_ARR[@]}"; do
      if [[ -z "${GPU_JOB_PID[$g]:-}" ]]; then
        echo "${g}"
        return 0
      fi
    done
    sleep 2
  done
}

for target in "${TARGET_ARR[@]}"; do
  gpu="$(_wait_for_free_gpu)"
  echo "launch ${target} -> GPU ${gpu} (log logs/sigma_pilot/${target}_gpu${gpu}.log)"
  _run_one "${gpu}" "${target}" &
  GPU_JOB_PID["${gpu}"]=$!
done

_reap_finished_gpu_jobs
for g in "${GPU_ARR[@]}"; do
  pid="${GPU_JOB_PID[$g]:-}"
  if [[ -n "${pid}" ]]; then
    wait "${pid}" || fail=1
  fi
done

pixi run --frozen -e default python "${ROOT}/scripts/merge_derived_sigma0.py" \
  --pilot-root "${SIGMA_PILOT_ROOT}" \
  --into "${MERGE_INTO}"

if [[ "${REGENERATE_YAMLS}" == "1" ]]; then
  pixi run --frozen -e default python "${ROOT}/scripts/generate_opes_composite_score_pt_yamls.py"
  pixi run --frozen -e default python "${ROOT}/scripts/generate_transfer_ladder_campaigns.py" --ablation-only
fi

exit "${fail}"

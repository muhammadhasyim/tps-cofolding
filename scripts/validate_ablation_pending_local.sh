#!/usr/bin/env bash
# Local validation for ablation cells not RUNNING on Slurm.
#
# Phase 1: CPU preflight (doctor, paths, 1a9u native) — always runs.
# Phase 2: GPU smoke (2 MC rounds + checkpoint at round 2, separate OUT_ROOT).
# By default uses GPU 0 immediately (may share with wrap/burn). Set
# GPU_IDLE_GATE=1 to wait until util <= GPU_UTIL_MAX.
#
# Usage (repo root):
#   bash scripts/validate_ablation_pending_local.sh
#   SKIP_SMOKE=1 bash scripts/validate_ablation_pending_local.sh
#   GPU_IDLE_GATE=1 GPU_UTIL_MAX=15 bash scripts/validate_ablation_pending_local.sh
#   SMOKE_GPU=1 bash scripts/validate_ablation_pending_local.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
# When set, skip phase 1 and only run GPU smoke from smoke_queue.txt.
SMOKE_ONLY="${SMOKE_ONLY:-0}"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/local/ablation_validate"

PIXI="pixi run --frozen -e default python"
LOG="${ROOT}/logs/local/ablation_validate/run.log"
QUEUE="${ROOT}/logs/local/ablation_validate/smoke_queue.txt"
SUMMARY="${ROOT}/logs/local/ablation_validate/smoke_summary.tsv"

GPU_IDLE_GATE="${GPU_IDLE_GATE:-0}"
GPU_UTIL_MAX="${GPU_UTIL_MAX:-12}"
GPU_WAIT_SEC="${GPU_WAIT_SEC:-120}"
SMOKE_GPU="${SMOKE_GPU:-0}"
SMOKE_N_ROUNDS="${SMOKE_N_ROUNDS:-2}"
SMOKE_CHECKPOINT_INTERVAL="${SMOKE_CHECKPOINT_INTERVAL:-2}"
SKIP_SMOKE="${SKIP_SMOKE:-0}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/ablation_smoke_local}"
SEED="${SEED:-20260724}"

exec > >(tee -a "${LOG}") 2>&1
echo "=== validate_ablation_pending_local $(date -Is) ==="
echo "  GPU_IDLE_GATE=${GPU_IDLE_GATE}  SMOKE_GPU=${SMOKE_GPU}  SKIP_SMOKE=${SKIP_SMOKE}  OUT_ROOT=${OUT_ROOT}"

preflight_rc=0
if [[ "${SMOKE_ONLY}" != "1" ]]; then
  echo "--- phase 1: preflight ---"
  set +e
  ${PIXI} "${ROOT}/scripts/validate_ablation_cells_local.py" \
    --json-out "${ROOT}/logs/local/ablation_validate/preflight.json"
  preflight_rc=$?
  set -e

  # Smoke queue: preflight OK, not RUNNING in Slurm.
  ${PIXI} - <<'PY' | tee "${QUEUE}"
import json
from pathlib import Path
p = Path("logs/local/ablation_validate/preflight.json")
data = json.loads(p.read_text())
running = set(data.get("running_skipped") or [])
for row in data["results"]:
    if row.get("ok") and row["index"] not in running:
        print(row["index"])
PY
else
  echo "--- phase 1 skipped (SMOKE_ONLY=1) ---"
  [[ -f "${QUEUE}" ]] || { echo "missing ${QUEUE}"; exit 1; }
fi

if [[ "${SKIP_SMOKE}" == "1" ]]; then
  echo "SKIP_SMOKE=1; smoke phase omitted."
  exit "${preflight_rc}"
fi

echo "--- phase 2: GPU smoke ---"
echo -e "index\tlabel\tstatus\tmessage" > "${SUMMARY}"

_gpu_util() {
  nvidia-smi --query-gpu=index,utilization.gpu --format=csv,noheader,nounits 2>/dev/null \
    | awk -F', ' '{print $1, $2}'
}

_wait_for_idle_gpu() {
  local need="${GPU_WAIT_SEC}" count=0
  while true; do
    local pick=""
    while read -r idx util; do
      if [[ "${util}" -le "${GPU_UTIL_MAX}" ]]; then
        pick="${idx}"
        break
      fi
    done < <(_gpu_util)
    if [[ -n "${pick}" ]]; then
      count=$((count + 1))
      if [[ "${count}" -ge 3 ]]; then
        echo "${pick}"
        return 0
      fi
    else
      count=0
    fi
    echo "  waiting for GPU util<=${GPU_UTIL_MAX}% (wrap may hold both GPUs)..." >&2
    sleep 10
  done
}

_run_smoke() {
  local index="$1"
  eval "$(${PIXI} "${ROOT}/scripts/ablation_matrix.py" --index "${index}" --export-shell)"
  local label="${TARGET}/${METHOD}"
  local out="${OUT_ROOT}/${TARGET}/${METHOD}"
  mkdir -p "${out}"
  export MODE=smoke
  export OUT_ROOT
  export RESUME=never
  export CELL_INDEX="${index}"
  export OUTPUT="${out}"
  export CHECKPOINT_INTERVAL="${SMOKE_CHECKPOINT_INTERVAL}"
  export SEED
  export TPS_COFOLDING_PIXI_ENV="${PIXI_ENV}"
  # shellcheck source=scripts/slurm/lib/bootstrap_repo.sh
  source "${ROOT}/scripts/slurm/lib/bootstrap_repo.sh"
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
  export TPS_CROSS_REPLICA_SHOOT_BATCH="${SHOOT_BATCH}"
  export TPS_COMPILE_BATCH_PAD="${TPS_COMPILE_BATCH_PAD:-${SHOOT_BATCH}}"

  local smoke_log="${ROOT}/logs/local/ablation_validate/smoke_${index}.log"
  echo "  smoke index=${index} ${label} gpu=${CUDA_VISIBLE_DEVICES:-0} -> ${smoke_log}"
  set +e
  pixi run --frozen -e "${PIXI_ENV}" python -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${YAML}" \
    --output "${out}" \
    --n-rounds "${SMOKE_N_ROUNDS}" \
    --device "cuda:${CUDA_VISIBLE_DEVICES:-0}" \
    --n-walkers 1 \
    --seed "${SEED}" \
    --resume never \
    --model-id "${MODEL_ID}" \
    --checkpoint-interval "${SMOKE_CHECKPOINT_INTERVAL}" \
    ${QUERY_JSON:+--query-json "${QUERY_JSON}"} \
    > "${smoke_log}" 2>&1
  local rc=$?
  set -e
  if [[ "${rc}" -eq 0 && -f "${out}/checkpoints/LATEST" ]]; then
    echo -e "${index}\t${label}\tok\t" >> "${SUMMARY}"
  elif [[ "${rc}" -eq 0 ]]; then
    echo -e "${index}\t${label}\tfail\tno checkpoint LATEST after smoke" >> "${SUMMARY}"
    rc=1
  else
    local msg
    msg="$(tail -3 "${smoke_log}" | tr '\n' ' ')"
    echo -e "${index}\t${label}\tfail\t${msg}" >> "${SUMMARY}"
  fi
  return "${rc}"
}

_pick_gpu() {
  if [[ "${GPU_IDLE_GATE}" == "1" ]]; then
    _wait_for_idle_gpu
  else
    echo "${SMOKE_GPU}"
  fi
}

smoke_fail=0
while read -r index; do
  [[ -z "${index}" ]] && continue
  gpu="$(_pick_gpu)"
  export CUDA_VISIBLE_DEVICES="${gpu}"
  if ! _run_smoke "${index}"; then
    smoke_fail=$((smoke_fail + 1))
  fi
done < "${QUEUE}"

echo "Smoke failures: ${smoke_fail} (see ${SUMMARY})"
exit $((preflight_rc + smoke_fail))

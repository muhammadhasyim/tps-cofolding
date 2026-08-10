#!/usr/bin/env bash
# Local IID baselines for showcase prod cells (boltz2 + confornet_phi × 5 targets).
#
# Writes to outputs/showcase_prod/{model}/{target}/iid/ with histogram FES on the
# prod YAML dump grid. Does NOT kill gpu-burn: by default shares GPUs when VRAM
# headroom exists (burn uses ~512 MiB on L40S).
#
# Usage (repo root):
#   nohup bash scripts/run_showcase_prod_iid_local.sh >> logs/showcase_prod_iid_local.log 2>&1 &
#
# Env:
#   OUT_ROOT=outputs/showcase_prod
#   N_SAMPLES=2000          # match ~production sample budget scale
#   MAX_PARALLEL=1          # keep 1 while sharing GPUs with burn
#   IID_COEXIST_WITH_BURN=1 # default: never kill gpu_burn.py
#   IID_GPU_EXCLUDE_BURN=0  # set 1 to wait for a burn-free GPU instead
#   MODELS="boltz2 confornet_phi"
#   TARGETS="chignolin cryptic 1a9u kinase mek1"

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs

OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/showcase_prod}"
N_SAMPLES="${N_SAMPLES:-2000}"
BATCH_SIZE="${BATCH_SIZE:-2}"
MAX_PARALLEL="${MAX_PARALLEL:-1}"
IID_COEXIST_WITH_BURN="${IID_COEXIST_WITH_BURN:-1}"
IID_GPU_EXCLUDE_BURN="${IID_GPU_EXCLUDE_BURN:-0}"
MASTER_LOG="${MASTER_LOG:-logs/showcase_prod_iid_local.log}"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 confornet_phi})
# shellcheck disable=SC2206
TARGETS=(${TARGETS:-chignolin cryptic 1a9u kinase mek1})

declare -A PROD_YAML=(
  [chignolin]="data/campaigns/studies/oneopes_chignolin_score_tempering_prod.yaml"
  [cryptic]="data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml"
  [1a9u]="data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_prod.yaml"
  [kinase]="data/campaigns/studies/oneopes_kinase_dfg_score_tempering_prod.yaml"
  [mek1]="data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml"
)

declare -A PIXI_FOR_MODEL=(
  [boltz2]=default
  [confornet_phi]=default
)

_log() {
  echo "[$(date -Is)] $*" | tee -a "${MASTER_LOG}"
}

_gpu_burn_on_index() {
  local gpu="$1"
  local uuid
  uuid="$(nvidia-smi --query-gpu=uuid --format=csv,noheader -i "${gpu}" 2>/dev/null | head -1 | tr -d ' ')"
  [[ -z "${uuid}" ]] && return 1
  local line pid args
  while IFS= read -r line; do
    [[ -z "${line}" ]] && continue
    pid="${line%%,*}"
    pid="${pid// /}"
    args="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${args}" == *gpu_burn.py* ]]; then
      return 0
    fi
  done < <(nvidia-smi --query-compute-apps=pid,gpu_uuid --format=csv,noheader 2>/dev/null | grep "${uuid}" || true)
  return 1
}

_gpu_mem_used_mib() {
  local gpu="$1"
  nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" 2>/dev/null | tr -d ' '
}

_gpu_usable() {
  local gpu="$1"
  local mem
  mem="$(_gpu_mem_used_mib "${gpu}")"
  if [[ ! "${mem}" =~ ^[0-9]+$ ]]; then
    return 1
  fi
  if [[ "${IID_GPU_EXCLUDE_BURN}" == "1" ]] && _gpu_burn_on_index "${gpu}"; then
    return 1
  fi
  if [[ "${IID_COEXIST_WITH_BURN}" != "1" ]] && _gpu_burn_on_index "${gpu}"; then
    return 1
  fi
  # L40S: burn holds ~1.2 GiB; Boltz needs headroom.
  if (( mem > 40000 )); then
    return 1
  fi
  return 0
}

declare -A PIDS=()
declare -A GPU_OF=()

_wait_slot() {
  while (( ${#PIDS[@]} >= MAX_PARALLEL )); do
    for pid in "${!PIDS[@]}"; do
      if ! kill -0 "${pid}" 2>/dev/null; then
        wait "${pid}" || true
        unset "PIDS[${pid}]"
        unset "GPU_OF[${pid}]"
      fi
    done
    sleep 10
  done
}

_pick_gpu() {
  local used="" pid g mem best_gpu="" best_mem=999999
  for pid in "${!GPU_OF[@]}"; do
    used+=" ${GPU_OF[${pid}]}"
  done
  local n
  n="$(nvidia-smi --query-gpu=index --format=csv,noheader 2>/dev/null | wc -l | tr -d ' ')"
  [[ "${n}" =~ ^[0-9]+$ ]] || n=1
  for g in $(seq 0 $((n - 1))); do
    if [[ " ${used} " == *" ${g} "* ]]; then
      continue
    fi
    if ! _gpu_usable "${g}"; then
      continue
    fi
    mem="$(_gpu_mem_used_mib "${g}")"
    if [[ "${mem}" =~ ^[0-9]+$ ]] && (( mem < best_mem )); then
      best_mem="${mem}"
      best_gpu="${g}"
    fi
  done
  if [[ -n "${best_gpu}" ]]; then
    echo "${best_gpu}"
    return 0
  fi
  return 1
}

_iid_done() {
  local out="$1"
  [[ -f "${out}/cv_samples.npy" ]] || return 1
  if compgen -G "${out}/model_fes/iid_fes_2d_*.json" > /dev/null; then
    return 0
  fi
  local n
  n="$(pixi run --frozen -e default python - <<PY
import numpy as np
from pathlib import Path
p = Path("${out}") / "cv_samples.npy"
print(int(np.load(p).shape[0]))
PY
)"
  (( n >= N_SAMPLES ))
}

_run_cell() {
  local model="$1" target="$2" gpu="$3"
  local yaml_rel="${PROD_YAML[${target}]}"
  local yaml="${ROOT}/${yaml_rel}"
  local out="${OUT_ROOT}/${model}/${target}/iid"
  local log="logs/showcase_prod_iid_${model}_${target}.log"
  local pixi_env="${PIXI_FOR_MODEL[${model}]:-default}"
  mkdir -p "${out}"
  _log "START IID gpu=${gpu} ${model}/${target} n=${N_SAMPLES} -> ${out}"
  {
    echo "=== IID ${model}/${target} gpu=${gpu} ==="
    date -Is
    export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
    export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
    export PYTHONUNBUFFERED=1
    export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
    CUDA_VISIBLE_DEVICES="${gpu}" pixi run --frozen -e "${pixi_env}" \
      python scripts/sample_boltz_iid_cvs.py \
      --yaml "${yaml}" \
      --output "${out}" \
      --device cuda:0 \
      --seed 20260724 \
      --n-samples "${N_SAMPLES}" \
      --batch-size "${BATCH_SIZE}" \
      --score-scale 1.0 \
      --model-id "${model}"
    CUDA_VISIBLE_DEVICES="${gpu}" pixi run --frozen -e default \
      python scripts/plot_iid_fes_from_prod_yaml.py \
      --input-dir "${out}" \
      --prod-yaml "${yaml}" \
      --output-dir "${out}/model_fes"
    cat > "${out}/cell_meta.json" <<EOF
{
  "target": "${target}",
  "model": "${model}",
  "sampler": "iid",
  "status": "done",
  "n_samples_target": ${N_SAMPLES},
  "prod_yaml": "${yaml_rel}"
}
EOF
    echo "exit_code=0"
    date -Is
  } >"${log}" 2>&1
  _log "END IID gpu=${gpu} ${model}/${target} (see ${log})"
}

_log "showcase prod IID local start OUT_ROOT=${OUT_ROOT} N_SAMPLES=${N_SAMPLES} MAX_PARALLEL=${MAX_PARALLEL} coexist_burn=${IID_COEXIST_WITH_BURN}"

for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    out="${OUT_ROOT}/${model}/${target}/iid"
    yaml="${ROOT}/${PROD_YAML[${target}]}"
    if [[ ! -f "${yaml}" ]]; then
      _log "skip missing yaml ${yaml}"
      continue
    fi
    if _iid_done "${out}"; then
      _log "skip done ${model}/${target}"
      continue
    fi
    _wait_slot
    while true; do
      if gpu="$(_pick_gpu)"; then
        break
      fi
      _log "waiting for usable GPU (burn coexist=${IID_COEXIST_WITH_BURN}) ..."
      sleep 45
    done
    _run_cell "${model}" "${target}" "${gpu}" &
    pid=$!
    PIDS[${pid}]=1
    GPU_OF[${pid}]="${gpu}"
  done
done

for pid in "${!PIDS[@]}"; do
  wait "${pid}" || _log "WARN cell failed pid=${pid}"
done

_log "showcase prod IID local finished"

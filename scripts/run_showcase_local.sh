#!/usr/bin/env bash
# Local showcase orchestrator: IID baselines first, then Stage-B TPS-OPES-PT
# overflow into outputs/showcase_local/ (never mixed with SLURM trees).
#
# Usage (from repo root, on a GPU node):
#   nohup bash scripts/run_showcase_local.sh > logs/showcase_local.log 2>&1 &
#
# Env:
#   MAX_PARALLEL=2
#   N_ROUNDS=500000
#   N_SAMPLES=auto
#   SKIP_IID=0|1
#   SKIP_PT=0|1
#   WAIT_FOR_FREE_GPU=1   # poll until a free GPU appears (default 1)

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p logs outputs/showcase_local outputs/analysis

MAX_PARALLEL="${MAX_PARALLEL:-2}"
N_ROUNDS="${N_ROUNDS:-500000}"
N_SAMPLES="${N_SAMPLES:-auto}"
RESUME="${RESUME:-auto}"
SKIP_PREP="${SKIP_PREP:-1}"
SKIP_IID="${SKIP_IID:-0}"
SKIP_PT="${SKIP_PT:-0}"
WAIT_FOR_FREE_GPU="${WAIT_FOR_FREE_GPU:-1}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/showcase_local}"
MASTER_LOG="${MASTER_LOG:-outputs/analysis/showcase_local.log}"

MODELS=(boltz2 decaf confornet_phi)
IID_TARGETS=(chignolin cryptic 1a9u)

# Stage-B overflow priority: decaf first (often unstarted), then boltz2/confornet.
PT_CELLS=(
  "decaf|kinase|data/campaigns/studies/oneopes_kinase_dfg_score_tempering_stage_b.yaml"
  "decaf|mek1|data/campaigns/studies/oneopes_mek1_fzc_score_tempering_stage_b.yaml"
  "decaf|chignolin|data/campaigns/studies/oneopes_chignolin_score_tempering_stage_b.yaml"
  "decaf|cryptic|data/campaigns/studies/oneopes_cryptic_score_tempering_stage_b.yaml"
  "decaf|1a9u|data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_stage_b.yaml"
  "boltz2|kinase|data/campaigns/studies/oneopes_kinase_dfg_score_tempering_stage_b.yaml"
  "boltz2|mek1|data/campaigns/studies/oneopes_mek1_fzc_score_tempering_stage_b.yaml"
  "confornet_phi|kinase|data/campaigns/studies/oneopes_kinase_dfg_score_tempering_stage_b.yaml"
  "confornet_phi|mek1|data/campaigns/studies/oneopes_mek1_fzc_score_tempering_stage_b.yaml"
  "boltz2|chignolin|data/campaigns/studies/oneopes_chignolin_score_tempering_stage_b.yaml"
  "boltz2|cryptic|data/campaigns/studies/oneopes_cryptic_score_tempering_stage_b.yaml"
  "boltz2|1a9u|data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_stage_b.yaml"
  "confornet_phi|chignolin|data/campaigns/studies/oneopes_chignolin_score_tempering_stage_b.yaml"
  "confornet_phi|cryptic|data/campaigns/studies/oneopes_cryptic_score_tempering_stage_b.yaml"
  "confornet_phi|1a9u|data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_stage_b.yaml"
)

_log() {
  echo "[$(date -Is)] $*" | tee -a "${MASTER_LOG}"
}

_gpu_free() {
  # True if no compute processes on the given CUDA device index.
  local gpu="$1"
  if ! command -v nvidia-smi >/dev/null 2>&1; then
    return 0
  fi
  # Map logical index via CUDA_VISIBLE_DEVICES-style: check by index in nvidia-smi
  local used
  used="$(nvidia-smi --query-compute-apps=gpu_uuid --format=csv,noheader 2>/dev/null | wc -l || echo 0)"
  # Per-GPU check via index
  local mem
  mem="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i "${gpu}" 2>/dev/null | tr -d ' ' || echo 99999)"
  # Consider free if < 500 MiB used
  if [[ "${mem}" =~ ^[0-9]+$ ]] && (( mem < 500 )); then
    return 0
  fi
  return 1
}

_wait_gpus_ready() {
  if [[ "${WAIT_FOR_FREE_GPU}" != "1" ]]; then
    return 0
  fi
  _log "waiting for ${MAX_PARALLEL} free GPU(s) ..."
  while true; do
    local free=0
    local g
    for g in $(seq 0 $((MAX_PARALLEL - 1))); do
      if _gpu_free "${g}"; then
        free=$((free + 1))
      fi
    done
    if (( free >= 1 )); then
      _log "found ${free} free GPU(s); starting"
      return 0
    fi
    sleep 60
  done
}

_slurm_owns() {
  # True if SLURM already owns this model/target production cell.
  local model="$1"
  local target="$2"
  local sampler="${3:-}"
  if [[ -n "${sampler}" ]]; then
    squeue -u "${USER}" -h -n "fp_showcase_${model}_${target}_${sampler}" 2>/dev/null | grep -q . && return 0
    squeue -u "${USER}" -h -n "fp_${model}_${target}_${sampler}" 2>/dev/null | grep -q . && return 0
  fi
  squeue -u "${USER}" -h -n "sb_${model}_${target}" 2>/dev/null | grep -q . && return 0
  return 1
}

_cell_done_rounds() {
  local cell="$1"
  local target_rounds="$2"
  if [[ -f "${cell}/cell_meta.json" ]] && grep -q '"status": "done"' "${cell}/cell_meta.json" 2>/dev/null; then
    return 0
  fi
  local latest="${cell}/checkpoints/LATEST"
  if [[ -f "${latest}" ]]; then
    local step
    step="$(tr -d '[:space:]' < "${latest}" || true)"
    if [[ "${step}" =~ step_0*([0-9]+) ]]; then
      local n="${BASH_REMATCH[1]}"
      n=$((10#${n}))
      if (( n >= target_rounds )); then
        return 0
      fi
    fi
  fi
  return 1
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
    sleep 15
  done
}

_free_gpu() {
  local used=""
  for pid in "${!GPU_OF[@]}"; do
    used+=" ${GPU_OF[${pid}]}"
  done
  local g
  for g in $(seq 0 $((MAX_PARALLEL - 1))); do
    if [[ " ${used} " != *" ${g} "* ]]; then
      # Prefer actually free device if waiting mode
      if _gpu_free "${g}" || [[ "${WAIT_FOR_FREE_GPU}" != "1" ]]; then
        echo "${g}"
        return
      fi
    fi
  done
  # Fallback: first unused slot index
  for g in $(seq 0 $((MAX_PARALLEL - 1))); do
    if [[ " ${used} " != *" ${g} "* ]]; then
      echo "${g}"
      return
    fi
  done
  echo "0"
}

_run_iid() {
  local model="$1" target="$2" gpu="$3"
  local out="${OUT_ROOT}/${model}/${target}/iid"
  local log="logs/showcase_local_iid_${model}_${target}.log"
  mkdir -p "${out}"
  _log "START IID gpu=${gpu} ${model}/${target} -> ${out}"
  {
    echo "=== IID ${model}/${target} gpu=${gpu} ==="
    date -Is
    eval "$(pixi run --frozen -e default python scripts/slurm/resolve_focused_cell.py \
      --target "${target}" --model "${model}" --sampler iid --stage a --check)"
    echo "YAML=${YAML} PIXI_ENV=${PIXI_ENV}"
    CUDA_VISIBLE_DEVICES="${gpu}" pixi run --frozen -e "${PIXI_ENV}" \
      python scripts/run_focused_iid_baseline.py \
      --target "${target}" \
      --model "${model}" \
      --eval-yaml "${YAML}" \
      --output "${out}" \
      --out-root "${OUT_ROOT}" \
      --n-samples "${N_SAMPLES}" \
      --n-rounds "${N_ROUNDS}" \
      --device cuda:0 \
      --score
    echo "exit_code=$?"
    date -Is
  } >"${log}" 2>&1
  local rc=$?
  _log "END IID gpu=${gpu} ${model}/${target} rc=${rc}"
  return "${rc}"
}

_run_pt() {
  local model="$1" target="$2" yaml="$3" gpu="$4"
  local out="${OUT_ROOT}/${model}/${target}/opes_pt"
  local log="logs/showcase_local_pt_${model}_${target}.log"
  mkdir -p "${out}"
  _log "START PT gpu=${gpu} ${model}/${target} -> ${out}"
  CUDA_VISIBLE_DEVICES="${gpu}" \
    TARGET="${target}" MODEL="${model}" OUTPUT="${out}" \
    N_ROUNDS="${N_ROUNDS}" MODE=prod RESUME="${RESUME}" SKIP_PREP="${SKIP_PREP}" \
    YAML_OVERRIDE="${ROOT}/${yaml}" \
    bash scripts/slurm/run_oneopes_score_tempering.slurm \
    >"${log}" 2>&1
  local rc=$?
  _log "END PT gpu=${gpu} ${model}/${target} rc=${rc}"
  return "${rc}"
}

_log "showcase local start max_parallel=${MAX_PARALLEL} out_root=${OUT_ROOT}"
_wait_gpus_ready

# ---------------------------------------------------------------------------
# Phase 1: IID
# ---------------------------------------------------------------------------
if [[ "${SKIP_IID}" != "1" ]]; then
  _log "Phase 1: IID baselines"
  for model in "${MODELS[@]}"; do
    for target in "${IID_TARGETS[@]}"; do
      out="${OUT_ROOT}/${model}/${target}/iid"
      if [[ -f "${out}/cell_meta.json" ]] && grep -q '"status": "done"' "${out}/cell_meta.json" 2>/dev/null; then
        _log "skip IID done ${model}/${target}"
        continue
      fi
      if [[ -f "${out}/compute_cost.json" ]]; then
        _log "skip IID has compute_cost ${model}/${target}"
        continue
      fi
      _wait_slot
      # Wait until a free GPU is available before launching
      while true; do
        gpu="$(_free_gpu)"
        if _gpu_free "${gpu}" || [[ "${WAIT_FOR_FREE_GPU}" != "1" ]]; then
          break
        fi
        sleep 30
      done
      _run_iid "${model}" "${target}" "${gpu}" &
      pid=$!
      PIDS[${pid}]=1
      GPU_OF[${pid}]="${gpu}"
    done
  done
  for pid in "${!PIDS[@]}"; do
    wait "${pid}" || true
    unset "PIDS[${pid}]"
    unset "GPU_OF[${pid}]"
  done
  _log "Phase 1 IID complete"
else
  _log "SKIP_IID=1"
fi

# ---------------------------------------------------------------------------
# Phase 2: Stage-B PT overflow (skip cells owned by SLURM)
# ---------------------------------------------------------------------------
if [[ "${SKIP_PT}" != "1" ]]; then
  _log "Phase 2: Stage-B PT overflow"
  for entry in "${PT_CELLS[@]}"; do
    IFS='|' read -r model target yaml <<<"${entry}"
    out="${OUT_ROOT}/${model}/${target}/opes_pt"
    if _slurm_owns "${model}" "${target}" "opes_pt"; then
      _log "skip PT SLURM-owned ${model}/${target}"
      continue
    fi
    # Also skip if focused_paper_stage_b / showcase_stage_b already has a SLURM job
    # covering the same science cell (kinase/mek1 use sb_ prefix without sampler).
    if _cell_done_rounds "${out}" "${N_ROUNDS}"; then
      _log "skip PT local-done ${model}/${target}"
      continue
    fi
    # Prefer not to duplicate long SLURM production dirs that are already far along
    # when SLURM is actively running them; ownership check above covers that.
    _wait_slot
    while true; do
      gpu="$(_free_gpu)"
      if _gpu_free "${gpu}" || [[ "${WAIT_FOR_FREE_GPU}" != "1" ]]; then
        break
      fi
      sleep 30
    done
    _run_pt "${model}" "${target}" "${yaml}" "${gpu}" &
    pid=$!
    PIDS[${pid}]=1
    GPU_OF[${pid}]="${gpu}"
  done
  for pid in "${!PIDS[@]}"; do
    wait "${pid}" || true
  done
  _log "Phase 2 PT complete"
else
  _log "SKIP_PT=1"
fi

_log "showcase local finished"

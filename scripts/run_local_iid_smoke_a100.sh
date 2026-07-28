#!/usr/bin/env bash
# Resume iid smokes on a shared A100 (sequential, one cell at a time).
# Does not kill or signal other GPU jobs; uses separate log/output dirs.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

LOGDIR="${ROOT}/logs/local_iid_smoke_a100"
OUT_ROOT="${ROOT}/outputs/focused_paper_smoke_a100"
GPU="${SMOKE_GPU:-0}"
mkdir -p "${LOGDIR}"

# Avoid competing for GPU memory with other processes on the same device.
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

run_cell() {
  local target="$1"
  local model="$2"
  local log="${LOGDIR}/${model}_${target}.log"
  local out="${OUT_ROOT}/${model}/${target}/iid"

  eval "$(pixi run --frozen -e default python scripts/slurm/resolve_focused_cell.py \
    --target "${target}" --model "${model}" --sampler iid --check)" || {
    echo "FAIL resolve ${model}/${target}" | tee "${log}"
    return 2
  }

  {
    echo "=== smoke ${model}/${target} gpu=${GPU} host=$(hostname) ==="
    echo "YAML=${YAML} PIXI_ENV=${PIXI_ENV}"
    echo "OUTPUT=${out}"
    echo "NOTE: sharing GPU with other jobs; sequential single-cell runs"
    date -Is
  } > "${log}"

  set +e
  CUDA_VISIBLE_DEVICES="${GPU}" pixi run --frozen -e "${PIXI_ENV}" \
    python scripts/run_focused_iid_baseline.py \
    --target "${target}" \
    --model "${model}" \
    --eval-yaml "${YAML}" \
    --output "${out}" \
    --out-root "${OUT_ROOT}" \
    --n-samples 1 \
    --device cuda:0 \
    --score >> "${log}" 2>&1
  local rc=$?
  set -e

  if [[ -f "${out}/cell_meta.json" ]]; then
    echo "--- cell_meta.json ---" >> "${log}"
    cat "${out}/cell_meta.json" >> "${log}"
  fi
  echo "exit_code=${rc}" >> "${log}"
  date -Is >> "${log}"
  return "${rc}"
}

# Cells still failing or not completed on prior nodes (skip known-green).
CELLS=(
  "boltz2 chignolin"
  "decaf cryptic"
  "decaf 1a9u"
  "of3p chignolin"
  "protenix chignolin"
)

declare -A RESULTS=()
for entry in "${CELLS[@]}"; do
  read -r model target <<< "${entry}"
  # Continue past single-cell failures so the full smoke queue still runs.
  set +e
  run_cell "${target}" "${model}"
  RESULTS["${model}/${target}"]=$?
  set -e
done

echo ""
echo "=== iid smoke summary (A100 resume) ==="
echo "host=$(hostname) gpu=${GPU}"
for key in "${!RESULTS[@]}"; do
  rc="${RESULTS[$key]}"
  if [[ "${rc}" -eq 0 ]]; then
    echo "  OK   ${key}"
  else
    echo "  FAIL ${key} (exit ${rc})"
  fi
done

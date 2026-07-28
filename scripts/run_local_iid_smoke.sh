#!/usr/bin/env bash
# Run focused-paper iid smoke cells locally (N_SAMPLES=1).
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
LOGDIR="${ROOT}/logs/local_iid_smoke"
OUT_ROOT="${ROOT}/outputs/focused_paper_smoke"
mkdir -p "${LOGDIR}"

run_cell() {
  local target="$1"
  local model="$2"
  local gpu="$3"
  local log="${LOGDIR}/${model}_${target}.log"
  local out="${OUT_ROOT}/${model}/${target}/iid"

  eval "$(pixi run --frozen -e default python scripts/slurm/resolve_focused_cell.py \
    --target "${target}" --model "${model}" --sampler iid --check)" || {
    echo "FAIL resolve ${model}/${target}" | tee "${log}"
    return 2
  }

  {
    echo "=== smoke ${model}/${target} gpu=${gpu} ==="
    echo "YAML=${YAML} PIXI_ENV=${PIXI_ENV}"
    echo "OUTPUT=${out}"
    date -Is
  } > "${log}"

  set +e
  CUDA_VISIBLE_DEVICES="${gpu}" pixi run --frozen -e "${PIXI_ENV}" \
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

# model target gpu
CELLS=(
  "boltz2 chignolin 0"
  "boltz2 cryptic 1"
  "boltz2 1a9u 0"
  "boltz2 slc39 1"
  "decaf cryptic 0"
  "decaf 1a9u 1"
  "of3p chignolin 0"
  "protenix chignolin 1"
  "confornet_phi slc39 0"
)

declare -A RESULTS=()
i=0
while (( i < ${#CELLS[@]} )); do
  read -r model target gpu <<< "${CELLS[$i]}"
  run_cell "${target}" "${model}" "${gpu}"
  RESULTS["${model}/${target}"]=$?
  if (( i + 1 < ${#CELLS[@]} )); then
    read -r model2 target2 gpu2 <<< "${CELLS[$((i + 1))]}"
    run_cell "${target2}" "${model2}" "${gpu2}"
    RESULTS["${model2}/${target2}"]=$?
  fi
  i=$((i + 2))
done

echo ""
echo "=== iid smoke summary ==="
for key in "${!RESULTS[@]}"; do
  rc="${RESULTS[$key]}"
  if [[ "${rc}" -eq 0 ]]; then
    echo "  OK   ${key}"
  else
    echo "  FAIL ${key} (exit ${rc})"
  fi
done

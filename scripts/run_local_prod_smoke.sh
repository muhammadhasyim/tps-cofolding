#!/usr/bin/env bash
# Run prod-track OneOPES smokes locally on cuda:0 (shares GPU with any existing job).
#
# Usage:
#   bash scripts/run_local_prod_smoke.sh
#   N_ROUNDS=10000 MODELS="boltz2" TARGETS="chignolin" bash scripts/run_local_prod_smoke.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p "${ROOT}/logs/smoke_prod_prescreen" "${ROOT}/outputs/smoke_prod_prescreen"

N_ROUNDS="${N_ROUNDS:-10000}"
OUT_ROOT="${OUT_ROOT:-${ROOT}/outputs/smoke_prod_prescreen}"
LOG_ROOT="${LOG_ROOT:-${ROOT}/logs/smoke_prod_prescreen}"
DEVICE="${SMOKE_DEVICE:-cuda:0}"
INTEGRATOR="${INTEGRATOR:-euler}"
COLLECT_INTERVAL="${COLLECT_INTERVAL:-10}"
CHECKPOINT_INTERVAL="${CHECKPOINT_INTERVAL:-5000}"
SEED_DEFAULT="${SEED:-20260724}"

# shellcheck disable=SC2206
MODELS=(${MODELS:-boltz2 decaf confornet_phi})
# shellcheck disable=SC2206
TARGETS=(${TARGETS:-chignolin cryptic 1a9u kinase mek1})

declare -A PROD_YAML=(
  [chignolin]="${ROOT}/data/campaigns/studies/oneopes_chignolin_score_tempering_prod.yaml"
  [cryptic]="${ROOT}/data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml"
  [1a9u]="${ROOT}/data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_prod.yaml"
  [kinase]="${ROOT}/data/campaigns/studies/oneopes_kinase_dfg_score_tempering_prod.yaml"
  [mek1]="${ROOT}/data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml"
)

export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
export NUMEXPR_MAX_THREADS="${NUMEXPR_MAX_THREADS:-1}"
export PYTHONUNBUFFERED=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"

echo "=== Local prod smoke matrix ==="
echo "  device=${DEVICE}  n_rounds=${N_ROUNDS}"
echo "  models=${MODELS[*]}"
echo "  targets=${TARGETS[*]}"
echo "  out_root=${OUT_ROOT}"
echo "  started=$(date -Is)"
nvidia-smi || true

_run_cell() {
  local model="$1"
  local target="$2"
  local yaml="${PROD_YAML[${target}]:-}"
  local out="${OUT_ROOT}/${model}/${target}"
  local log="${LOG_ROOT}/${model}_${target}.log"

  if [[ -z "${yaml}" || ! -f "${yaml}" ]]; then
    echo "FAIL missing prod YAML for target=${target}" | tee -a "${LOG_ROOT}/master.log"
    return 1
  fi

  if [[ -f "${out}/oneopes_summary.json" ]]; then
    local completed
    completed="$(python3 -c "import json; print(json.load(open('${out}/oneopes_summary.json')).get('completed_round', 0))" 2>/dev/null || echo 0)"
    if (( completed >= N_ROUNDS )); then
      echo "SKIP done ${model}/${target} (${completed} rounds)" | tee -a "${LOG_ROOT}/master.log"
      return 0
    fi
  fi

  echo "" | tee -a "${LOG_ROOT}/master.log"
  echo "START ${model}/${target} $(date -Is)" | tee -a "${LOG_ROOT}/master.log"
  mkdir -p "${out}"

  # shellcheck disable=SC1090
  eval "$(pixi run --frozen -e default python scripts/slurm/resolve_matrix_cell.py --target "${target}" --model "${model}")"
  local pixi_env="${PIXI_ENV:-default}"
  local pixi="pixi run --frozen -e ${pixi_env}"
  local seed="${SEED_DEFAULT}"
  if [[ "${model}" == "boltz2" && "${target}" == "chignolin" ]]; then
    seed=20260722
  fi

  local extra=()
  [[ -n "${OF3P_QUERY_JSON:-}" ]] && extra+=(--query-json "${OF3P_QUERY_JSON}")
  [[ -n "${PROTENIX_JSON:-}" ]] && extra+=(--protenix-json "${PROTENIX_JSON}")

  set +e
  ${pixi} python -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${yaml}" \
    --output "${out}" \
    --n-rounds "${N_ROUNDS}" \
    --device "${DEVICE}" \
    --integrator "${INTEGRATOR}" \
    --seed "${seed}" \
    --n-walkers 1 \
    --collect-replica0-interval "${COLLECT_INTERVAL}" \
    --checkpoint-interval "${CHECKPOINT_INTERVAL}" \
    --checkpoint-keep-last 2 \
    --resume never \
    --reshuffle-prob 0.35 \
    --model-id "${model}" \
    "${extra[@]}" 2>&1 | tee "${log}"
  local rc=${PIPESTATUS[0]}
  set -e

  if [[ "${rc}" -eq 0 ]]; then
    python3 - <<PY
import json, time
from pathlib import Path
out = Path("${out}")
meta = {
    "model": "${model}",
    "target": "${target}",
    "n_rounds": ${N_ROUNDS},
    "status": "done",
    "finished_unix": time.time(),
    "campaign_yaml": "${yaml}",
}
(out / "cell_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
PY
    echo "DONE ${model}/${target} $(date -Is)" | tee -a "${LOG_ROOT}/master.log"
  else
    echo "FAIL ${model}/${target} exit=${rc} $(date -Is)" | tee -a "${LOG_ROOT}/master.log"
    return "${rc}"
  fi
}

for model in "${MODELS[@]}"; do
  for target in "${TARGETS[@]}"; do
    _run_cell "${model}" "${target}" || true
  done
done

echo ""
echo "=== Local prod smoke finished $(date -Is) ==="

#!/usr/bin/env bash
# Gate 0: production restart readiness smoke tests.
#
# Usage:
#   bash scripts/smoke_production_restart_gate.sh
#   DEVICE=cuda:0 N_ROUNDS=200 bash scripts/smoke_production_restart_gate.sh

set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

DEVICE="${DEVICE:-cuda:0}"
N_ROUNDS="${N_ROUNDS:-200}"
SMOKE_ROOT="${SMOKE_ROOT:-${ROOT}/outputs/smoke_restart_gate}"

echo "=== Gate 0: production restart readiness ==="
echo "SMOKE_ROOT=${SMOKE_ROOT}  N_ROUNDS=${N_ROUNDS}  DEVICE=${DEVICE}"

pixi run --frozen pytest -q \
  tests/test_nfe_accounting.py \
  tests/test_decaf_kernel_checkpoint.py \
  tests/test_score_tempering_generic_kernel.py

pixi run --frozen python scripts/generate_focused_paper_yamls.py

_run_opes() {
  local target="$1"
  local model="$2"
  local label="$3"
  local out="${SMOKE_ROOT}/${label}"
  rm -rf "${out}"
  mkdir -p "${out}"
  eval "$(pixi run --frozen -e default python scripts/slurm/resolve_focused_cell.py \
    --target "${target}" --model "${model}" --sampler opes_pt --check)"
  local pixi_env="${PIXI_ENV:-default}"
  pixi run --frozen -e "${pixi_env}" python -m tps_cofolding.evaluation.tps.studies.oneopes \
    --yaml "${YAML}" \
    --output "${out}" \
    --n-rounds "${N_ROUNDS}" \
    --device "${DEVICE}" \
    --integrator euler \
    --seed 20260727 \
    --n-walkers 1 \
    --collect-replica0-interval 50 \
    --checkpoint-interval 1000000 \
    --resume never \
    --reshuffle-prob 0.35 \
    --model-id "${model}"
  test -f "${out}/oneopes_summary.json"
  echo "PASS ${label}"
}

_run_opes "1a9u" "boltz2" "boltz2_1a9u_pt"
_run_opes "kinase" "boltz2" "boltz2_kinase_pt_fresh"

if pixi run --frozen -e decaf python -c "from tps_cofolding.evaluation.tps.studies._kernel_build import build_live_decaf_score_tempering_kernel; print('decaf import ok')"; then
  echo "PASS decaf kernel import"
else
  echo "FAIL decaf kernel import" >&2
  exit 1
fi

echo "=== Gate 0 PASSED ==="

#!/usr/bin/env bash
# Quick import checks for focused-paper pixi environments.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"

check_env() {
  local env="$1"
  shift
  echo "=== pixi -e ${env} ==="
  pixi run --frozen -e "${env}" python -c "$*"
}

check_env default "import tps_cofolding; import boltz; print('ok default')"
check_env decaf "import numba, numpy; import tps_cofolding; import tps_cofolding.evaluation.focused_iid; print('ok decaf focused_iid')"
check_env of3p "import opt_einsum; import tps_cofolding; import tps_cofolding.evaluation.focused_iid; print('ok of3p focused_iid')"
# Protenix uses LAYERNORM_TYPE=torch_layernorm (pixi.toml) to avoid JIT CUDA extensions.
check_env protenix "import opt_einsum; import tps_cofolding; import tps_cofolding.evaluation.focused_iid; print('ok protenix focused_iid')"

echo "All focused env preflight checks passed."

#!/usr/bin/env bash
# Build Opes.so against the serial gpu-env PLUMED kernel (default pixi run).
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export TPS_COFOLDING_PLUMED_RUNTIME_PREFIX="${TPS_COFOLDING_PLUMED_RUNTIME_PREFIX:-${ROOT}/.pixi/envs/default}"
exec pixi run -e plumed-build bash "${ROOT}/scripts/build_plumed_opes.sh"

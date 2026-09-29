#!/usr/bin/env bash
# pixi_env.sh — source at the top of SLURM jobs (repo-local caches via env.sh).
#
# Usage:
#   ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
#   source "${ROOT}/scripts/slurm/lib/pixi_env.sh"
#   PIXI="pixi run --frozen -e ${TPS_COFOLDING_PIXI_ENV}"
#   ${PIXI} tps-cofolding study replica-exchange ...

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

# Force repo-local caches on compute nodes (SLURM/user env often sets scratch paths).
export TPS_COFOLDING_REPO_ROOT="${ROOT}"
export TPS_COFOLDING_CACHE_ROOT="${ROOT}/.cache"
export BOLTZ_CACHE="${ROOT}/.cache/boltz"
export XDG_CACHE_HOME="${ROOT}/.cache/xdg"
export TORCH_HOME="${ROOT}/.cache/torch"
export HF_HOME="${ROOT}/.cache/huggingface"
export TRITON_CACHE_DIR="${ROOT}/.cache/triton"
export TORCHINDUCTOR_CACHE_DIR="${ROOT}/.cache/torchinductor"
export TORCH_EXTENSIONS_DIR="${ROOT}/.cache/torch_extensions"
export WANDB_DIR="${ROOT}/.cache/wandb"
export PIXI_HOME="${PIXI_HOME:-${ROOT}/.pixi-home}"
export PIXI_CACHE_DIR="${PIXI_CACHE_DIR:-${ROOT}/.cache/pixi}"
export PATH="${PIXI_HOME}/bin:${PATH}"

TPS_COFOLDING_PIXI_ENV="${TPS_COFOLDING_PIXI_ENV:-default}"

if ! command -v pixi >/dev/null 2>&1; then
    echo "ERROR: pixi not found at ${PIXI_HOME}/bin/pixi." >&2
    echo "Install with: bash scripts/pixi/install_project.sh" >&2
    exit 1
fi

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD="${TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD:-1}"

# Triton compiles its C launcher stubs with gcc and #include <cuda.h>, but the
# pixi envs ship no CUDA headers: any stub not already in a Triton cache fails
# with "cuda.h: No such file or directory". Point gcc at the node's toolkit.
CUDA_HEADER_DIR="${CUDA_HEADER_DIR:-/usr/local/cuda/include}"
if [[ -f "${CUDA_HEADER_DIR}/cuda.h" ]]; then
    case ":${C_INCLUDE_PATH:-}:" in
        *":${CUDA_HEADER_DIR}:"*) ;;
        *) export C_INCLUDE_PATH="${CUDA_HEADER_DIR}${C_INCLUDE_PATH:+:${C_INCLUDE_PATH}}" ;;
    esac
fi

# Compute nodes often lack system libblas; pixi env libs must be on LD_LIBRARY_PATH
# before any ``pixi run`` / numpy import (see ablation_17909238_* libblas failures).
_pixi_prepend_lib() {
    local libdir="${ROOT}/.pixi/envs/$1/lib"
    if [[ -d "${libdir}" ]]; then
        case ":${LD_LIBRARY_PATH:-}:" in
            *":${libdir}:"*) ;;
            *) export LD_LIBRARY_PATH="${libdir}:${LD_LIBRARY_PATH:-}" ;;
        esac
    fi
}
for _pixi_env_name in default of3p plumed-build gpu-light; do
    _pixi_prepend_lib "${_pixi_env_name}"
done
unset -f _pixi_prepend_lib

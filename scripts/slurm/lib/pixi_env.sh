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

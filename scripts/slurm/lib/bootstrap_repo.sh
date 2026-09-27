#!/usr/bin/env bash
# Idempotent SLURM job prologue: repo-local env, submodules, cache checks, doctor.
set -euo pipefail

ROOT="${ROOT:-${SLURM_SUBMIT_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)}}"
cd "${ROOT}"

# shellcheck source=scripts/slurm/lib/pixi_env.sh
source "${ROOT}/scripts/slurm/lib/pixi_env.sh"

echo "bootstrap: ROOT=${ROOT}"
echo "bootstrap: BOLTZ_CACHE=${BOLTZ_CACHE}"
echo "bootstrap: TPS_COFOLDING_PIXI_ENV=${TPS_COFOLDING_PIXI_ENV}"

echo "Initializing required git submodules ..."
if [[ -e "${ROOT}/third_party/boltz/pyproject.toml" ]]; then
    echo "third_party/boltz: OK (symlink or checkout present)"
else
    git -C "${ROOT}" submodule update --init third_party/boltz
fi
if [[ -f "${ROOT}/third_party/plumed2/VERSION.txt" ]]; then
    echo "third_party/plumed2: OK (checkout present)"
else
    git -C "${ROOT}" submodule update --init third_party/plumed2
fi

_boltz_marker() {
    local path="$1"
    if [[ -L "${path}" ]]; then
        path="$(readlink -f "${path}")"
    fi
    echo "${path}"
}

BOLTZ_RESOLVED="$(_boltz_marker "${BOLTZ_CACHE}")"
for marker in ccd.pkl boltz2_conf.ckpt; do
    if [[ ! -f "${BOLTZ_RESOLVED}/${marker}" ]]; then
        echo "ERROR: missing Boltz cache marker: ${BOLTZ_RESOLVED}/${marker}" >&2
        echo "Ensure .cache/boltz is populated or symlinked under the repo." >&2
        exit 1
    fi
done
if [[ ! -d "${BOLTZ_RESOLVED}/mols" ]]; then
    echo "ERROR: missing Boltz mols directory: ${BOLTZ_RESOLVED}/mols" >&2
    exit 1
fi

_cell_py="${ROOT}/.pixi/envs/${TPS_COFOLDING_PIXI_ENV}/bin/python"
if [[ ! -x "${_cell_py}" ]]; then
    echo "Installing pixi env ${TPS_COFOLDING_PIXI_ENV} (interpreter missing on compute node) ..."
    pixi install -e "${TPS_COFOLDING_PIXI_ENV}"
fi

echo "Running doctor (env=${TPS_COFOLDING_PIXI_ENV}) ..."
# Workspace ``doctor`` task is not visible to no-default-feature envs (of3p, decaf, …).
pixi run --frozen -e "${TPS_COFOLDING_PIXI_ENV}" python \
    "${ROOT}/scripts/doctor.py" --backend "${TPS_COFOLDING_PIXI_ENV}"

echo "Verifying tps_cofolding + numpy.linalg in ${TPS_COFOLDING_PIXI_ENV} ..."
pixi run --frozen -e "${TPS_COFOLDING_PIXI_ENV}" python -c \
    "import tps_cofolding; import numpy.linalg  # noqa: F401"

OPES_LIB="${TPS_COFOLDING_PLUMED_OPES_LIB:-${ROOT}/.cache/plumed_modules/Opes.so}"
if [[ ! -f "${OPES_LIB}" ]]; then
    echo "OPES plugin missing at ${OPES_LIB}; building via plumed-build env ..."
    pixi run --frozen -e plumed-build bash "${ROOT}/scripts/build_plumed_opes.sh"
fi

echo "bootstrap complete: $(date)"

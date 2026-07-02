#!/usr/bin/env bash
# One-shot workspace-local setup: pixi binary, GPU env, Boltz submodule, Python extras.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

ENV="${1:-default}"

if [[ ! -x "${PIXI_HOME}/bin/pixi" ]]; then
  echo "Installing pixi into ${PIXI_HOME}/bin ..."
  curl -fsSL https://pixi.sh/install.sh | PIXI_HOME="${PIXI_HOME}" bash
fi

command -v pixi >/dev/null
pixi --version

echo "Initializing required git submodules ..."
git -C "${ROOT}" submodule update --init third_party/boltz third_party/plumed2

echo "Installing pixi environment: ${ENV} ..."
pixi install -e "${ENV}"

echo "Installing Python extras (boltz, analysis, dev) ..."
pixi run -e "${ENV}" install-extras

echo "Running doctor ..."
pixi run -e "${ENV}" doctor

echo "Setup complete. Activate with:"
echo "  source scripts/pixi/env.sh && pixi shell -e ${ENV}"

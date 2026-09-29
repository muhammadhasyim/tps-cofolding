#!/usr/bin/env bash
# Poll nvidia-smi until every 1-minute rolling util average stays >= 75%.
#
# Usage:
#   bash scripts/monitor_gpu_saturation_gate.sh --gpu 0 --duration-sec 600 \
#     --out-dir outputs/profile/confornet_vram/PF0708
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
# shellcheck source=scripts/pixi/env.sh
source "${ROOT}/scripts/pixi/env.sh"

if [[ -x "${ROOT}/.pixi/envs/default/bin/python" ]]; then
  PY="${ROOT}/.pixi/envs/default/bin/python"
else
  PY="python3"
fi

exec "${PY}" "${ROOT}/scripts/monitor_gpu_saturation_gate.py" "$@"

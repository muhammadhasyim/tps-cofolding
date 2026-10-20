#!/usr/bin/env bash
# Merge the Lambda state into a scoped page (boltz or confornet) and keep only its own Lambda cells.
#
#   bash scripts/progress_report/publish_scoped.sh boltz|confornet <build dir>
#
# The build dir is a copy of the caches built with `build_progress_report --page <kind>` (see page_scope.py). Output:
# logs/lambda/page_<kind>.html; publish it with the fes_full/fes_pairs/fes_rungs/fes_cells .json of the build dir.
set -euo pipefail
KIND="$1"
BUILD="$(readlink -f "$2")"
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${ROOT}"
OUT="${ROOT}/logs/lambda/page_${KIND}.html"
export PYTHONPATH="src:."
PY=.pixi/envs/default/bin/python
"${PY}" scripts/lambda/merge_page.py "${BUILD}/cofolding-sampling-progress.html" "${OUT}" | tail -1
"${PY}" -c "
import sys
from pathlib import Path
from scripts.progress_report import page_scope
page_scope.scope_page_file(Path('${OUT}'), '${KIND}')
print('lambda cells scoped to ${KIND}')
"
echo "ready: ${OUT}"
echo "publish with: ${BUILD}/fes_full.json ${BUILD}/fes_pairs.json ${BUILD}/fes_rungs.json ${BUILD}/fes_cells.json"

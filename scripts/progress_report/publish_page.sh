#!/usr/bin/env bash
# Fast progress-page rebuild for an artifact republish (about 2 minutes).
#
# Reuses the convergence, FES and composite results saved by the last full build and rebuilds
# only the cell states, the campaign configuration and the page assembly. Run the full build
# (build_progress_report without the --skip flags) when the analysis inputs change.
#
#   bash scripts/progress_report/publish_page.sh
#
# Output: logs/lambda/page_out.html (the page with the current Lambda state merged in).
# Publishing is a separate step: publish that file with the Artifact tool.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
BUILD=/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor/progress_build
cd "${ROOT}"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"

LOG="${BUILD}/build_fast.log"
date '+fast build starts %F %T %Z' > "${LOG}"
nice -n 10 env OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
  .pixi/envs/default/bin/python -m scripts.progress_report.build_progress_report --out-dir "${BUILD}" \
  --skip-convergence --skip-fes --skip-composite >> "${LOG}" 2>&1
echo "build exit=$?" >> "${LOG}"
grep -q "page checks passed" "${LOG}" || { echo "page checks did not pass; see ${LOG}"; exit 1; }

bash scripts/lambda/merge_page.sh "${BUILD}/cofolding-sampling-progress.html" logs/lambda/page_out.html | tail -1

python3 - <<'PY'
import re, sys
h = open("logs/lambda/page_out.html").read()
size = len(h.encode())
open("/tmp/page_js_check.js", "w").write("\n".join(re.findall(r"<script>(.*?)</script>", h, re.S)))
print(f"page bytes {size}", "OVER 16 MB" if size > 16_000_000 else "under 16 MB")
sys.exit(1 if size > 16_000_000 else 0)
PY
if command -v node >/dev/null; then node --check /tmp/page_js_check.js && echo "script parses (node)"; fi
echo "ready: logs/lambda/page_out.html"
echo "publish with these supporting files (same names, from the build directory): fes_full.json fes_pairs.json fes_rungs.json fes_cells.json"

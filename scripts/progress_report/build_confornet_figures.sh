#!/bin/bash
# Rebuild the ConforNet figures of the paper from the current cells: basin maps of the six transporters, their
# surfaces, the accuracy summary, the structure insets, and the two target pages plus the accuracy figure and basin
# table. Rerun when the network-1 or i.i.d. cells have new rounds.
#   bash scripts/progress_report/build_confornet_figures.sh [paper figures dir]
set -euo pipefail
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${R}"
OUT="${1:-${R}/third_party/boltz-tps-paper/figures}"
PX=/scratch/mh7373/.pixi/bin/pixi
T="PF0708 OCC_13226 TSIB_1728 TM_1701 mdfA ptsG"
"${PX}" run --frozen -e default python -m scripts.progress_report.basin_structures select --targets ${T}
"${PX}" run --frozen -e default python -m scripts.progress_report.basin_fes_by_method --targets ${T}
"${PX}" run --frozen -e default python -m scripts.progress_report.confornet_accuracy
"${PX}" run --frozen -e default python -m scripts.progress_report.render_paper_insets --targets confornet
"${PX}" run --frozen -e default python -m scripts.progress_report.paper_target_panels --out "${OUT}" --preview --only confornet
"${PX}" run --frozen -e default python -m scripts.progress_report.paper_results --build outputs --out "${OUT}" --preview --only cn_accuracy

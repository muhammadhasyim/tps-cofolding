#!/bin/bash
#SBATCH --job-name=paper_refresh
#SBATCH --account=torch_pr_283_chemistry
#SBATCH --partition=cs
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=128G
#SBATCH --time=08:00:00
#SBATCH --output=logs/slurm/paper_refresh_%j.out
#
# Refresh the paper's figures and tables from the newest run data (CPU only), in the order the stages depend on
# one another:
#   basin_structures select -> basin_fes_by_method -> convergence_basins -> convergence_agnostic
#   -> confornet_accuracy -> render_confornet (PyMOL) -> render_paper_insets (PyMOL)
#   -> paper_results -> paper_target_panels
# The previous selection, geometry and per-method surfaces are kept under outputs/analysis/_prev_<stamp>, and the
# basin count and population of every target before and after are printed at the end of the select stage, since the
# structure insets and arrows are tied to the basin numbering.
#
#   sbatch scripts/slurm/run_paper_refresh.slurm
#
# Env: BUILD (progress build directory, for paper_results), PAPER (paper figures directory), SET (run-set key, af3).

set -euo pipefail
ROOT="${SLURM_SUBMIT_DIR:-$(pwd)}"
cd "${ROOT}"
export PATH="/scratch/mh7373/.pixi/bin:${PATH}"
export CUDA_VISIBLE_DEVICES=
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4
SET="${SET:-af3}"
BUILD="${BUILD:-/scratch/mh7373/tps-cofolding/logs/local/slurm_monitor/progress_build}"
PAPER="${PAPER:-${ROOT}/third_party/boltz-tps-paper/figures}"
STAMP="$(date +%Y%m%d_%H%M)"
A=outputs/analysis
PY="${ROOT}/.pixi/envs/default/bin/python"
[ -x "${PY}" ] || PY=/scratch/mh7373/tps-cofolding/.pixi/envs/default/bin/python
export PYTHONPATH="${ROOT}/src:${ROOT}"
mod() { m="$1"; shift; "${PY}" -m "scripts.progress_report.${m}" "$@"; }

mkdir -p "${A}/_prev_${STAMP}"
for f in basin_structures/selection.json basin_structures/geometry.json; do
  [ -f "${A}/${f}" ] && cp -f "${A}/${f}" "${A}/_prev_${STAMP}/$(basename "${f}")"
done
for d in basin_fes confornet_accuracy convergence_basins convergence_agnostic; do
  # the trees can be alias symlinks (the worktree's outputs moved into the main checkout, 18 Oct 2026):
  # copy what they point to, not the link, or the "backup" follows the files this job overwrites
  [ -d "${A}/${d}" ] && cp -a "$(readlink -f "${A}/${d}")" "${A}/_prev_${STAMP}/${d}"
done

echo "== select $(date +%T)"
mod basin_structures select --work "${A}/basin_structures" --set "${SET}"
# a full select keeps the Boltz-2 and ConforNet targets only; the p38 maps (Figure 2, convergence_agnostic) are
# merged in by a targeted select
mod basin_structures select --work "${A}/basin_structures" --set "${SET}" --targets p38_gg5 p38_sb2_gg5 p38_apo
"${PY}" - <<EOF
import json
old = json.load(open("${A}/_prev_${STAMP}/selection.json"))
new = json.load(open("${A}/basin_structures/selection.json"))
def summ(d):
    out = {}
    for t, v in (d.get("targets", d) if isinstance(d, dict) else {}).items():
        b = v.get("basins", []) if isinstance(v, dict) else []
        out[t] = [round(x.get("pop", x.get("population", float("nan"))), 3) for x in b]
    return out
o, n = summ(old), summ(new)
print("basin populations per target, before -> after")
for t in sorted(set(o) | set(n)):
    flag = "" if len(o.get(t, [])) == len(n.get(t, [])) else "   <-- basin count changed"
    print(f"  {t:14s} {o.get(t)} -> {n.get(t)}{flag}")
EOF
echo "== basin_fes_by_method $(date +%T)"
mod basin_fes_by_method
echo "== convergence_basins $(date +%T)"
mod convergence_basins --set "${SET}"
echo "== convergence_agnostic $(date +%T)"
mod convergence_agnostic
echo "== confornet_accuracy $(date +%T)"
mod confornet_accuracy
echo "== render_confornet $(date +%T)"
mod render_confornet
echo "== render_paper_insets $(date +%T)"
mod render_paper_insets
echo "== paper_results $(date +%T)"
mod paper_results --build "${BUILD}" --out "${PAPER}"
echo "== paper_target_panels $(date +%T)"
mod paper_target_panels --out "${PAPER}"
echo "== done $(date +%T)"

#!/usr/bin/env bash
# Submit official TM_0287v2 two-state jobs.
# smoke: one H200 diversity seed + small OF3p baseline.
# memsave: L40S sequential k=1 Pairformer (same coord MSE).
# paper: 20-seed array, only after a smoke FES occupies both 2 Å boxes.
# Batches must exist first (MODE=batches).
set -euo pipefail

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="${ROOT:-$(cd "${_SCRIPT_DIR}/.." && pwd)}"
WT="${WT:-${ROOT}}"
mkdir -p "${WT}/logs/slurm"
cd "${WT}"

require_two_state_smoke() {
  local summary="${1:-${WT}/outputs/tm0287v2_official/eval/diversity_fes/rmsd_summary.json}"
  if [[ "${FORCE_PAPER:-0}" == "1" ]]; then
    echo "FORCE_PAPER=1: skipping two-state smoke gate"
    return 0
  fi
  if [[ ! -f "${summary}" ]]; then
    echo "ERROR: no smoke FES summary at ${summary}; run smoke then MODE=eval first" >&2
    exit 2
  fi
  "${ROOT}/.pixi/envs/default/bin/python" -c "
import json, sys
sys.path.insert(0, '${ROOT}/scripts')
from plot_tm0287v2_official_fes import require_both_boxes
require_both_boxes(json.loads(open('${summary}', encoding='utf-8').read()))
"
}

SCALE="${1:-smoke}"
case "${SCALE}" in
  smoke)
    sbatch --export=ALL,MODE=diversity,NUM_RUNS=1,SEED=0 \
      "${WT}/scripts/slurm/run_tm0287v2_diversity.slurm"
    sbatch --export=ALL,MODE=baseline,NUM_SEEDS=2,NUM_SAMPLES=5 \
      "${WT}/scripts/slurm/run_tm0287v2_baseline.slurm"
    ;;
  memsave)
    sbatch --export=ALL,MODE=diversity,MEM_SAVE=1,SEED=0 \
      "${WT}/scripts/slurm/run_tm0287v2_diversity_memsave.slurm"
    ;;
  paper)
    require_two_state_smoke
    # 20 diversity seeds (800 samples) + 20×5 baseline (100 samples).
    sbatch --array=0-19 --export=ALL,MODE=diversity \
      "${WT}/scripts/slurm/run_tm0287v2_diversity.slurm"
    sbatch --export=ALL,MODE=baseline,NUM_SEEDS=20,NUM_SAMPLES=5 \
      "${WT}/scripts/slurm/run_tm0287v2_baseline.slurm"
    ;;
  *)
    echo "usage: $0 smoke|memsave|paper" >&2
    exit 2
    ;;
esac

#!/usr/bin/env bash
# Monitor production Stage-B showcase cells: SLURM queue + ESS gates + FES QC.
#
# Usage (from repo root):
#   bash scripts/monitor_showcase_stage_b.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
mkdir -p outputs/analysis/fes_qc/showcase logs

echo "=== SLURM showcase jobs ==="
squeue -u "${USER}" -o '%.18i %.12P %.45j %.2t %.10M %R' \
  | rg -e 'fp_showcase|sb_|JOBID|NAME' || true

echo ""
echo "=== Local orchestrator ==="
if pgrep -f 'scripts/run_showcase_local.sh' >/dev/null 2>&1; then
  echo "run_showcase_local.sh: RUNNING"
  tail -n 5 logs/showcase_local.log 2>/dev/null || true
else
  echo "run_showcase_local.sh: not running"
fi

echo ""
echo "=== Stage gates (ESS/n >= 0.2) ==="
CELLS=(
  outputs/focused_paper_stage_b/boltz2/chignolin/opes_pt
  outputs/focused_paper_stage_b/boltz2/cryptic/opes_pt
  outputs/focused_paper_stage_b/boltz2/1a9u/opes_pt
  outputs/focused_paper_stage_b/confornet_phi/chignolin/opes_pt
  outputs/focused_paper_stage_b/confornet_phi/cryptic/opes_pt
  outputs/focused_paper_stage_b/confornet_phi/1a9u/opes_pt
  outputs/focused_paper_stage_b/decaf/chignolin/opes_pt
  outputs/focused_paper_stage_b/decaf/cryptic/opes_pt
  outputs/focused_paper_stage_b/decaf/1a9u/opes_pt
  outputs/showcase_stage_b/boltz2/kinase
  outputs/showcase_stage_b/boltz2/mek1
  outputs/showcase_stage_b/decaf/kinase
  outputs/showcase_stage_b/decaf/mek1
  outputs/showcase_stage_b/confornet_phi/kinase
  outputs/showcase_stage_b/confornet_phi/mek1
)

for cell in "${CELLS[@]}"; do
  if [[ ! -d "${cell}/checkpoints" ]]; then
    echo "  SKIP (no checkpoints) ${cell}"
    continue
  fi
  if ! ls "${cell}/checkpoints"/step_*/all_replicas_cv_dump.json >/dev/null 2>&1; then
    echo "  SKIP (no cv dump) ${cell}"
    continue
  fi
  echo "--- ${cell} ---"
  pixi run --frozen python scripts/check_oneopes_stage_gates.py \
    --run-dir "${cell}" --ess-min 0.2 2>/dev/null | rg -e 'run=|OVERALL|FAIL|PASS' || true
done

echo ""
echo "=== Reassess showcase cells + FES structure report ==="
pixi run --frozen python - <<'PY' || true
import json, sys
from pathlib import Path
sys.path.insert(0, "scripts")
import audit_perturbation_matrix as ap

want_targets = {"kinase", "cryptic", "chignolin", "mek1", "1a9u"}
want_models = {"boltz2", "decaf", "confornet_phi"}
cells = []
for p in Path("outputs/focused_paper_stage_b").glob("*/*/opes_pt"):
    model, target = p.parts[-3], p.parts[-2]
    if model in want_models and target in want_targets and (p / "checkpoints").is_dir():
        cells.append(p)
for p in Path("outputs/showcase_stage_b").glob("*/*"):
    model, target = p.parts[-2], p.parts[-1]
    if model in want_models and target in want_targets and (p / "checkpoints").is_dir():
        cells.append(p)
for p in Path("outputs/showcase_local").glob("*/*/opes_pt"):
    model, target = p.parts[-3], p.parts[-2]
    if model in want_models and target in want_targets and (p / "checkpoints").is_dir():
        cells.append(p)

plot_dir = Path("outputs/analysis/fes_qc/showcase")
plot_dir.mkdir(parents=True, exist_ok=True)
out = []
for c in sorted(cells):
    print(f"assessing {c}")
    try:
        m = ap.assess_cell(c, plot_dir=plot_dir)
        m["run_dir"] = str(c)
        out.append(m)
        print(
            f"  tier={m.get('diversity_tier')} ess/n={m.get('ess_over_n_pooled')} "
            f"step={m.get('latest_step')}"
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  FAIL {exc}")
inv_path = plot_dir / "showcase_inventory.json"
inv_path.write_text(json.dumps({"cells": out, "n_cells": len(out)}, indent=2) + "\n")
print(f"wrote {inv_path} ({len(out)} cells)")
PY

if [[ -f outputs/analysis/fes_qc/showcase/showcase_inventory.json ]]; then
  pixi run --frozen python scripts/fes_structure_report.py \
    --inventory outputs/analysis/fes_qc/showcase/showcase_inventory.json \
    --out-json outputs/analysis/fes_qc/showcase/fes_structure_summary.json \
    --out-csv outputs/analysis/fes_qc/showcase/fes_structure_summary.csv \
    --plot-dir outputs/analysis/fes_qc/showcase \
    --gallery outputs/analysis/fes_qc/showcase/fes_structure_gallery.png \
    --fes-grid dump \
    2>&1 | tail -n 30 || true
  pixi run --frozen python scripts/fes_sample_diagnostic.py \
    --inventory outputs/analysis/fes_qc/showcase/showcase_inventory.json \
    --plot-dir outputs/analysis/fes_qc/showcase \
    --gallery outputs/analysis/fes_qc/showcase/fes_sample_diagnostic_gallery.png \
    --out-json outputs/analysis/fes_qc/showcase/fes_sample_diagnostic_summary.json \
    2>&1 | tail -n 20 || true
fi

echo ""
echo "Done. Plots under outputs/analysis/fes_qc/showcase/"

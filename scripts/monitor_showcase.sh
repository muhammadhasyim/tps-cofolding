#!/usr/bin/env bash
# Monitor aggressive prod-track showcase cells: kernel-STATE FES primary QC.
#
# Usage (from repo root):
#   bash scripts/monitor_showcase.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"
PLOT_DIR="outputs/analysis/fes_qc/showcase_prod"
mkdir -p "${PLOT_DIR}" logs

declare -A PROD_YAML=(
  [chignolin]="data/campaigns/studies/oneopes_chignolin_score_tempering_prod.yaml"
  [cryptic]="data/campaigns/studies/oneopes_cryptic_score_tempering_prod.yaml"
  [1a9u]="data/campaigns/studies/oneopes_mdd_1a9u_score_tempering_prod.yaml"
  [kinase]="data/campaigns/studies/oneopes_kinase_dfg_score_tempering_prod.yaml"
  [mek1]="data/campaigns/studies/oneopes_mek1_fzc_score_tempering_prod.yaml"
)

echo "=== SLURM showcase prod jobs ==="
squeue -u "${USER}" -o '%.18i %.12P %.45j %.2t %.10M %R' \
  | rg -e 'sp_|JOBID|NAME' || true

echo ""
echo "=== Kernel-STATE 4-panel QC (primary) ==="
CELLS=()
while IFS= read -r -d '' p; do
  CELLS+=("$p")
done < <(find outputs/showcase_prod -type d -path '*/opes_pt/checkpoints' -print0 2>/dev/null || true)

# Also include the boltz2/chignolin prod_cuda1 tree if symlinked or present.
if [[ -d outputs/oneopes/chignolin_score_tempering_prod_cuda1/checkpoints ]]; then
  CELLS+=("outputs/oneopes/chignolin_score_tempering_prod_cuda1")
fi

# Deduplicate
mapfile -t CELLS < <(printf '%s\n' "${CELLS[@]}" | sed 's|/checkpoints$||' | sort -u)

for cell in "${CELLS[@]}"; do
  if [[ ! -d "${cell}/checkpoints" ]]; then
    echo "  SKIP (no checkpoints) ${cell}"
    continue
  fi
  # Infer model/target from path
  model=""; target=""
  if [[ "${cell}" == *"/showcase_prod/"* ]]; then
    model="$(echo "${cell}" | sed -E 's|.*/showcase_prod/([^/]+)/.*|\1|')"
    target="$(echo "${cell}" | sed -E 's|.*/showcase_prod/[^/]+/([^/]+)/.*|\1|')"
  elif [[ "${cell}" == *"chignolin_score_tempering_prod_cuda1"* ]]; then
    model="boltz2"; target="chignolin"
  fi
  yaml="${PROD_YAML[${target}]:-}"
  if [[ -z "${yaml}" || ! -f "${yaml}" ]]; then
    echo "  SKIP (no yaml) ${cell}"
    continue
  fi
  out_dir="${PLOT_DIR}/${model}/${target}/kernel_state"
  mkdir -p "${out_dir}"
  echo "--- ${model}/${target} ---"
  if pixi run --frozen python scripts/eval_oneopes_model_cv_fes.py \
      --checkpoint-dir "${cell}/checkpoints" \
      --campaign-yaml "${yaml}" \
      --output-dir "${out_dir}" \
      2>&1 | tee /tmp/monitor_showcase_${model}_${target}.log | rg -e 'wrote|warning|ERROR|n_kernels' || true; then
    # Promote latest 4panel to a stable name
    four="$(ls -1t "${out_dir}"/*_4panel.png 2>/dev/null | head -1 || true)"
    if [[ -n "${four}" ]]; then
      cp -f "${four}" "${out_dir}/fes_state_latest_4panel.png"
      echo "  promoted ${four} -> fes_state_latest_4panel.png"
    fi
  else
    echo "  FAIL kernel-state QC for ${model}/${target}"
  fi
done

echo ""
echo "=== Build kernel-STATE gallery ==="
pixi run --frozen python - <<'PY'
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

root = Path("outputs/analysis/fes_qc/showcase_prod")
panels = sorted(root.glob("*/*/kernel_state/fes_state_latest_4panel.png"))
prefer = [
    ("boltz2", "chignolin"),
    ("confornet_phi", "chignolin"),
    ("boltz2", "cryptic"),
    ("boltz2", "kinase"),
]
by_key = {}
for p in panels:
    model, target = p.parts[-4], p.parts[-3]
    by_key[(model, target)] = p
ordered = [by_key[k] for k in prefer if k in by_key]
for p in panels:
    if p not in ordered:
        ordered.append(p)
ordered = ordered[:4]
if not ordered:
    print("no 4panel plots yet")
else:
    fig, axes = plt.subplots(2, 2, figsize=(12, 10), constrained_layout=True)
    for ax, path in zip(axes.ravel(), ordered):
        ax.imshow(plt.imread(path))
        ax.axis("off")
        model, target = path.parts[-4], path.parts[-3]
        ax.set_title(f"{model}/{target}", fontsize=10)
    for ax in axes.ravel()[len(ordered):]:
        ax.axis("off")
    out = root / "fes_kernel_state_gallery.png"
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"gallery: {out}")
PY

echo ""
echo "=== Sample diagnostic (secondary) ==="
# Build a lightweight inventory for sample diagnostics from showcase_prod
pixi run --frozen python - <<'PY' || true
import json, re
from pathlib import Path
step_re = re.compile(r"step_0*(\d+)")
cells = []
for ck in Path("outputs/showcase_prod").glob("*/*/opes_pt/checkpoints"):
    model, target = ck.parts[-4], ck.parts[-3]
    dumps = sorted(
        [p for p in ck.glob("step_*/all_replicas_cv_dump.json")],
        key=lambda p: int(step_re.search(p.parent.name).group(1)),
    )
    if not dumps:
        continue
    step = int(step_re.search(dumps[-1].parent.name).group(1))
    cells.append({
        "model": model,
        "target": target,
        "run_dir": str(ck.parent),
        "has_cv_dump": True,
        "dump_step": step,
    })
# Also include prod_cuda1 if present
p = Path("outputs/oneopes/chignolin_score_tempering_prod_cuda1/checkpoints")
if p.is_dir():
    dumps = sorted(p.glob("step_*/all_replicas_cv_dump.json"),
                   key=lambda q: int(step_re.search(q.parent.name).group(1)))
    if dumps:
        cells.append({
            "model": "boltz2",
            "target": "chignolin",
            "run_dir": str(p.parent),
            "has_cv_dump": True,
            "dump_step": int(step_re.search(dumps[-1].parent.name).group(1)),
        })
inv = Path("outputs/analysis/fes_qc/showcase_prod/showcase_prod_inventory.json")
inv.write_text(json.dumps({"cells": cells, "n_cells": len(cells)}, indent=2) + "\n")
print(f"wrote {inv} ({len(cells)} cells)")
PY

if [[ -f outputs/analysis/fes_qc/showcase_prod/showcase_prod_inventory.json ]]; then
  pixi run --frozen python scripts/fes_sample_diagnostic.py \
    --inventory outputs/analysis/fes_qc/showcase_prod/showcase_prod_inventory.json \
    --plot-dir outputs/analysis/fes_qc/showcase_prod \
    --gallery outputs/analysis/fes_qc/showcase_prod/fes_sample_diagnostic_gallery.png \
    --out-json outputs/analysis/fes_qc/showcase_prod/fes_sample_diagnostic_summary.json \
    2>&1 | tail -n 20 || true

  # Tertiary: sample-reweight structure report (demoted; keep for ESS/basins)
  pixi run --frozen python scripts/fes_structure_report.py \
    --inventory outputs/analysis/fes_qc/showcase_prod/showcase_prod_inventory.json \
    --out-json outputs/analysis/fes_qc/showcase_prod/fes_structure_summary.json \
    --out-csv outputs/analysis/fes_qc/showcase_prod/fes_structure_summary.csv \
    --plot-dir outputs/analysis/fes_qc/showcase_prod \
    --gallery outputs/analysis/fes_qc/showcase_prod/fes_structure_gallery.png \
    --fes-grid dump \
    2>&1 | tail -n 20 || true
fi

echo ""
echo "Done. Primary gallery: ${PLOT_DIR}/fes_kernel_state_gallery.png"

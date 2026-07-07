#!/usr/bin/env bash
# Launch 60k-step TPS+OPES for MEK1/FZC (MAP2K1 + FZC, 7XLP).
#   cuda:0 — OPES_METAD  (reproduce converged blog-style landscape)
#   cuda:1 — OPES_EXPLORE (aggressive basin scouting)
#
# Prereq: pixi run python scripts/prep_hero_mek1_fzc_7xlp.py
# Native X1* must be holo-deposited (mdd_holo*), not collapsed inventory_ref_coords.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${ROOT}"

NATIVE_NPZ="cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz"
if [[ ! -e "${NATIVE_NPZ}" ]]; then
  echo "ERROR: missing native cache ${NATIVE_NPZ}; run scripts/prep_hero_mek1_fzc_7xlp.py first" >&2
  exit 1
fi
pixi run python - <<'PY' || {
import sys
from pathlib import Path
import numpy as np
from tps_cofolding.training.bm_target_pdb import load_x1_cache

path = Path("cache/bm_targets/hero/mek1_fzc_7xlp_native_x1.npz")
_, _, _, meta = load_x1_cache(path)
src = str(meta.get("x1_source", ""))
if src.startswith("boltz_predict") or src == "boltz_prep_structure":
    print(
        f"ERROR: {path} x1_source={src!r} looks like collapsed Boltz prep; "
        "rebuild with scripts/prep_hero_mek1_fzc_7xlp.py (7XLP holo overlay).",
        file=sys.stderr,
    )
    sys.exit(1)
if not (src.startswith("mdd_holo") or src.startswith("mdd")):
    print(f"WARN: unexpected x1_source={src!r} on {path}", file=sys.stderr)
x1, _, _, _ = load_x1_cache(path)
coords = x1.detach().cpu().numpy()
if coords.ndim == 3:
    coords = coords[0]
# Quick collapsed-native guard: Cα Rg should be >> 2 Å for MEK1.
from tps_cofolding.backends.boltz.cache_topology import load_cache_topology_bundle
from tps_cofolding.backends.boltz.cv_pose import build_pose_cv_indexer

ctb = load_cache_topology_bundle(
    target_name="mek1_fzc_7xlp",
    yaml_path=Path("data/boltz_yamls/hero/mek1_fzc_7xlp.yaml"),
    boltz_prep_dir=Path("cache/boltz_prep/hero"),
)
idx = build_pose_cv_indexer(coords, all_atom_topology=ctb.all_atom_topology)
ca = coords[idx.protein_ca_idx]
rg = float(np.sqrt(np.mean(np.sum((ca - ca.mean(axis=0)) ** 2, axis=1))))
if rg < 8.0:
    print(f"ERROR: native protein Cα Rg={rg:.1f} Å < 8 Å (collapsed native)", file=sys.stderr)
    sys.exit(1)
print(f"Native preflight OK: x1_source={src!r} Cα Rg={rg:.1f} Å pocket_heavy={idx.pocket_heavy_idx.size}")
PY
  echo "ERROR: native cache preflight failed" >&2
  exit 1
}

mkdir -p logs/hero .mplconfig
export MPLCONFIGDIR="${ROOT}/.mplconfig"
export BOLTZ_CACHE="${BOLTZ_CACHE:-/scratch/mh7373/.boltz}"

COMMON=(
  --target mek1_fzc_7xlp
  --boltz-yaml data/boltz_yamls/hero/mek1_fzc_7xlp.yaml
  --native-cache-dir cache/bm_targets/hero
  --cache /scratch/mh7373/.boltz
  --n-mc-steps 60000
  --cv-x ligand_rmsd
  --cv-y ligand_pocket_dist
  --min-kernels 1
  --fes-plot-interval 100
  -v
)

nohup pixi run python scripts/eval_mdd_tps_fes.py \
  --yaml data/campaigns/eval/hero_mek1_fzc_opes_metad.yaml \
  "${COMMON[@]}" \
  --device cuda:0 \
  --output outputs/hero/mek1_fzc_7xlp/opes_metad_60k \
  >> logs/hero/mek1_fzc_opes_metad_60k.log 2>&1 &
echo "METAD PID=$! (cuda:0)"

nohup pixi run python scripts/eval_mdd_tps_fes.py \
  --yaml data/campaigns/eval/hero_mek1_fzc_opes_explore.yaml \
  "${COMMON[@]}" \
  --reshuffle-prob 0.5 \
  --device cuda:1 \
  --output outputs/hero/mek1_fzc_7xlp/opes_explore_60k \
  >> logs/hero/mek1_fzc_opes_explore_60k.log 2>&1 &
echo "EXPLORE PID=$! (cuda:1)"

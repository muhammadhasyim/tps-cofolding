#!/usr/bin/env python3
"""Write heavy-atom MEK1/FZC native X1 matching Boltz topo (for score tempering)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
NATIVE_DIR = REPO_ROOT / "cache/bm_targets/hero"
STRUCT_CANDIDATES = [
    REPO_ROOT
    / "cache/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz",
    REPO_ROOT / "cache/boltz_prep/hero/mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz",
]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    from tps_cofolding.io.boltz_npz_export import coords_frame_from_npz, load_topo
    from tps_cofolding.data.native_targets.bm_target_pdb import save_x1_cache

    struct_path = next((p for p in STRUCT_CANDIDATES if p.is_file()), None)
    if struct_path is None:
        print(
            "ERROR: missing MEK1 Boltz structure; run scripts/prep_hero_mek1_fzc_7xlp.py",
            file=sys.stderr,
        )
        return 1

    out_path = NATIVE_DIR / "mek1_fzc_7xlp_native_x1.npz"
    bound_heavy = NATIVE_DIR / "mek1_fzc_7xlp_bound_heavy_native_x1.npz"
    if out_path.is_file() and bound_heavy.is_file() and not args.force:
        # Rebuild if existing cache is all-atom (does not match heavy topo).
        from tps_cofolding.data.native_targets.bm_target_pdb import load_x1_cache

        x1_old, _, _, _ = load_x1_cache(out_path)
        _, n_struct = load_topo(struct_path)
        if int(x1_old.shape[-2]) == int(n_struct):
            print(f"Heavy native already matches topo ({n_struct} atoms): {out_path}")
            return 0

    _, n_struct = load_topo(struct_path)
    data = np.load(struct_path)
    coords = np.asarray(
        coords_frame_from_npz(data, frame_idx=0, n_struct=n_struct),
        dtype=np.float64,
    )
    x1 = torch.from_numpy(coords).float().unsqueeze(0)
    atom_mask = torch.ones(1, coords.shape[0], dtype=torch.float32)
    NATIVE_DIR.mkdir(parents=True, exist_ok=True)
    save_x1_cache(
        x1,
        atom_mask,
        out_path,
        x1_source="boltz_structure_npz_heavy",
        target_name="mek1_fzc_7xlp",
    )
    save_x1_cache(
        x1,
        atom_mask,
        bound_heavy,
        x1_source="boltz_structure_npz_heavy",
        target_name="mek1_fzc_7xlp_bound_heavy",
    )
    print(f"Wrote heavy MEK1 natives ({coords.shape[0]} atoms) -> {out_path}")
    print(f"  and {bound_heavy}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

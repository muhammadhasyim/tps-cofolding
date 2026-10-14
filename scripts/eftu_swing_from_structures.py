#!/usr/bin/env python
"""EF-Tu domain swing on every saved cryptic structure: rmsd_to_gtp_form / rmsd_to_gdp_form, per cell.

Computed with the sampler's own CV code on the all-walker structure dumps (every 250 rounds), so cells that
resume without these CVs, and the archived barrier-250 runs, can be read on the same axis. Untempered rung only.

    pixi run python scripts/eftu_swing_from_structures.py [--out outputs/analysis/basin_structures/eftu_swing.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

ROOTS = {"set 3": "outputs/ablation_5x11_af3", "barrier 250 (archived)": "outputs/ablation_5x11_af3_barrier250"}
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
N_LIVE = 3136
#: Å, on the 0-38 Å scale of these CVs: the GDP-form basin reads 1.6-6.7, the GTP-form basin 2.3-17.
GDP_CUT = 10.0
GTP_CUT = 10.0


def cv_function():
    from tps_cofolding.evaluation.tps.studies._kernel_build import (
        _load_reference_states, _pad_reference_state, _reference_state_selection_specs, _selection_masks_from_atom_keys,
    )
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.bias.cv_registry import make_gpu_cv_fn_from_specs
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable
    import yaml

    cfg = yaml.safe_load((REPO / "data/campaigns/studies/cryptic_swing/oneopes_cryptic_swing_opes_metad.yaml").read_text())
    names = ["rmsd_to_gtp_form", "rmsd_to_gdp_form"]
    table = LiveAtomTable.from_boltz_structure(load_topo(REPO / "cache/boltz_prep/pilot/boltz_prep_eftu_cryptic/processed/structures/eftu_cryptic.npz")[0])
    keys = [(str(table.chain[i]), int(table.resseq[i]), str(table.atom_name[i])) for i in range(table.n_live)]
    keys += [("", 0, "")] * (N_LIVE - len(keys))
    refs, _ = _load_reference_states(cfg, names)
    refs = {s: _pad_reference_state(r, m, N_LIVE, state=s) for s, (r, m) in refs.items()}
    sels = {s: _selection_masks_from_atom_keys(sp, keys, N_LIVE, state=s) for s, sp in _reference_state_selection_specs(cfg, names).items()}
    fn, _, _ = make_gpu_cv_fn_from_specs(names, reference_states=refs, reference_state_selections=sels, scale_distance_to_nm=True)
    return fn


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/analysis/basin_structures/eftu_swing.json")
    args = ap.parse_args()
    fn = cv_function()
    out = {"gdp_cut": GDP_CUT, "gtp_cut": GTP_CUT, "cells": {}}
    print(f"{'cell':44s} {'structures':>10s} {'GTP form':>9s} {'GDP form':>9s} {'between':>8s} | GDP-form share by checkpoint")
    for tag, root in ROOTS.items():
        for m in METHODS:
            cell = REPO / root / "cryptic" / m
            dirs = [d for d in sorted(cell.glob("checkpoints/step_*/structures")) if re.fullmatch(r"step_\d+", d.parent.name) and (d / "all_walkers.npz").is_file()]
            if not dirs:
                continue
            per, allv = [], []
            for d in dirs:
                z = np.load(d / "all_walkers.npz")
                keep = z["replica_idx"] == 0
                x = np.zeros((int(keep.sum()), N_LIVE, 3))
                c = z["coords"][keep]
                x[:, : min(c.shape[1], N_LIVE)] = c[:, :N_LIVE]
                with torch.no_grad():
                    v = fn(torch.as_tensor(x, dtype=torch.float64)).numpy() * 10.0
                v = v.reshape(-1, 2)
                allv.append(v)
                per.append((int(d.parent.name.split("_")[1]), float((v[:, 1] < GDP_CUT).mean()), len(v)))
            v = np.concatenate(allv)
            gtp, gdp = v[:, 0] < GTP_CUT, v[:, 1] < GDP_CUT
            key = f"{m} ({tag})"
            out["cells"][key] = {"n": len(v), "gtp": float(gtp.mean()), "gdp": float(gdp.mean()), "between": float((~gtp & ~gdp).mean()),
                                 "by_checkpoint": per, "gdp_min": float(v[:, 1].min()), "values": v.round(2).tolist()}
            print(f"{key:44s} {len(v):10d} {100 * gtp.mean():8.1f}% {100 * gdp.mean():8.2f}% {100 * (~gtp & ~gdp).mean():7.1f}% | "
                  + " ".join(f"r{r}:{100 * s:.1f}%" for r, s, _ in per))
    args.out.write_text(json.dumps(out))
    print("wrote", args.out)


if __name__ == "__main__":
    main()

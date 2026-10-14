#!/usr/bin/env python
"""Add the EF-Tu domain-swing CVs (rmsd_to_gtp_form / rmsd_to_gdp_form) as dump-only CVs to a cryptic campaign file.

The swing CVs are not biased and not plotted by default; they ride along in the CV dump so the plain cryptic cells
(RMSD to apo, Rg) can also be read on the swing axis. A cell that already has checkpoints can be resumed with the
added columns: the checkpoint's stored CV columns are matched by name on resume and the earlier rounds read NaN
(``align_run_state_cv_columns``), so the swing values exist from the resume on.

    python scripts/add_cryptic_swing_dump_cvs.py data/campaigns/studies/ablation_5x11/oneopes_cryptic_opes_explore.yaml \
        --out /tmp/oneopes_cryptic_opes_explore_swing.yaml            # a copy; without --out the file is rewritten in place

Idempotent. Reference states and grid match the committed cryptic/opes_metad block of 85040da (0-4 nm, 32 bins, sigma 0.1).
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
SWING = ["rmsd_to_gtp_form", "rmsd_to_gdp_form"]
GRID = (0.0, 4.0)
N_BINS, SIGMA = 32, 0.1


def states() -> dict:
    dom = json.loads((REPO / "cache/bm_targets/pilot/cryptic_domain_swing.json").read_text())
    common = {"align_residues": dom["align"], "measure_residues": dom["measure"], "atoms": "CA"}
    return {
        "gtp_form": {"native_x1_npz": "cache/bm_targets/pilot/cryptic_apo_native_x1.npz", **common},
        "gdp_form": {"native_x1_npz": "cache/bm_targets/pilot/cryptic_gdp_form_native_x1.npz", **common},
    }


def add_swing(doc: dict) -> bool:
    """Add the swing dump CVs to ``doc`` in place; False when it already has them."""
    study = doc["study"]
    fes = study["fes"]
    dump = list(fes["dump_cvs"])
    if all(c in dump for c in SWING):
        return False
    study.setdefault("reference_states", {}).update({k: v for k, v in states().items() if k not in study["reference_states"]})
    for c in SWING:
        if c in dump:
            continue
        dump.append(c)
        fes["dump_grid_min"].append(GRID[0])
        fes["dump_grid_max"].append(GRID[1])
        fes["dump_n_bins"].append(N_BINS)
        fes["dump_sigma"].append(SIGMA)
    fes["dump_cvs"] = dump
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("yaml_file", type=Path)
    ap.add_argument("--out", type=Path, default=None, help="write here instead of rewriting the input")
    args = ap.parse_args()
    text = args.yaml_file.read_text()
    doc = yaml.safe_load(text)
    if not add_swing(doc):
        print(f"{args.yaml_file}: already has the swing dump CVs")
        if args.out is None:
            return
    header = "".join(line + "\n" for line in text.splitlines() if line.startswith("#"))
    out = args.out or args.yaml_file
    out.write_text(header + "# EF-Tu domain swing (rmsd_to_gtp_form / rmsd_to_gdp_form) added as dump-only CVs by scripts/add_cryptic_swing_dump_cvs.py\n"
                   + yaml.safe_dump(doc, sort_keys=False))
    print(f"wrote {out}: dump_cvs {doc['study']['fes']['dump_cvs']}")


if __name__ == "__main__":
    main()

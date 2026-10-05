#!/usr/bin/env python
"""The two ATP-site shapes of ligand-free p38α: which residues differ, and a PyMOL image of the two.

Splits the saved structures of a ligand-free run by ``rmsd_to_atp_holo`` (recomputed here on the same
selections as the campaign) and compares the two groups in the ATP-site superposition frame.

    pixi run python scripts/apo_atp_states.py outputs/twosite_wrap/p38_apo/iid --out outputs/analysis/twosite
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.generate_twosite_campaigns import APO_STATES  # noqa: E402

SPLIT = 1.5  # Å
BB = {"N", "CA", "C", "O"}


def kabsch(x, y):
    xc, yc = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt, xc, yc


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", type=Path)
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis/twosite"))
    args = ap.parse_args()
    import gemmi

    dirs = [d for d in sorted(glob.glob(str(args.cell / "checkpoints/step_*/structures"))) if re.fullmatch(r"step_\d+", Path(d).parent.name)]
    st = gemmi.read_structure(sorted(glob.glob(dirs[0] + "/r000_w*.cif"))[0])
    atoms = [(res.name, res.seqid.num, a.name) for ch in st[0] for res in ch for a in res]
    x = np.concatenate([(lambda z: z["coords"][z["replica_idx"] == 0][:, : len(atoms)])(np.load(d + "/all_walkers.npz")) for d in dirs]).astype(float)
    resnum = np.array([a[1] for a in atoms])
    name = np.array([a[2] for a in atoms])
    spec = APO_STATES["atp_holo"]
    ref = np.load(REPO / spec["native_x1_npz"])["x1"][0].astype(float)
    align = np.zeros(len(atoms), bool)
    for lo, hi in spec["align_residues"]:
        align |= (resnum >= lo) & (resnum <= hi)
    site = np.isin(resnum, [r[0] for r in spec["measure_residues"]])
    fit = []
    for f in x:
        r, xc, yc = kabsch(f[align], ref[align])
        fit.append((f - xc) @ r + yc)
    fit = np.array(fit)
    cv = np.sqrt(((fit[:, site] - ref[site]) ** 2).sum(-1).mean(1))
    a, b = cv < SPLIT, cv >= SPLIT
    print(f"{len(x)} structures from {len(dirs)} checkpoints: shape A (RMSD to the ligand-bound site < {SPLIT} Å) {int(a.sum())} ({100 * a.mean():.0f}%), shape B {int(b.sum())} ({100 * b.mean():.0f}%)")
    print(f"   RMSD to the ligand-bound site: A median {np.median(cv[a]):.2f} Å, B median {np.median(cv[b]):.2f} Å; values between 1.3 and 1.7 Å: {int(((cv > 1.3) & (cv < 1.7)).sum())}")
    ma, mb = fit[a].mean(0), fit[b].mean(0)
    d = np.linalg.norm(ma - mb, axis=1)
    sa = np.sqrt(((fit[a] - ma) ** 2).sum(-1).mean(0))
    sb = np.sqrt(((fit[b] - mb) ** 2).sum(-1).mean(0))
    rows = []
    for rn in np.unique(resnum):
        m = resnum == rn
        k = np.flatnonzero(m)[np.argmax(d[m])]
        bbm = m & np.isin(name, list(BB))
        rows.append((float(d[m].max()), int(rn), atoms[k][0], atoms[k][2], float(d[bbm].max()), float(max(sa[m].mean(), sb[m].mean())), bool(site[k])))
    rows.sort(reverse=True)
    print("   residues that differ most between the two shapes (largest atom shift; backbone shift; spread within a shape):")
    top = [r for r in rows if r[0] > 1.5][:25]
    for dmax, rn, res, atom, dbb, spread, insite in top:
        print(f"      {res}{rn:<4d} {dmax:5.1f} Å at {atom:<4s} backbone {dbb:4.1f} Å, spread {spread:4.2f} Å{'  (ATP-site residue)' if insite else ''}")
    moved = sorted(r[1] for r in rows if r[0] > 1.5)
    print("   all residues with an atom shifting more than 1.5 Å:", moved)
    args.out.mkdir(parents=True, exist_ok=True)
    ia = int(np.flatnonzero(a)[np.argmin(np.sqrt(((fit[a] - ma) ** 2).sum(-1).mean(1)))])
    ib = int(np.flatnonzero(b)[np.argmin(np.sqrt(((fit[b] - mb) ** 2).sum(-1).mean(1)))])
    # two representative structures as PDB text, in the common frame, for the render
    for tag, i in (("A", ia), ("B", ib)):
        s2 = gemmi.read_structure(sorted(glob.glob(dirs[0] + "/r000_w*.cif"))[0])
        k = 0
        for ch in s2[0]:
            for res in ch:
                for at in res:
                    at.pos = gemmi.Position(*fit[i][k])
                    k += 1
        s2.setup_entities()
        s2.write_pdb(str(args.out / f"apo_atp_shape_{tag}.pdb"))
    (args.out / "apo_atp_states.json").write_text(json.dumps({
        "n": len(x), "share_A": float(a.mean()), "moved": moved,
        "top": [{"res": f"{r[2]}{r[1]}", "shift": round(r[0], 1), "atom": r[3], "backbone": round(r[4], 1), "site": r[6]} for r in top],
    }, indent=1))

    import pymol
    from PIL import Image
    from pymol import cmd

    pymol.finish_launching(["pymol", "-cq"])
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    cmd.load(str(args.out / "apo_atp_shape_A.pdb"), "shA")
    cmd.load(str(args.out / "apo_atp_shape_B.pdb"), "shB")
    cmd.set_color("cA", [0.16, 0.47, 0.84])
    cmd.set_color("cB", [0.92, 0.41, 0.20])
    cmd.hide("everything")
    cmd.show("cartoon", "shA or shB")
    cmd.color("grey85", "shA")
    cmd.color("grey70", "shB")
    cmd.set("cartoon_transparency", 0.35)
    key = "+".join(str(r[1]) for r in top[:10])
    sel_moved = "+".join(str(r) for r in moved)
    cmd.color("cA", f"shA and resi {sel_moved}")
    cmd.color("cB", f"shB and resi {sel_moved}")
    cmd.show("sticks", f"(shA or shB) and resi {key} and not name N+C+O")
    cmd.util.cnc(f"(shA or shB) and resi {key}")
    cmd.color("cA", f"shA and resi {key} and elem C")
    cmd.color("cB", f"shB and resi {key} and elem C")
    cmd.orient(f"shA and resi {key}")
    near = f"byres (shA and polymer within 4.5 of ((shA or shB) and resi {key} and not name N+C+O+CA))"
    cmd.show("sticks", f"({near}) and not name N+C+O and not resi {key}")
    cmd.color("grey50", f"({near}) and elem C and not resi {key}")
    cmd.zoom(f"(shA or shB) and resi {key}", 9)
    png = args.out / "images" / "apo_atp_two_shapes.png"
    png.parent.mkdir(parents=True, exist_ok=True)
    cmd.png(str(png), width=1000, height=760, dpi=150, ray=1)
    Image.open(png).convert("RGB").save(png.with_suffix(".jpg"), quality=88)
    print("wrote", png.with_suffix(".jpg"))


if __name__ == "__main__":
    main()

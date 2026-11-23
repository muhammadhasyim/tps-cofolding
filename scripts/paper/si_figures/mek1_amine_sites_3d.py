#!/usr/bin/env python
"""Figure S8 as a structure render: the two FZC poses in the MAP2K1 pocket with the polar atoms that training
ligands place at their amine sites (23 Nov 2026).

The user on the plotted version of this figure (two planes of projected atoms): "needs to be visualized somehow in
combination with pymol opensource perfect viz that I've been using". This script draws the same atoms as the plotted
figure (``mek1_basin2_memory_figure.py``), from the same analysis outputs and in the same frame (state 2 of the
model, with the ligand of state 1 carried into it through the pocket C-alphas), as two PyMOL renders in the
``perfect_viz`` look (``scripts/paper/perfect_look.py``):

    A  MEK1 training structures: DS94070624 of 7XNC as sticks, the ribose O3' of MEK1 nucleotides as spheres
    B  other kinases of the training set: the amine nitrogens of their inhibitors as spheres

Both panels show the pocket of the model as a faint ribbon, its four polar residues as sticks, FZC of state 1 in
grey and FZC of state 2 in gold, seen down the normal of the plane of the two aminocyclohexyl rings, the plane on
which the plotted figure projected. Parts are named by colour in a key under the panels and the residues by thin
leaders from the margin; nothing is written inside the renders.

    source /scratch/mh7373/texlive/env.sh
    PYTHONPATH=src:. nice .pixi/envs/default/bin/python -P scripts/paper/si_figures/mek1_amine_sites_3d.py [--out DIR] [--paper-figures DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
OUT = REPO / "outputs/analysis/si_onecolumn_20261122/fig_mek1_amine_sites_3d"
NUC = {"ATP", "ADP", "ANP", "ACP", "AGS", "AMP", "ADN", "ADE", "GTP", "GDP", "GNP", "AN2", "A3P", "APC", "SAP", "ADX", "ATG"}
#: polar pocket atoms of the model that the plotted figure marked: UniProt number, atom
POLAR = ((150, "OG"), (152, "OD1"), (194, "O"), (195, "OD1"))
OFFSET = 35  # UniProt number minus the residue number of the sampled construct
#: colours of the added parts (the look supplies sage, gold, slate and ghost)
COLS = {"dsblue": "#3f6fb5", "o3red": "#c0503f", "amviolet": "#7a5cc0", "amine1": "#4d4d4d", "amine2": "#8a5a00", "st1grey": "#8f9892"}
SIZE = (1150, 1000)  # pixels of one render
W_IN = 6.5


def gather() -> dict:
    """The atoms of the plotted figure, in the frame of state 2."""
    import gemmi
    import pandas as pd

    from scripts.paper import mek1_basin2_memory as M

    D = M.OUT
    sr = M._sr()
    M._init()
    F = M._F
    d = pd.read_csv(D / "scan.csv")
    d = d[d.status == "ok"]
    z = np.load(D / "ligands.npz")
    off = z["offsets"]
    kidx = {k: i for i, k in enumerate(z["key"])}
    sc = {r["key"]: r for r in json.load((D / "scores.json").open())}
    S1 = dict(zip(F["names"], np.asarray(F["S1"], float)))
    S2 = dict(zip(F["names"], np.asarray(F["S2"], float)))

    def lig(key):
        i = kidx[key]
        return dict(zip(z["name"][off[i]:off[i + 1]], z["xyz"][off[i]:off[i + 1]].astype(float)))

    G = lig("7xnc__1__1.A__1.B|0|GIK")
    P = np.array([S[n] for S in (S1, S2) for n in M.RING] + [S2["O18"], S2["C17"]])
    c = P.mean(0)
    ax = np.linalg.svd(P - c)[2]
    amn, o3 = [], []
    for r in d.itertuples():
        key = f"{r.system}|{int(r.lig_index)}|{r.ligand}"
        kinds = sc.get(key, {}).get("kinds", {})
        mek, nuc = r.protein_fident >= 90, r.ligand in NUC
        for n, x in lig(key).items():
            if min(np.linalg.norm(x - S1["N24"]), np.linalg.norm(x - S2["N24"])) > 4.0 or abs((x - c) @ ax[2]) > 2.0:
                continue
            if mek and nuc and n == "O3'":
                o3.append(x)
            elif not mek and not nuc and kinds.get(n) in ("amine", "cation"):
                amn.append(x)
    prot = {}
    for res in gemmi.read_structure(str(M.STRUCT / "mek1_S2.cif"))[0][0]:
        for nm, at in POLAR:
            if res.seqid.num + OFFSET == nm and res.find_atom(at, "*"):
                prot[f"{res.name.title()}{nm}"] = (res.seqid.num, at, np.array(res.find_atom(at, "*").pos.tolist()))
    gik = sr.ccd_mol("GIK")
    return {"S1": S1, "S2": S2, "G": G, "gik_mol": gik, "o3": np.array(o3), "amn": np.array(amn), "prot": prot,
            "center": c, "axes": ax, "cif": str(M.STRUCT / "mek1_S2.cif")}


def gik_molblock(mol, coords: dict) -> str:
    """DS94070624 with the heavy atoms that the crystal resolves, as a MOL block at the analysis coordinates."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    m = Chem.RWMol(Chem.RemoveHs(mol))
    drop = [a.GetIdx() for a in m.GetAtoms() if not a.HasProp("_Name") or a.GetProp("_Name") not in coords]
    for i in sorted(drop, reverse=True):
        m.RemoveAtom(i)
    conf = Chem.Conformer(m.GetNumAtoms())
    for a in m.GetAtoms():
        x, y, zc = coords[a.GetProp("_Name")]
        conf.SetAtomPosition(a.GetIdx(), Point3D(float(x), float(y), float(zc)))
    m.RemoveAllConformers()
    m.AddConformer(conf)
    return Chem.MolToMolBlock(m, kekulize=False)


def render(D: dict, out: Path) -> dict:
    import pymol
    from pymol import cmd

    from scripts.paper import perfect_look
    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd, rpi.OUT, rpi.TMP = cmd, out, out / "layers"
    rpi.TMP.mkdir(parents=True, exist_ok=True)
    perfect_look.install(st)
    rpi.reset()
    for name, col in COLS.items():
        cmd.set_color(name, st.rgb(col))
    rpi.load(D["cif"], "m2")
    # the ligand of state 1 in the frame of state 2: a copy of the state-2 ligand moved atom by atom
    cmd.create("l1", "m2 and not polymer")
    for name, x in D["S1"].items():
        cmd.alter_state(1, f"l1 and name {name}", "(x,y,z)=newpos", space={"newpos": tuple(float(v) for v in x)})
    cmd.read_molstr(gik_molblock(D["gik_mol"], D["G"]), "gik")
    for tag, pts in (("o3", D["o3"]), ("amn", D["amn"])):
        for i, x in enumerate(pts):
            cmd.pseudoatom(tag, pos=[float(v) for v in x], name=f"P{i}", resi=str(i + 1))
    for tag, S in (("am1", D["S1"]), ("am2", D["S2"])):
        cmd.pseudoatom(tag, pos=[float(v) for v in S["N24"]])
    cmd.set("sphere_scale", 0.26, "o3")
    cmd.set("sphere_scale", 0.20, "amn")
    cmd.set("sphere_scale", 0.50, "am1 or am2")
    cmd.set("sphere_transparency", 0.15, "o3")
    cmd.set("sphere_transparency", 0.45, "amn")
    cmd.set_bond("stick_radius", 0.25, "m2 and not polymer")
    cmd.set_bond("stick_radius", 0.25, "l1")
    cmd.set_bond("stick_radius", 0.18, "gik")
    polar = " or ".join(f"resi {num}" for num, _, _ in D["prot"].values())
    cmd.set_bond("stick_radius", 0.22, f"m2 and polymer and ({polar})")
    # camera down the normal of the plane of the two aminocyclohexyl rings, the plane of the plotted figure
    ring = "name C19+C20+C21+C22+C23+C25+N24"
    cmd.orient(f"(l1 or (m2 and not polymer)) and ({ring})")
    # the amine sites fill the frame: the two rings, the acetamide of DS94070624 and the clouds of training atoms
    cmd.zoom(f"o3 or amn or am1 or am2 or ((l1 or (m2 and not polymer)) and ({ring})) or (gik and name N04+O03)", 2.6)
    view = cmd.get_view()
    near = "m2 and polymer and (byres (m2 and polymer within 13 of (l1 or (m2 and not polymer))))"
    common_under = [(near, "cartoon", "sage")]
    common_top = [(f"m2 and polymer and ({polar}) and not name N+C+O", "sticks", "el:sage"),
                  (f"m2 and polymer and resi {D['prot']['Ser194'][0]} and name C+O+CA", "sticks", "el:sage"),
                  ("m2 and not polymer", "sticks", "el:gold"), ("am1", "spheres", "amine1"), ("am2", "spheres", "amine2")]
    ghost = [("l1", "sticks", "st1grey")]
    done = {}
    for panel, extra in (("A", [("gik", "sticks", "el:dsblue"), ("o3", "spheres", "o3red")]), ("B", [("amn", "spheres", "amviolet")])):
        png = rpi.render(f"amine_{panel}", view, SIZE, under=common_under, ghost=ghost, top=common_top + extra,
                         under_alpha=0.22, ghost_alpha=1.0)
        done[panel] = str(png)
    anchors = {k: st.project(v[2], view, *SIZE)[0].tolist() for k, v in D["prot"].items()}
    anchors["amine, state 1"] = st.project(D["S1"]["N24"], view, *SIZE)[0].tolist()
    anchors["amine, state 2"] = st.project(D["S2"]["N24"], view, *SIZE)[0].tolist()
    doc = {"panels": done, "size": SIZE, "anchors": anchors, "view": list(view), "n_o3": int(len(D["o3"])), "n_amine": int(len(D["amn"]))}
    (out / "render.json").write_text(json.dumps(doc, indent=1))
    perfect_look.uninstall(st)
    return doc


def compose(doc: dict, out: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from PIL import Image

    from scripts.paper import case_figure_draw as C

    C.style(plt)
    fs = {"label": 10.4, "note": 9.6}
    ims = {k: Image.open(p).convert("RGBA") for k, p in doc["panels"].items()}
    # one crop for both panels, so that they stay registered
    boxes = [np.array(im.getchannel("A").point(lambda v: 255 if v > 8 else 0).getbbox()) for im in ims.values()]
    l, t = min(b[0] for b in boxes) - 20, min(b[1] for b in boxes) - 20
    r, b = max(bx[2] for bx in boxes) + 20, max(bx[3] for bx in boxes) + 20
    l, t, r, b = max(l, 0), max(t, 0), min(r, doc["size"][0]), min(b, doc["size"][1])
    side, gap, key_h, top = 0.74, 0.12, 0.62, 0.26  # inches: label margin left of A, gap, key band, title band
    w_ax = (W_IN - side - gap - 0.03) / 2
    h_ax = w_ax * (b - t) / (r - l)
    H = top + h_ax + key_h
    fig = plt.figure(figsize=(W_IN, H))
    titles = {"A": "MEK1 training structures", "B": "Other kinases of the training set"}
    green, lead = "#3d6b4f", dict(color="0.35", lw=0.7)
    for i, k in enumerate(("A", "B")):
        x0 = side + i * (w_ax + gap)
        ax = fig.add_axes([x0 / W_IN, key_h / H, w_ax / W_IN, h_ax / H])
        bg = Image.new("RGBA", ims[k].size, "white")
        bg.alpha_composite(ims[k])
        ax.imshow(np.asarray(bg.convert("RGB").crop((l, t, r, b))), extent=(l, r, b, t), interpolation="lanczos")
        ax.set_xlim(l, r)
        ax.set_ylim(b, t)
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_linewidth(0.7)
            s.set_color("0.35")
        fig.text((x0 + 0.02) / W_IN, 1 - 0.03 / H, k, fontproperties=C.bold(11), ha="left", va="top")
        fig.text((x0 + 0.22) / W_IN, 1 - 0.045 / H, titles[k], fontsize=fs["label"], ha="left", va="top")
        # residue names in the outer margin, with thin leaders to their polar atoms
        # the residues are named once, beside A; B shows the same view
        names = [n for n in doc["anchors"] if not n.startswith("amine")] if i == 0 else []
        order = sorted(names, key=lambda n: doc["anchors"][n][1])
        for j, n in enumerate(order):
            px, py = doc["anchors"][n]
            ylab = t + (j + 0.5) * (b - t) / len(order)
            xlab = l - 0.05 * (r - l) if i == 0 else r + 0.05 * (r - l)
            ax.annotate("", xy=(px, py), xytext=(l if i == 0 else r, ylab), arrowprops=dict(arrowstyle="-", **lead), annotation_clip=False)
            ax.text(xlab, ylab, n, fontsize=fs["note"], color=green, ha="right" if i == 0 else "left", va="center", clip_on=False)
    hs = [Line2D([], [], color=COLS["st1grey"], lw=4.5, solid_capstyle="round", label="FZC, state 1"),
          Line2D([], [], color="#ddb53b", lw=4.5, solid_capstyle="round", label="FZC, state 2"),
          Line2D([], [], color=COLS["dsblue"], lw=3.2, solid_capstyle="round", label="DS94070624 of 7XNC"),
          Line2D([], [], marker="o", ls="", ms=7, color=COLS["o3red"], label=r"ribose O3$'$ of MEK1 nucleotides"),
          Line2D([], [], marker="o", ls="", ms=7, color=COLS["amviolet"], label="inhibitor amine N"),
          Line2D([], [], marker="o", ls="", ms=9, color=COLS["amine1"], label="amine, state 1"),
          Line2D([], [], marker="o", ls="", ms=9, color=COLS["amine2"], label="amine, state 2"),
          Line2D([], [], color=green, lw=2.6, solid_capstyle="round", label="polar pocket residues")]
    fig.legend(handles=hs, loc="lower center", bbox_to_anchor=(0.5, 0.0), ncol=4, fontsize=fs["note"], frameon=False,
               handlelength=1.3, columnspacing=1.2, handletextpad=0.5, labelspacing=0.3, borderaxespad=0.1)
    pdf = out / "fig_mek1_amine_sites.pdf"
    fig.savefig(pdf, dpi=400)
    fig.savefig(out / "fig_mek1_amine_sites.png", dpi=150)
    (out / "fig_mek1_amine_sites.json").write_text(json.dumps({"size_in": [W_IN, H], "n_o3": doc["n_o3"], "n_amine": doc["n_amine"]}))
    return pdf


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--paper-figures", type=Path, default=None)
    ap.add_argument("--compose-only", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    doc = json.loads((a.out / "render.json").read_text()) if a.compose_only else render(gather(), a.out)
    pdf = compose(doc, a.out)
    print("wrote", pdf)
    if a.paper_figures:
        shutil.copy(pdf, a.paper_figures / "fig_mek1_amine_sites.pdf")


if __name__ == "__main__":
    main()

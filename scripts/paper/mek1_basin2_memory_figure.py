"""Overlay of the two MAP2K1-FZC poses with the polar atoms training ligands place around their amine sites.

    PYTHONPATH=src:. pixi run python -m scripts.paper.mek1_basin2_memory_figure [PAPER/figures] [--build DIR]
Reads the outputs of scripts.paper.mek1_basin2_memory (scan, score) and writes fig_mek1_amine_sites.pdf beside them,
or into ``--build`` (Supplemental Material figure; copied to the given folder).

Drawn for the one-column Supplementary Information since 22 Nov 2026: a canvas of 6.5 in, its text width, with text
at the size of the main-text figures (ticks 9.6 pt, labels 10.4 pt, notes 9.6 pt), heavier bonds and leader lines and
larger dots (the user: "make labels as legible as possible and lines are not super thin"). The planes reach 0.8 A
further down than before, so that the keys stand under the atoms instead of over them.
"""
import json

import gemmi
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from scripts.paper import mek1_basin2_memory as M

O = M.OUT
NUC = {"ATP", "ADP", "ANP", "ACP", "AGS", "AMP", "ADN", "ADE", "GTP", "GDP", "GNP", "AN2", "A3P", "APC", "SAP", "ADX", "ATG"}


#: printed sizes of the 6.5 in canvas (pt) and its line widths
FS = {"tick": 9.6, "label": 10.4, "note": 9.6, "key": 9.6}
LW = {"fzc": 2.8, "gik": 1.7, "lead": 0.9, "spine": 0.7}
#: inches: canvas width, margin of the y label, gap between the planes, right margin, title band, tick-and-label band
GEO = {"W": 6.5, "left": 0.62, "gap": 0.12, "right": 0.06, "top": 0.30, "bottom": 0.52}
XLIM, YLIM = (-8.2, 4.5), (-6.7, 7.4)


def main(out=None, build=None) -> None:
    O = build or M.OUT  # noqa: N806  (shadows the module default on purpose)
    D = M.OUT  # noqa: N806  the analysis outputs this figure reads
    sr = M._sr()
    M._init()
    F = M._F
    d = pd.read_csv(D / "scan.csv")
    d = d[d.status == "ok"]
    z = np.load(D / "ligands.npz")
    off = z["offsets"]
    kidx = {k: i for i, k in enumerate(z["key"])}
    sc = {r["key"]: r for r in json.load((D / "scores.json").open())}
    S1 = dict(zip(F["names"], F["S1"]))
    S2 = dict(zip(F["names"], F["S2"]))
    bonds = lambda m: [(b.GetBeginAtom().GetProp("_Name"), b.GetEndAtom().GetProp("_Name")) for b in m.GetBonds()]  # noqa: E731

    def lig(key):
        i = kidx[key]
        return dict(zip(z["name"][off[i]:off[i + 1]], z["xyz"][off[i]:off[i + 1]].astype(float)))

    G = lig("7xnc__1__1.A__1.B|0|GIK")
    P = np.array([S[n] for S in (S1, S2) for n in M.RING] + [S2["O18"], S2["C17"]])
    c = P.mean(0)
    ax = np.linalg.svd(P - c)[2]
    pr = lambda x: (np.asarray(x) - c) @ ax[:2].T  # noqa: E731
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
        for nm, at in ((150, "OG"), (152, "OD1"), (194, "O"), (195, "OD1")):
            if res.seqid.num + 35 == nm and res.find_atom(at, "*"):
                prot[f"{res.name.title()}{nm} {at}"] = np.array(res.find_atom(at, "*").pos.tolist())
    # the two labels on the right start 0.6 A further left than at 7 pt, so that they end clear of the FZC tail
    where = {"Ser150 OG": (-7.9, 4.5), "Asp152 OD1": (-7.9, 3.1), "Ser194 O": (-0.4, 5.5), "Asn195 OD1": (-0.4, 6.7)}
    from scripts.paper import case_figure_draw as C

    C.style(plt)
    plt.rcParams.update({"axes.linewidth": LW["spine"], "xtick.major.width": LW["spine"], "ytick.major.width": LW["spine"],
                         "xtick.major.size": 3.2, "ytick.major.size": 3.2})
    lead = dict(arrowstyle="-", lw=LW["lead"], color="0.4", shrinkA=0, shrinkB=3)
    g = GEO
    # two planes of equal scale: the axes are as wide as the canvas allows and as tall as their Angstrom range asks
    w_ax = (g["W"] - g["left"] - g["gap"] - g["right"]) / 2
    h_ax = w_ax * (YLIM[1] - YLIM[0]) / (XLIM[1] - XLIM[0])
    H = g["top"] + h_ax + g["bottom"]  # noqa: N806
    fig = plt.figure(figsize=(g["W"], H))
    axs = [fig.add_axes([(g["left"] + i * (w_ax + g["gap"])) / g["W"], g["bottom"] / H, w_ax / g["W"], h_ax / H]) for i in (0, 1)]

    def mol(a, X, bl, color, lw, label):
        for i, (u, v) in enumerate(bl):
            if u in X and v in X:
                p, q = pr(X[u]), pr(X[v])
                a.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, solid_capstyle="round", label=label if i == 0 else None)

    grey, gold, blue, red, violet, green = "0.6", "#c8901a", "#2b6cb0", "#c0392b", "#6b46c1", "#3d6b4f"
    for a, title in zip(axs, ("(A) MEK1 training structures", "(B) other kinases in the training set")):
        mol(a, S1, bonds(sr.ccd_mol("FZC")), grey, LW["fzc"], "FZC, state 1 (crystal pose of 7XLP)")
        mol(a, S2, bonds(sr.ccd_mol("FZC")), gold, LW["fzc"], "FZC, state 2")
        for S, col, lab, xy in ((S1, "0.3", "amine, state 1", (-7.9, 6.3)), (S2, "#8a5a00", "amine, state 2", (-7.9, -2.6))):
            p = pr(S["N24"])
            a.scatter(*p, s=95, color=col, zorder=6, edgecolor="white", lw=0.9)
            a.annotate(lab, p, xytext=xy, textcoords="data", fontsize=FS["note"], color=col, arrowprops=lead, va="center")
        for k, x in prot.items():
            p = pr(x)
            a.scatter(*p, marker="s", s=30, color=green, zorder=5)
            a.annotate(k, p, xytext=where[k], textcoords="data", fontsize=FS["note"], color=green, arrowprops=lead, va="center")
        a.set_title(title, fontsize=FS["label"], pad=4, loc="left")
        a.set_xlabel("in-plane coordinate (Å)", fontsize=FS["label"], labelpad=3)
        a.tick_params(labelsize=FS["tick"], pad=2.5)
        a.set_xlim(*XLIM)
        a.set_ylim(*YLIM)
        a.set_yticks([-6, -4, -2, 0, 2, 4, 6])
    a = axs[0]
    mol(a, G, bonds(sr.ccd_mol("GIK")), blue, LW["gik"], "DS94070624 in 7XNC")
    for n, lab, xy in (("N04", "acetamide N", (-7.9, -1.3)), ("O03", "acetamide O", (-7.9, 1.6))):
        p = pr(G[n])
        a.scatter(*p, s=40, color=blue, zorder=7)
        a.annotate(lab, p, xytext=xy, textcoords="data", fontsize=FS["note"], color=blue, arrowprops=lead, va="center")
    Q = pr(np.array(o3))
    a.scatter(Q[:, 0], Q[:, 1], s=13, color=red, alpha=0.55, zorder=4, lw=0, label=r"ribose O3$'$ of MEK1 nucleotides")
    Q = pr(np.array(amn))
    axs[1].scatter(Q[:, 0], Q[:, 1], s=13, color=violet, alpha=0.5, zorder=4, lw=0, label="inhibitor amine N")
    for a in axs:
        a.legend(fontsize=FS["key"], loc="lower left", frameon=False, handlelength=1.4, borderaxespad=0.3, labelspacing=0.22,
                 handletextpad=0.5, markerscale=1.5)
    axs[0].set_ylabel("in-plane coordinate (Å)", fontsize=FS["label"], labelpad=3)
    axs[1].tick_params(labelleft=False)
    O.mkdir(parents=True, exist_ok=True)
    fig.savefig(O / "fig_mek1_amine_sites.pdf")
    fig.savefig(O / "fig_mek1_amine_sites.png", dpi=130)
    json.dump({"n_o3": len(o3), "n_amine_atoms": len(amn), "size_in": [g["W"], H]}, (O / "fig_mek1_amine_sites.json").open("w"))
    if out:
        import shutil

        shutil.copy(O / "fig_mek1_amine_sites.pdf", out / "fig_mek1_amine_sites.pdf")

if __name__ == "__main__":
    import argparse
    from pathlib import Path

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out", type=Path, nargs="?", default=None, help="the paper's figures folder (the PDF is copied there)")
    ap.add_argument("--build", type=Path, default=None, help="where the figure is written (default: beside the analysis outputs)")
    args = ap.parse_args()
    main(args.out, args.build)

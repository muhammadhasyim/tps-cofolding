"""Overlay of the two MAP2K1-FZC poses with the polar atoms training ligands place around their amine sites.

    PYTHONPATH=src:. pixi run python -m scripts.paper.mek1_basin2_memory_figure
Reads the outputs of scripts.paper.mek1_basin2_memory (scan, score) and writes fig_amine_sites.png beside them.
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


def main() -> None:
    sr = M._sr()
    M._init()
    F = M._F
    d = pd.read_csv(O / "scan.csv")
    d = d[d.status == "ok"]
    z = np.load(O / "ligands.npz")
    off = z["offsets"]
    kidx = {k: i for i, k in enumerate(z["key"])}
    sc = {r["key"]: r for r in json.load((O / "scores.json").open())}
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
    where = {"Ser150 OG": (-7.7, 4.6), "Asp152 OD1": (-7.7, 3.2), "Ser194 O": (0.3, 5.6), "Asn195 OD1": (0.3, 6.8)}
    lead = dict(arrowstyle="-", lw=0.6, color="0.4", shrinkA=0, shrinkB=3)
    fig, axs = plt.subplots(1, 2, figsize=(11.5, 5.6), sharex=True, sharey=True)

    def mol(a, X, bl, color, lw, label):
        for i, (u, v) in enumerate(bl):
            if u in X and v in X:
                p, q = pr(X[u]), pr(X[v])
                a.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, solid_capstyle="round", label=label if i == 0 else None)

    for a, title in zip(axs, ("Same protein: MEK1 training structures", "Other kinases in the training set")):
        mol(a, S1, bonds(sr.ccd_mol("FZC")), "0.6", 3.0, "FZC, state 1 (crystal pose of 7XLP)")
        mol(a, S2, bonds(sr.ccd_mol("FZC")), "#c8901a", 3.0, "FZC, state 2")
        for S, col, lab, xy in ((S1, "0.3", "amine, state 1", (-7.7, 6.4)), (S2, "#8a5a00", "amine, state 2", (-7.7, -2.8))):
            p = pr(S["N24"])
            a.scatter(*p, s=150, color=col, zorder=6, edgecolor="white", lw=1.2)
            a.annotate(lab, p, xytext=xy, textcoords="data", fontsize=9, color=col, arrowprops=lead, va="center")
        for k, x in prot.items():
            p = pr(x)
            a.scatter(*p, marker="s", s=45, color="#3d6b4f", zorder=5)
            a.annotate(k, p, xytext=where[k], textcoords="data", fontsize=8.5, color="#3d6b4f", arrowprops=lead, va="center")
        a.set_title(title, fontsize=11)
        a.set_aspect("equal")
        a.set_xlabel("Å")
        a.grid(alpha=0.15)
        a.set_xlim(-8.2, 4.5)
        a.set_ylim(-5.6, 7.4)
    a = axs[0]
    mol(a, G, bonds(sr.ccd_mol("GIK")), "#2b6cb0", 1.8, "sibling ligand of 7XNC (4-acetamido)")
    for n, lab, xy in (("N04", "amide N", (-7.7, -1.4)), ("O03", "amide O", (-7.7, 1.6))):
        p = pr(G[n])
        a.scatter(*p, s=60, color="#2b6cb0", zorder=7)
        a.annotate(lab, p, xytext=xy, textcoords="data", fontsize=9, color="#2b6cb0", arrowprops=lead, va="center")
    Q = pr(np.array(o3))
    a.scatter(Q[:, 0], Q[:, 1], s=14, color="#c0392b", alpha=0.55, zorder=4, label=f"ribose O3′ of MEK1 nucleotides ({len(o3)} ligands)")
    Q = pr(np.array(amn))
    axs[1].scatter(Q[:, 0], Q[:, 1], s=14, color="#6b46c1", alpha=0.5, zorder=4, label=f"inhibitor amine N in other kinases ({len(amn)} atoms)")
    for a in axs:
        a.legend(fontsize=8, loc="lower left", frameon=False)
    axs[0].set_ylabel("Å")
    fig.suptitle("Polar atoms of training ligands around the two amine sites of MAP2K1–FZC (model pocket frame, slab of ±2 Å)", fontsize=11)
    fig.tight_layout()
    fig.savefig(O / "fig_amine_sites.png", dpi=170)


if __name__ == "__main__":
    main()

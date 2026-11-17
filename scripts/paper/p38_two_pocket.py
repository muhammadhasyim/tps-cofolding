#!/usr/bin/env python
"""Draft figure (17 Nov 2026): p38alpha with 4-FPP alone and with SB203580 + 4-FPP, the two pockets zoomed in.

Rows A and B are the two i.i.d. cells; columns are the ATP site and the lipid pocket (crystal 2P5A copies B and C hold
one 4-FPP in each) and the ligand RMSD to the crystal pose. Row C is the per-residue Calpha motion between the
lipid-closed (1A9U) and lipid-open (3HVC) crystals against the model's RMSF in each cell, and row D is the energy along
the ligand-free Tyr35 gate string dragged in ff14SB/GAFF and AMARO.

    PYTHONPATH=src:. nice pixi run python -m scripts.paper.p38_two_pocket prep    # ~2,600 dumped structures per cell
    PYTHONPATH=src:. nice pixi run python -m scripts.paper.p38_two_pocket draw     # the figure from the cached arrays
"""
from __future__ import annotations

import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CELLS = REPO / "outputs/ablation_5x11_af3"
CACHE = REPO / "outputs/analysis/p38_two_pocket_20261117"
REF = REPO / "cache/xtal_refs"
NPROT = 2833
GG5, SB2 = "GG5", "SB2"


def read_cif(path: Path):
    """Heavy-atom coordinates of a mmCIF with an ``_atom_site`` loop: protein (ATOM order), the label_seq_id and atom name of
    each protein atom (-1 where the file has none), and ligand atoms by residue name (file order)."""
    cols, prot, res, name, lig = [], [], [], [], {}
    for line in open(path):
        if line.startswith("_atom_site."):
            cols.append(line.strip()[len("_atom_site."):])
        elif line.startswith(("ATOM", "HETATM")):
            f = line.split()
            c = {k: f[i] for i, k in enumerate(cols)}
            xyz = (float(c["Cartn_x"]), float(c["Cartn_y"]), float(c["Cartn_z"]))
            if f[0] == "ATOM":
                prot.append(xyz)
                s = c.get("label_seq_id", ".")
                res.append(int(s) if s.lstrip("-").isdigit() else -1)
                name.append(c["label_atom_id"])
            else:
                lig.setdefault(c["label_comp_id"], []).append(xyz)
    return np.array(prot), np.array(res), np.array(name), {k: np.array(v) for k, v in lig.items()}


def kabsch(P: np.ndarray, Q: np.ndarray):
    """R, t with R @ p + t ~ q (least squares)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, qc - R @ pc


def ligand_rmsd(X: np.ndarray, ref: np.ndarray, perms: np.ndarray) -> float:
    return float(min(np.sqrt(((X[p] - ref) ** 2).sum(1).mean()) for p in perms))


def references():
    """Crystal frame of 2P5A: protein heavy atoms, the two 4-FPP poses (B ATP site, C lipid pocket) and SB203580 of 1A9U
    moved into that frame."""
    zb = np.load(REF / "twosite_p38_gg5/reference_copy_B.npz", allow_pickle=True)
    zc = np.load(REF / "twosite_p38_gg5/reference_copy_C.npz", allow_pickle=True)
    pidx, pref = zb["prot_idx"], zb["prot_ref"]
    xb, xc, perm = zb["lig_ref"], zc["lig_ref"], zb["perms"]
    # SB203580 of 1A9U, protein superposed on 2P5A over the common resolved atoms
    prot, _, _, lig = read_cif(REF / "mdd_1a9u_sb2/native_live.cif")
    R, t = kabsch(prot[pidx], pref)
    sb = lig[SB2] @ R.T + t
    native = {"native_prot": prot, "native_sb": lig[SB2]}
    zs = np.load(REF / "mdd_1a9u_sb2/reference.npz", allow_pickle=True)
    sb_perm = zs["perms"] if "perms" in zs.files else np.arange(len(sb))[None]
    return {"pidx": pidx, "pref": pref, "B": xb, "C": xc, "SB": sb, "perm_gg5": perm, "perm_sb": sb_perm, **native}


def local_sb(R: dict, idx: np.ndarray) -> np.ndarray:
    """SB203580 of 1A9U in the 2P5A frame by a fit on the pocket C-alpha only (the study aligns on the binding site, not on
    the whole protein, so lobe-orientation differences between the crystals do not count as ligand error)."""
    pos = np.searchsorted(R["pidx"], idx)
    Rm, t = kabsch(R["native_prot"][idx], R["pref"][pos])
    return R["native_sb"] @ Rm.T + t


def pocket_atoms(R: dict, lig: np.ndarray, resid: np.ndarray, name: np.ndarray, radius: float = 8.0):
    """Indices (into the live protein atoms) of the C-alpha of residues within radius of the crystal ligand, among the atoms
    the crystal resolves."""
    d = np.linalg.norm(R["pref"][:, None, :] - lig[None], axis=2).min(1)
    near = set(resid[R["pidx"][d <= radius]])
    ca = np.flatnonzero((name == "CA") & np.isin(resid, list(near)))
    return np.intersect1d(ca, R["pidx"])


def one(args):
    path, cell = args
    prot, res, name, lig = read_cif(path)
    out = {}
    for site, key in (("B", "B"), ("C", "C"), ("SB", "SB")):
        ref = REFS[key]
        idx = POCKET[site]
        pos = np.searchsorted(REFS["pidx"], idx)
        Rm, t = kabsch(prot[idx], REFS["pref"][pos])
        for code in (GG5, SB2):
            if code in lig:
                X = lig[code] @ Rm.T + t
                perm = REFS["perm_gg5"] if code == GG5 else REFS["perm_sb"]
                if len(X) == len(ref):
                    out[f"{site}:{code}"] = (ligand_rmsd(X, ref, perm), X)
    return out


def init(refs, pocket):
    global REFS, POCKET
    REFS, POCKET = refs, pocket


def prep(workers: int = 8) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    R = references()
    p0, res0, name0, _ = read_cif(next((CELLS / "p38_gg5/iid/checkpoints").glob("step_*/structures/r000_w000.cif")))
    pocket = {"B": pocket_atoms(R, R["B"], res0, name0), "C": pocket_atoms(R, R["C"], res0, name0),
              "SB": pocket_atoms(R, R["SB"], res0, name0)}
    R["SB"] = local_sb(R, pocket["SB"])
    np.savez(CACHE / "reference.npz", **{k: v for k, v in R.items()}, res=res0, name=name0,
             **{f"pocket_{k}": v for k, v in pocket.items()})
    for cell in ("p38_gg5", "p38_sb2_gg5"):
        files = sorted((CELLS / cell / "iid/checkpoints").glob("step_*/structures/r*_w*.cif"))
        print(cell, len(files), "structures", flush=True)
        with Pool(workers, initializer=init, initargs=(R, pocket)) as pool:
            rows = pool.map(one, [(f, cell) for f in files], chunksize=16)
        keys = sorted({k for r in rows for k in r})
        data = {}
        for k in keys:
            ok = [i for i, r in enumerate(rows) if k in r]
            data[f"rmsd_{k}"] = np.array([rows[i][k][0] for i in ok])
            data[f"xyz_{k}"] = np.stack([rows[i][k][1] for i in ok])
        np.savez(CACHE / f"{cell}.npz", files=np.array([str(f) for f in files]), **data)
        print(cell, {k: v.shape for k, v in data.items()}, flush=True)
    # the representative rare poses of the landscape states
    for cell in ("p38_gg5", "p38_sb2_gg5"):
        for s in (1, 2, 3):
            f = REPO / f"outputs/analysis/landscape_states/structures/{cell}_S{s}.cif"
            if not f.is_file():
                continue
            init(R, pocket)
            res = one((f, cell))
            print(cell, f"S{s}", {k: round(v[0], 2) for k, v in res.items()})
            np.savez(CACHE / f"{cell}_S{s}.npz", **{f"rmsd_{k}": v[0] for k, v in res.items()},
                     **{f"xyz_{k}": v[1] for k, v in res.items()})


# ------------------------------------------------------------------------------------------------ the figure
def bonds_of(X: np.ndarray, cut: float = 1.95) -> list[tuple[int, int]]:
    d = np.linalg.norm(X[:, None] - X[None], axis=2)
    return [(i, j) for i in range(len(X)) for j in range(i + 1, len(X)) if d[i, j] < cut]


def basis(X: np.ndarray):
    """Centre and the two leading axes of the crystal ligand: the view is face-on to its mean plane."""
    c = X.mean(0)
    _, _, Vt = np.linalg.svd(X - c)
    return c, Vt[:2]


def pocket_panel(ax, ref, ca_xyz, ca_res, crystal, poses, colour, *, ghost=None, ghost_colour="#7a7f78", reach=None):
    """One pocket: the crystal Calpha trace of the residues within reach of the crystal ligand (grey), the crystal ligand
    (ink, heavy) and model poses (colour, light; the pose nearest the median RMSD in full)."""
    c, B = basis(crystal)
    pr = lambda X: (X - c) @ B.T
    if reach is None:  # the window holds the whole crystal ligand and the poses with a margin
        reach = float(np.abs(pr(crystal)).max()) + 1.4
    near = np.linalg.norm(ca_xyz - c, axis=1) < reach + 3.0
    idx = np.flatnonzero(near)
    for a, b in zip(idx[:-1], idx[1:]):
        if ca_res[b] - ca_res[a] == 1:
            p = pr(ca_xyz[[a, b]])
            ax.plot(p[:, 0], p[:, 1], color="#c9cdc6", lw=1.3, solid_capstyle="round", zorder=1)
    bd = bonds_of(crystal)

    def put(X, col, lw, alpha, z, ls="-"):
        q = pr(X)
        for i, j in bd:
            ax.plot(q[[i, j], 0], q[[i, j], 1], color=col, lw=lw, alpha=alpha, solid_capstyle="round", zorder=z, ls=ls)

    for X in poses:
        put(X, colour, 0.6, 0.12, 2)
    if ghost is not None:
        put(ghost, ghost_colour, 0.9, 0.9, 3, ls=(0, (2, 1.2)))
    put(crystal, "#1c1c1c", 1.5, 1.0, 4)
    ax.set_xlim(-reach, reach)
    ax.set_ylim(-reach, reach)
    ax.set_aspect("equal")
    ax.axis("off")


def draw(out: Path | None = None) -> Path:
    import pandas as pd
    from scripts.paper import case_figure_draw as C, cell_figures as F
    from scripts.progress_report import experiment_figure as E

    rng = np.random.default_rng(7)
    R = np.load(CACHE / "reference.npz", allow_pickle=True)
    pidx, pref, name, res = R["pidx"], R["pref"], R["name"], R["res"]
    ca = np.intersect1d(np.flatnonzero(name == "CA"), pidx)
    ca_xyz, ca_res = pref[np.searchsorted(pidx, ca)], res[ca]
    cells = {c: np.load(CACHE / f"{c}.npz") for c in ("p38_gg5", "p38_sb2_gg5")}
    S2 = np.load(CACHE / "p38_gg5_S2.npz")
    stats = {}
    for c in cells:
        d = pd.read_csv(CELLS / c / "iid/samples.csv", usecols=["ligand_rmsd_xtal", "ligand_rmsd_site2_xtal"])
        a, b = d.ligand_rmsd_xtal.to_numpy(), d.ligand_rmsd_site2_xtal.to_numpy()
        stats[c] = {"n": len(d), "atp": int((a < 2).sum()), "lip": int((b < 2).sum()), "a": a, "b": b}
    (CACHE / "weights.txt").write_text("\n".join(
        f"{c}: n={s['n']} ATP-site(<2A)={s['atp']} ({s['atp']/s['n']:.6%}) lipid(<2A)={s['lip']} ({s['lip']/s['n']:.6%})"
        for c, s in stats.items()))

    rh, hdr, ph, gap, ch, dh = 2.20, 0.40, 1.50, 0.06, 1.62, 1.02
    yC = 0.10 + 2 * (rh + gap)
    yD = yC + 0.38 + ch + 0.46
    H = yD + 0.28 + dh + 0.38
    fig = F.begin(H)
    OCH, PUR, INK = F.OCHRE, F.PURPLE, F.INK
    colx, wcol = [0.30, 2.37, 4.62], [1.90, 1.90, 1.95]
    rows = [("p38_gg5", "A", "p38α + 4-FPP"), ("p38_sb2_gg5", "B", "p38α + SB203580 + 4-FPP")]

    def head(x, y_top, main, sub, col):
        fig.text(x / F.W, 1 - y_top / H, main, fontsize=F.FS["label"], va="top", ha="left", color=col)
        fig.text(x / F.W, 1 - (y_top + 0.15) / H, sub, fontsize=F.FS["legend"], va="top", ha="left", color=INK)

    for r, (cell, lab, title) in enumerate(rows):
        y_top = 0.10 + r * (rh + gap)
        F.letter(fig, H, 0.02, y_top, lab)
        fig.text(0.30 / F.W, 1 - (y_top + 0.01) / H, title, fontsize=F.FS["title"] - 1, ha="left", va="top")
        yb = H - (y_top + 0.20 + hdr + ph)
        z, s = cells[cell], stats[cell]
        yh = y_top + 0.20
        # ATP site
        ax = F.axin(fig, H, colx[0], yb, wcol[0], ph)
        if cell == "p38_gg5":
            sel = rng.choice(len(z["xyz_B:GG5"]), 30, replace=False)
            pocket_panel(ax, R, ca_xyz, ca_res, R["B"], z["xyz_B:GG5"][sel], OCH)
            head(colx[0], yh, f"ATP site  {s['atp'] / s['n']:.2%}", f"4-FPP, median {np.median(s['a'][s['a'] < 2]):.2f} Å from 2P5A", OCH)
        else:
            sel = rng.choice(len(z["xyz_SB:SB2"]), 30, replace=False)
            pocket_panel(ax, R, ca_xyz, ca_res, R["SB"], z["xyz_SB:SB2"][sel], PUR)
            v = z["rmsd_SB:SB2"]
            head(colx[0], yh, f"ATP site, SB203580  {(v < 2).mean():.1%}", f"median {np.median(v):.2f} Å from 1A9U (n = {len(v):,})", PUR)
        # lipid pocket
        ax = F.axin(fig, H, colx[1], yb, wcol[1], ph)
        if cell == "p38_gg5":
            pocket_panel(ax, R, ca_xyz, ca_res, R["C"], z["xyz_C:GG5"][:0], OCH, ghost=S2["xyz_C:GG5"])
            head(colx[1], yh, f"lipid pocket  {s['lip'] / s['n']:.3%}", "dashed: one pose of this rare state", OCH)
        else:
            sel = rng.choice(len(z["xyz_C:GG5"]), 30, replace=False)
            pocket_panel(ax, R, ca_xyz, ca_res, R["C"], z["xyz_C:GG5"][sel], OCH)
            head(colx[1], yh, f"lipid pocket  {s['lip'] / s['n']:.2%}", f"4-FPP, median {np.median(s['b'][s['b'] < 2]):.2f} Å from 2P5A", OCH)
        # ligand RMSD to the crystal poses, every independent draw
        ax = F.axin(fig, H, colx[2] + 0.30, yb + 0.30, wcol[2] - 0.30, ph - 0.25)
        bins = np.arange(0, 4.01, 0.1)
        for arr, col, lab_ in ((s["a"], F.BLUE, "ATP-site pose"), (s["b"], OCH, "lipid-pocket pose")):
            h, _ = np.histogram(arr[arr < 4.0], bins)
            ax.step(bins[:-1] + 0.05, np.where(h > 0, h, np.nan) / s["n"], where="mid", color=col, lw=1.1, label=lab_)
        ax.set_yscale("log")
        ax.set_ylim(1e-7, 1)
        ax.set_xlim(0, 4)
        F.tidy(ax, "4-FPP RMSD to crystal pose (Å)", "fraction of draws")
        if r == 0:
            ax.legend(fontsize=F.FS["legend"], frameon=False, loc="upper right", handlelength=1.2, borderaxespad=0.1)
        fig.text((colx[2] + 0.30) / F.W, 1 - yh / H, f"{s['n']:,} independent draws", fontsize=F.FS["legend"], va="top", ha="left", color=INK)
    # per-residue motion between crystals against the model RMSF of each cell
    F.letter(fig, H, 0.02, yC, "C")
    fig.text(0.30 / F.W, 1 - (yC + 0.01) / H, "Cα motion between the lipid-closed (1A9U) and lipid-open (3HVC) crystals, and the model RMSF",
             fontsize=F.FS["title"] - 1, ha="left", va="top")
    ps = {c: E.profile(c, None, rmsf_target=c) for c in ("p38_gg5", "p38_sb2_gg5")}
    lip = [(a + 3, b + 3) for a, b in E.TARGETS["p38_gg5"]["measure"]]
    M = max(np.nanmax(p["rmsf"]) for p in ps.values())
    ymax = max(np.nanmax(q["crystal"]) for q in ps.values())
    yb_c = H - (yC + 0.38 + ch)
    for k, (c, lab_) in enumerate((("p38_gg5", "model RMSF, 4-FPP (right)"), ("p38_sb2_gg5", "model RMSF, SB203580 + 4-FPP (right)"))):
        ax = F.axin(fig, H, 0.62 + k * 3.16, yb_c, 2.58, ch)
        F.per_residue(ax, dict(ps[c]), crystal_label="crystals", shade=lip, xl="residue (UniProt p38α numbering)",
                      rmsf_text=lab_, rmsf_frac=0.7 * float(np.nanmax(ps[c]["rmsf"]) / M), ymax=ymax)
        ax2 = fig.axes[-1]
        if k == 0:
            ax2.set_ylabel("")
        else:
            ax.set_ylabel("")
    # string-dragged energy along the ligand-free Tyr35 gate string (reusing case_figure_draw's drag loader, plotter and colours)
    F.letter(fig, H, 0.02, yD, "D")
    fig.text(0.30 / F.W, 1 - (yD + 0.01) / H, "Energy along the ligand-free gate string, dragged in ff14SB and AMARO",
             fontsize=F.FS["title"] - 1, ha="left", va="top")
    D_apo = C.load("p38_apo")
    path_apo = C.route_path(D_apo)
    prev_drag = C.DRAG_PANEL
    try:
        C.DRAG_PANEL = True
        drag = C.drag_along("p38_apo", "", path_apo)
    finally:
        C.DRAG_PANEL = prev_drag
    n_pts = len(path_apo["s"])
    s_pts = np.arange(n_pts, dtype=float)
    path_pts = {**path_apo, "s": s_pts}
    ax_d = F.axin(fig, H, 0.62, H - (yD + 0.28 + dh), 4.92, dh)
    ax_d.axhline(0.0, color="#dfe2dc", lw=0.5, zorder=1)
    for x_end in (0.0, float(n_pts - 1)):
        ax_d.axvline(x_end, color="#c9cdc6", lw=0.6, zorder=1)
    be_name = {"amber": "ff14SB/GAFF", "amaro": "AMARO"}
    for g in drag:
        st = C.DRAG_STYLE[g["backend"]]
        ax_d.fill_between(s_pts, g["lo"], g["hi"], where=np.isfinite(g["med"]), color=st["color"], alpha=0.18, lw=0, zorder=2)
        C.plot_along(ax_d, path_pts, g["med"], color=st["color"], lw=1.0, ls=st["ls"], zorder=3)
        end_v = float(g["med"][-1])
        ax_d.plot(s_pts[-1], end_v, "o", ms=2.6, color=st["color"], zorder=5, clip_on=False)
        sgn_v = f"{end_v:+.2f}".replace("-", "−")
        ax_d.annotate(f"{be_name[g['backend']]} ({g['n']} starts)\n{sgn_v} kcal/mol",
                      (s_pts[-1], end_v), xytext=(6, 0), textcoords="offset points",
                      ha="left", va="center", fontsize=F.FS["legend"], color=st["color"], linespacing=1.28, clip_on=False)
    ax_d.set_xlim(-1.2, float(n_pts - 1) + 0.8)
    ax_d.set_ylim(-6.4, 8.5)
    ax_d.set_xticks([0, 10, 20, 30, 40, 50, n_pts - 1])
    ax_d.set_yticks([-5, 0, 5])
    F.tidy(ax_d, "position along the string", r"$\Delta U$ (kcal/mol)")
    C.glyph(ax_d, 1.3, 7.35, "state", "1", size=F.FS["glyph"] - 1.2, z=6)
    ax_d.text(2.6, 7.35, "closed", fontsize=F.FS["legend"], ha="left", va="center", color=INK)
    ax_d.text(float(n_pts - 1) - 2.6, 7.35, "open", fontsize=F.FS["legend"], ha="right", va="center", color=INK)
    C.glyph(ax_d, float(n_pts - 1) - 1.3, 7.35, "state", "2", size=F.FS["glyph"] - 1.2, z=6)
    ax_d.text(9.5, 5.45, "dragged Tyr35 ring does not turn ($\\chi_1$ stays 54–70°),\nso the energy does not test the gate barrier",
              fontsize=F.FS["legend"], ha="left", va="top", color=INK, linespacing=1.25)
    path = F.save(fig, "p38_two_pocket", out)
    print(path)
    return path


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "prep"
    if cmd == "prep":
        prep(int(sys.argv[2]) if len(sys.argv) > 2 else 8)
    elif cmd == "draw":
        draw(Path(sys.argv[2]) if len(sys.argv) > 2 else None)

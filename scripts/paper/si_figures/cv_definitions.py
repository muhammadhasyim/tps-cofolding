#!/usr/bin/env python
"""Teaching figures of the SI section "Collective Variables" (29 Nov 2026).

The user on ``anc/si_cvs.tex``: "I would love that we have a panel using a real protein structure and mathematically
illustrate how these collective variables are defined, how they're calculated ... a mishmash of our usual protein
structure visualizations with mathematical symbols denoting how different kinds of mathematical terms are computed with
insets and zoom ins and zoom outs and dash boxes". Two figures, 6.5 in wide, in the family of ``sampling_pedagogy.py``
(CMU Serif, ticks 9.6 pt, labels 10.4 pt, lines >= 1.3 pt) with PyMOL renders in the ``perfect_viz`` look:

  fig_si_cv_protein.pdf   A  distance (chignolin, two generated structures)
                          B  radius of gyration (EF-Tu without nucleotide, compact and open)
                          C  RMSD after superposition (Src against the crystal 1Y57, in two steps)
  fig_si_cv_ligand.pdf    A  pose of a ligand (MAP2K1-FZC against the crystal 7XLP)
                          B  pocket distance (MAP2K1-FZC)
                          C  equivalent orderings and the soft minimum (SB203580 in p38alpha against 1A9U)
                          D  contact number (SB203580 in p38alpha)

The text inside the panels is kept terse on the user's instruction ("I'm not very wordy": the density of labels of the
Arrow-Potts SM figures, in our own look): a bold letter without a title, symbols on axes, one or two words or a symbol
per label, values beside the drawn object, each equation set once. The caption carries the description.

Every structure is a generated structure of the paper (the representatives of the case figures under
``outputs/analysis/landscape_states/structures``) and every number printed in a figure is computed here from the
coordinates by the definitions of ``si_cvs.tex``; ``numbers.json`` lists them (key ``printed``: the strings as they
appear in the figures) beside the values the sampler stored for the same structures. A close-up is the dashed box of
its whole view rendered again with the same camera (``zoom_view``), and nothing is written inside a close-up.

    PYTHONPATH=src:. nice .pixi/envs/default/bin/python -P scripts/paper/si_figures/cv_definitions.py [--stage compute render compose] [--only SCENE ...] [--out DIR] [--paper-figures DIR]

Outputs (default ``outputs/analysis/si_pedagogy_20261129/cv_definitions``): the two PDFs with PNG previews,
``numbers.json`` and ``renders/`` (the PyMOL layers and ``render.json`` with the camera of every render). The whole
run takes about half a minute; no structure is downloaded.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
OUT = REPO / "outputs/analysis/si_pedagogy_20261129/cv_definitions"
LS = REPO / "outputs/analysis/landscape_states/structures"
FS = {"tick": 9.6, "label": 10.4, "title": 10.4, "legend": 9.4, "letter": 12.5, "note": 9.4}
LW = {"line": 1.5, "thin": 1.3, "spine": 0.7, "lead": 0.7, "vec": 0.9}
W = 6.5
INK, GREY = "#222222", "#8a8a8a"
# the palette of perfect_viz (scripts/paper/perfect_look.py) and darker inks of the same hues for text and marks
SAGE, GOLD, SLATE, GHOST = "#779e7c", "#ddb53b", "#426595", "#d5dcd7"
SAGE_D, GOLD_D, SLATE_D = "#3d6b4f", "#946c00", "#2b4468"
XGREY = "#aab3ad"  # the crystal outside the measured set
BOLD = None

TAU = 0.1  # A, soft minimum over orderings
R0 = 3.5  # A, switching function
SITE_CUT, POCKET_CUT = 4.0, 6.0
SRC_A = ((186, 220), (241, 320), (354, 440))
SRC_M = ((221, 240), (321, 353))
SRC_OFFSET = 81  # c-Src number minus the residue number of the sampled construct
BACKBONE = ("N", "CA", "C", "O")
DPI = 450  # pixels per printed inch of a render


# ---------------------------------------------------------------------------------------------------------------------
# coordinates and the definitions of si_cvs.tex


def read_cif(path):
    """Heavy atoms of a structure in file order: rows (chain, residue number, residue name, atom name), coordinates."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.remove_hydrogens()
    rows, X = [], []
    for ch in st[0]:
        for res in ch:
            for a in res:
                rows.append((ch.name, res.seqid.num, res.name, a.name))
                X.append(a.pos.tolist())
    return rows, np.array(X, dtype=float)


def kabsch(P, Q):
    """The proper rotation R and the translation t that minimize sum |R p + t - q|^2 (first line of Eq. rmsd)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def span(parts):
    return [r for lo, hi in parts for r in range(lo, hi + 1)]


def resi_sel(res):
    """PyMOL ``resi`` list with runs joined."""
    res = sorted(res)
    runs, a = [], res[0]
    for x, y in zip(res, res[1:] + [None]):
        if y != x + 1:
            runs.append(f"{a}-{x}" if x > a else f"{a}")
            a = y
    return "resi " + "+".join(runs)


def calc_chignolin():
    out = {}
    for key, f in (("S1", "chignolin_S1.cif"), ("M", "chignolin_M.cif")):
        rows, X = read_cif(LS / f)
        at = {(r[1], r[3]): k for k, r in enumerate(rows)}
        n3, o7, o8 = X[at[(3, "N")]], X[at[(7, "O")]], X[at[(8, "O")]]
        out[key] = {"cif": str(LS / f), "N3": n3, "O7": o7, "O8": o8, "d7": float(np.linalg.norm(n3 - o7)),
                    "d8": float(np.linalg.norm(n3 - o8)), "ca": X[[at[(i, "CA")] for i in range(1, 11)]]}
    return out


def calc_src():
    rows, X = read_cif(LS / "kinase_S1.cif")
    ca = {r[1]: k for k, r in enumerate(rows) if r[3] == "CA"}
    A, M = span(SRC_A), span(SRC_M)
    ia, im = [ca[r] for r in A], [ca[r] for r in M]
    out = {"cif": str(LS / "kinase_S1.cif"), "A": A, "M": M, "x_A": X[ia], "x_M": X[im], "ref": {}}
    for pdb, f in (("2SRC", "kinase_dfg_in_native_x1.npz"), ("1Y57", "kinase_dfg_out_native_x1.npz")):
        z = np.load(REPO / "cache/bm_targets/pilot" / f)  # the crystal on the atoms of the sampled construct
        Y, mask = z["x1"][0].astype(float), z["atom_mask"][0] > 0.5
        assert mask[ia].all() and mask[im].all()
        R, t = kabsch(X[ia], Y[ia])
        dv = X[im] @ R.T + t - Y[im]
        out["ref"][pdb] = {"R": R, "t": t, "y_A": Y[ia], "y_M": Y[im], "moved_A": X[ia] @ R.T + t, "moved_M": X[im] @ R.T + t,
                           "disp": np.linalg.norm(dv, axis=1), "rmsd": float(np.sqrt((dv ** 2).sum(1).mean())),
                           "fit_rmsd_A": float(np.sqrt(((X[ia] @ R.T + t - Y[ia]) ** 2).sum(1).mean())),
                           "angle_deg": float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1)))),
                           "shift_A": float(np.linalg.norm(Y[ia].mean(0) - X[ia].mean(0)))}
    return out


def calc_eftu():
    out = {}
    for key in ("S1", "S3"):
        rows, X = read_cif(LS / f"cryptic_{key}.cif")
        c = X.mean(0)
        dist = np.linalg.norm(X - c, axis=1)
        out[key] = {"cif": str(LS / f"cryptic_{key}.cif"), "n": len(X), "centroid": c, "dist": dist,
                    "rg": float(np.sqrt((dist ** 2).mean())), "mean_dist": float(dist.mean()),
                    "rg_stored_convention": float(np.sqrt((dist ** 2).sum() / (len(X) + 9)))}  # nine padding rows on the centroid
    return out


def crystal_on_model(rows, cif, lig):
    """Crystal coordinates on the atoms of the model, as ``xtal_pose.build_xtal_reference`` maps them: residues by the
    crystal's label_seq at the offset that reproduces the residue names, atoms by name, first copy of the ligand."""
    import gemmi

    if str(cif).endswith(".gz"):
        st = gemmi.make_structure_from_block(gemmi.cif.read_string(gzip.open(cif, "rt").read()).sole_block())
    else:
        st = gemmi.read_structure(str(cif))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    chains, lig_xyz = {}, {}
    for ch in st[0]:
        for res in ch:
            if res.het_flag == "H":
                if res.name == lig and not lig_xyz:
                    lig_xyz = {a.name.upper(): np.array(a.pos.tolist()) for a in res}
                continue
            if res.label_seq:
                chains.setdefault(ch.name, {})[int(res.label_seq)] = (res.name, {a.name.upper(): np.array(a.pos.tolist()) for a in res})
    live = {r[1]: r[2] for r in rows if r[2] != lig}
    best = None
    for cn, residues in chains.items():
        for off in {ls - rs for ls in residues for rs in live}:
            matched = sum(1 for ls, (nm, _a) in residues.items() if live.get(ls - off) == nm)
            overlap = sum(1 for ls in residues if (ls - off) in live)
            if overlap and matched >= 0.9 * overlap and (best is None or (matched, cn, -abs(off)) > best):
                best = (matched, cn, -abs(off))
    _matched, cn, noff = best
    Y = {}
    for k, r in enumerate(rows):
        if r[2] == lig:
            if r[3].upper() in lig_xyz:
                Y[k] = lig_xyz[r[3].upper()]
        else:
            hit = chains[cn].get(r[1] - noff)
            if hit and r[3].upper() in hit[1]:
                Y[k] = hit[1][r[3].upper()]
    return Y, {"chain": cn, "label_seq_offset": -noff}


def calc_ligand(model, crystal, lig, perms_npz, pocket_ref=None):
    """Pose (Eq. rmsd with the site as A and the ligand as M, Eq. cv-softmin), pocket distance (Eq. cv-pocket) and
    contact number (Eq. coord) of one generated complex. ``pocket_ref``: coordinates of the reference pose on the atoms
    of the model (default: the crystal)."""
    rows, X = read_cif(LS / model)
    Y, info = crystal_on_model(rows, crystal, lig)
    isl = np.array([r[2] == lig for r in rows])
    L = np.flatnonzero(isl)
    assert all(k in Y for k in L)
    P = np.array(sorted(k for k in Y if not isl[k]))
    YP, YL = np.array([Y[k] for k in P]), np.array([Y[k] for k in L])
    dmin = np.linalg.norm(YP[:, None] - YL[None], axis=-1).min(1)
    site_res = sorted({rows[k][1] for k in P[dmin < SITE_CUT]})
    site = np.array([k for k in P if rows[k][1] in site_res and rows[k][3] in BACKBONE])
    Ys = np.array([Y[k] for k in site])
    R, t = kabsch(X[site], Ys)
    moved = X @ R.T + t
    z = np.load(perms_npz)
    perms = z["perms"]
    assert np.abs(Ys - z["site_ref"]).max() < 1e-6 and np.abs(YL - z["lig_ref"]).max() < 1e-6  # the sampler's reference
    rm = np.array([np.sqrt(((moved[L] - YL[p]) ** 2).sum(1).mean()) for p in perms])
    w = np.exp(-(rm - rm.min()) / TAU)
    w /= w.sum()
    best = int(np.argmin(rm))
    # pocket: residues with a heavy atom within 6 A of a ligand heavy atom in the reference pose
    if pocket_ref is None:
        pr_idx, pr_xyz, pr_lig = P, YP, YL
    else:
        pr_idx, pr_xyz, pr_lig = np.flatnonzero(~isl), pocket_ref[~isl], pocket_ref[isl]
    d6 = np.linalg.norm(pr_xyz[:, None] - pr_lig[None], axis=-1).min(1)
    pocket_res = sorted({rows[k][1] for k in pr_idx[d6 <= POCKET_CUT]})
    pocket_heavy = np.array([k for k, r in enumerate(rows) if not isl[k] and r[1] in pocket_res])
    pocket_ca = np.array([k for k in pocket_heavy if rows[k][3] == "CA"])
    cL, cP = X[L].mean(0), X[pocket_ca].mean(0)
    rij = np.linalg.norm(X[L][:, None] - X[pocket_heavy][None], axis=-1)
    sw = 1.0 / (1.0 + (rij / R0) ** 6)
    return {"cif": str(LS / model), "rows": rows, "X": X, "Y": Y, "lig_idx": L, "site_res": site_res, "site_idx": site,
            "site_ref": Ys, "lig_ref": YL, "R": R, "t": t, "moved": moved, "perms": perms, "rmsd_pi": rm, "w_pi": w, "best": best,
            "rmsd_soft": float((w * rm).sum()), "rmsd_min": float(rm.min()),
            "fit_rmsd_site": float(np.sqrt(((moved[site] - Ys) ** 2).sum(1).mean())),
            "disp": np.linalg.norm(moved[L] - YL[perms[best]], axis=1), "pocket_res": pocket_res, "pocket_heavy": pocket_heavy,
            "pocket_ca": pocket_ca, "cL": cL, "cP": cP, "d_pocket": float(np.linalg.norm(cL - cP)), "rij": rij, "switch": sw,
            "n_c": float(sw.sum()), "crystal_chain": info}


def calc_all():
    D = {"chignolin": calc_chignolin(), "src": calc_src(), "eftu": calc_eftu()}
    mek_ref = REPO / "cache/xtal_refs/hero_mek1_fzc_7xlp/reference.npz"
    for key in ("S1", "S2"):
        D[f"mek1_{key}"] = calc_ligand(f"mek1_{key}.cif", REPO / "data/external/hero/7XLP.cif", "FZC", mek_ref)
    # p38alpha-SB203580: the pose against the crystal 1A9U; the pocket of the pocket distance and of the contact number
    # from the reference pose of the sampler (its heavy atoms are the first rows of the cached array, in model order)
    rows, _x = read_cif(LS / "1a9u_S1.cif")
    holo = np.load(REPO / "cache/bm_targets/mdd/1a9u_native_x1.npz")["x1"][0].astype(float)[:len(rows)]
    D["p38_S1"] = calc_ligand("1a9u_S1.cif", REPO / "cache/sucos/pdb/1A9U.cif.gz", "SB2",
                              REPO / "cache/xtal_refs/mdd_1a9u_sb2/reference.npz", pocket_ref=holo)
    return D


#: what the sampler stored for the same structures (``outputs/analysis/landscape_states/*_structures.json``, ``ident.cv``;
#: lengths there are in nm for all but the crystal-pose variable)
STORED = {"chignolin": ("chignolin_mis", "S1"), "src": ("kinase", "S1"), "eftu_S1": ("cryptic", "S1"), "eftu_S3": ("cryptic", "S3"),
          "mek1_S1": ("mek1", "S1"), "mek1_S2": ("mek1", "S2"), "p38_S1": ("1a9u", "S1")}


def stored_values():
    out = {}
    for key, (t, mark) in STORED.items():
        doc = json.loads((REPO / f"outputs/analysis/landscape_states/{t}_structures.json").read_text())
        m = next(m for m in doc["marks"] if m["key"] == mark)
        out[key] = {"cell": m["ident"]["cell"], "round": m["ident"]["round"], "walker": m["ident"]["walker"], **m["ident"]["cv"]}
    return out


def numbers(D):
    S = stored_values()
    c, s, e = D["chignolin"], D["src"], D["eftu"]
    n = {"chignolin": {k: {"d_Asp3N_Gly7O": c[k]["d7"], "d_Asp3N_Thr8O": c[k]["d8"]} for k in c},
         "src": {pdb: {k: s["ref"][pdb][k] for k in ("rmsd", "fit_rmsd_A", "angle_deg", "shift_A")} |
                 {"max_displacement": float(s["ref"][pdb]["disp"].max()), "n_A": len(s["A"]), "n_M": len(s["M"])} for pdb in s["ref"]},
         "eftu": {k: {"n_atoms": e[k]["n"], "rg": e[k]["rg"], "mean_distance": e[k]["mean_dist"],
                      "rg_with_nine_padding_rows": e[k]["rg_stored_convention"]} for k in e}}
    for key in ("mek1_S1", "mek1_S2", "p38_S1"):
        d = D[key]
        n[key] = {"site_residues": d["site_res"], "n_site_atoms": int(len(d["site_idx"])), "n_ligand_atoms": int(len(d["lig_idx"])),
                  "fit_rmsd_site": d["fit_rmsd_site"], "rmsd_per_ordering": d["rmsd_pi"].tolist(), "weights": d["w_pi"].tolist(),
                  "rmsd_soft_minimum": d["rmsd_soft"], "rmsd_smallest": d["rmsd_min"], "excess_of_soft_minimum": d["rmsd_soft"] - d["rmsd_min"],
                  "max_atom_displacement": float(d["disp"].max()), "pocket_residues": d["pocket_res"],
                  "n_pocket_residues": len(d["pocket_res"]), "n_pocket_heavy_atoms": int(len(d["pocket_heavy"])),
                  "d_pocket": d["d_pocket"], "n_pairs": int(d["rij"].size), "n_c": d["n_c"],
                  "pairs_within_r0": int((d["rij"] <= R0).sum()), "n_c_from_pairs_within_r0": float(d["switch"][d["rij"] <= R0].sum()),
                  "n_c_from_pairs_beyond_10A": float(d["switch"][d["rij"] > 10].sum())}
    n["stored_by_sampler"] = S
    m, p = D["mek1_S2"], D["p38_S1"]
    n["printed"] = {
        "protein A": {"folded, Gly7 O": f"{c['S1']['d7']:.1f} Å", "folded, Thr8 O": f"{c['S1']['d8']:.1f} Å",
                      "misfolded, to Gly7 O": f"{c['M']['d7']:.1f} Å", "misfolded, to Thr8 O": f"{c['M']['d8']:.1f} Å"},
        "protein B": {"compact R_g": f"{e['S1']['rg']:.1f} Å", "open R_g": f"{e['S3']['rg']:.1f} Å"},
        "protein C": {"RMSD": f"{s['ref']['1Y57']['rmsd']:.1f} Å", "bars": "the 53 displacements of ref 1Y57, 'disp'"},
        "ligand A": {"RMSD 7XLP FZC": f"{m['rmsd_soft']:.2f} Å"},
        "ligand B": {"distance of the two centroids": f"{m['d_pocket']:.2f} Å"},
        "ligand C": {"pi_1": f"{p['rmsd_pi'][0]:.2f} Å", f"pi_{p['best'] + 1}": f"{p['rmsd_pi'][p['best']]:.2f} Å",
                     "weights printed": {f"pi_{q + 1}": f"{w:.2f}" for q, w in enumerate(p["w_pi"]) if w >= 0.005},
                     "RMSD^R_L (soft minimum)": f"{p['rmsd_soft']:.2f} Å"},
        "ligand D": {"N_c": f"{p['n_c']:.1f}", "pairs drawn (r_ij <= 4 A)": int((p["rij"] <= 4.0).sum())}}
    return n


# ---------------------------------------------------------------------------------------------------------------------
# PyMOL scenes

cmd = rpi = st = None
SHOTS: dict = {}


def start_pymol(out):
    global cmd, rpi, st
    import pymol
    from pymol import cmd as _cmd

    from scripts.paper import perfect_look
    from scripts.progress_report import inset_style as _st
    from scripts.progress_report import render_paper_insets as _rpi

    pymol.finish_launching(["pymol", "-qc"])
    cmd, rpi, st = _cmd, _rpi, _st
    rpi.cmd, rpi.OUT, rpi.TMP = cmd, out / "renders", out / "renders/layers"
    rpi.TMP.mkdir(parents=True, exist_ok=True)
    perfect_look.install(st)


def reset(smooth_loops=True):
    rpi.reset()
    for name, col in (("xgrey", XGREY), ("ligghost", "#a9b3ad"), ("slate_d", SLATE_D), ("gold_d", GOLD_D), ("sage_d", SAGE_D)):
        cmd.set_color(name, st.rgb(col))
    if not smooth_loops:
        cmd.set("cartoon_smooth_loops", 0)


def move(obj, R, t):
    """x -> R x + t on every atom of an object."""
    X = np.asarray(cmd.get_coords(obj), dtype=float)
    cmd.load_coords((X @ np.asarray(R).T + np.asarray(t)).tolist(), obj)


def frame_view(right, up, origin, height):
    """A PyMOL view whose screen axes are ``right`` and ``up`` (model space), centred on ``origin``, showing ``height`` A."""
    right = np.asarray(right, float) / np.linalg.norm(right)
    up = np.asarray(up, float)
    up = up - (up @ right) * right
    up /= np.linalg.norm(up)
    m = np.stack([right, up, np.cross(right, up)], axis=1)
    d = height / (2.0 * np.tan(np.radians(st.FOV / 2.0)))
    return list(m.flatten()) + [0.0, 0.0, -d] + [float(v) for v in origin] + [max(1.0, d - 160.0), d + 160.0, cmd.get_view()[17]]


def zoom_view(view, size, box):
    """The same camera enlarged on the pixel box (left, top, right, bottom) of a render of ``size``: a true zoom."""
    Wp, Hp = size
    l, t, r, b = box
    v = list(view)
    d0 = abs(v[11])
    h = 2.0 * d0 * np.tan(np.radians(st.FOV / 2.0))
    w = h * Wp / Hp
    cx, cy = ((l + r) / 2.0 / Wp - 0.5) * w, (0.5 - (t + b) / 2.0 / Hp) * h
    d1 = d0 * (b - t) / Hp
    v[9], v[10], v[11] = v[9] - cx, v[10] - cy, -d1
    v[15], v[16] = max(1.0, v[15] - (d0 - d1)), v[16] - (d0 - d1)
    return v


def px_per_A(view, size):
    return size[1] / (2.0 * abs(view[11]) * np.tan(np.radians(st.FOV / 2.0)))


def box_around(points, view, size, pad_A, aspect):
    """Pixel box around projected points, padded, widened to the aspect ratio (width / height) of its slot."""
    xy = st.project(np.asarray(points), view, *size)
    pad = pad_A * px_per_A(view, size)
    l, t, r, b = xy[:, 0].min() - pad, xy[:, 1].min() - pad, xy[:, 0].max() + pad, xy[:, 1].max() + pad
    w, h = r - l, b - t
    if w / h < aspect:
        l, r = (l + r) / 2 - aspect * h / 2, (l + r) / 2 + aspect * h / 2
    else:
        t, b = (t + b) / 2 - w / aspect / 2, (t + b) / 2 + w / aspect / 2
    return [float(l), float(t), float(r), float(b)]


def shot(stem, view, size, **layers):
    png = rpi.render(stem, view, size, **layers)
    SHOTS[stem] = {"png": str(png), "size": list(size), "view": [float(v) for v in view]}
    print("  rendered", stem, size, flush=True)
    return png


def pca_axes(V):
    """Principal axes (rows, largest first) of a set of vectors about their mean."""
    return np.linalg.svd(V - V.mean(0), full_matrices=False)[2]


def px(inches):
    return int(round(inches * DPI))


# slots (inches) that the renders fill; compose() lays the figures out with the same numbers
SLOT = {"chig": (1.45, 1.45), "eftu": (1.50, 1.45), "src_small": (1.25, 0.98), "src_whole": (2.05, 2.20), "src_zoom": (2.32, 2.20),
        "mek_zoom": (1.62, 1.62), "mek_whole": (1.35, 1.62), "mek_pocket": (1.62, 1.62), "sb2": (1.55, 1.08),
        "p38_whole": (1.30, 1.55), "p38_zoom": (2.05, 1.55)}
MEK_TILT = 35.0  # degrees: the camera of the MAP2K1 row leans off the normal of the ligand, towards the plane of the two centroids


def fit_view(right, up, pts, aspect, pad=2.0, height=None):
    """A view with the given screen axes that holds ``pts`` (centred on their extent), for a slot of ``aspect`` = width / height."""
    right = np.asarray(right, float) / np.linalg.norm(right)
    up = np.asarray(up, float) - (np.asarray(up, float) @ right) * right
    up /= np.linalg.norm(up)
    z = np.cross(right, up)
    a, b = pts @ right, pts @ up
    origin = (a.max() + a.min()) / 2 * right + (b.max() + b.min()) / 2 * up + (pts @ z).mean() * z
    need = max(b.max() - b.min() + 2 * pad, (a.max() - a.min() + 2 * pad) / aspect)
    return frame_view(right, up, origin, need if height is None else height), need


def zoom_shot(stem, view, size, box, slot, **layers):
    """The pixel box of a whole view rendered again as a close-up of ``slot`` height: the same camera, enlarged."""
    k = px(SLOT[slot][1]) / (box[3] - box[1])
    zsize = (int(round((box[2] - box[0]) * k)), int(round((box[3] - box[1]) * k)))
    return shot(stem, zoom_view(view, size, box), zsize, **layers)


def scene_chignolin(D):
    c = D["chignolin"]
    reset(smooth_loops=False)
    rpi.load(c["S1"]["cif"], "s1")
    rpi.load(c["M"]["cif"], "mis")
    R, t = kabsch(c["M"]["ca"], c["S1"]["ca"])
    move("mis", R, t)
    cmd.orient("s1 and name CA")
    m = np.array(cmd.get_view()[:9]).reshape(3, 3)
    size = (px(SLOT["chig"][0]), px(SLOT["chig"][1]))
    # the hairpin in the plane of the page, turn up; one camera and one scale for both structures
    turn = c["S1"]["ca"][4:7].mean(0) - c["S1"]["ca"][[0, 9]].mean(0)
    right = np.cross(turn, m[:, 2])
    need = max(fit_view(right, turn, np.asarray(cmd.get_coords(obj), float), size[0] / size[1], pad=1.2)[1] for obj in ("s1", "mis"))
    for key, obj in (("S1", "s1"), ("M", "mis")):
        view, _h = fit_view(right, turn, np.asarray(cmd.get_coords(obj), float), size[0] / size[1], height=need)
        shot(f"chig_{key}", view, size, under=[(f"{obj}", "cartoon", "sage")],
             top=[(f"{obj} and name N+CA+C+O", "sticks", "el:sage"), (f"{obj} and resi 2+9 and not name N+C+O", "sticks", "ligghost")],
             under_alpha=0.55)
    SHOTS["chig_M"]["move"] = {"R": np.asarray(R).tolist(), "t": np.asarray(t).tolist()}


def scene_eftu(D):
    e = D["eftu"]
    reset()
    rpi.load(e["S1"]["cif"], "m0")
    rpi.load(e["S3"]["cif"], "cur")
    core, dom1 = "name CA and resi 211-403", "resi 1-210"
    X0 = np.asarray(cmd.get_coords("cur"), float)
    rpi.fit(f"cur and ({core})", f"m0 and ({core})")
    R, t = kabsch(X0, np.asarray(cmd.get_coords("cur"), float))  # the rigid motion PyMOL applied
    # the camera of the nucleotide-free figure of the main text: the swing of domain I in the plane of the page
    cmd.orient("m0 and polymer")
    rpi.in_plane(rpi.centroid(f"m0 and name CA and {dom1}"), rpi.centroid(f"cur and name CA and {dom1}"))
    m = np.array(cmd.get_view()[:9]).reshape(3, 3)
    size = (px(SLOT["eftu"][0]), px(SLOT["eftu"][1]))
    need = 0.0  # one scale for both structures
    for obj in ("m0", "cur"):
        need = max(need, fit_view(m[:, 0], m[:, 1], np.asarray(cmd.get_coords(obj), float), size[0] / size[1], pad=1.5)[1])
    for key, obj, mv in (("S1", "m0", None), ("S3", "cur", (R, t))):
        view = fit_view(m[:, 0], m[:, 1], np.asarray(cmd.get_coords(obj), float), size[0] / size[1], height=need)[0]
        shot(f"eftu_{key}", view, size, top=[(f"{obj} and polymer", "cartoon", "sage")])
        if mv is not None:
            SHOTS[f"eftu_{key}"]["move"] = {"R": np.asarray(mv[0]).tolist(), "t": np.asarray(mv[1]).tolist()}


def scene_src(D):
    s = D["src"]
    ref = s["ref"]["1Y57"]
    dom = "resi 186-440"
    selA, selM = resi_sel(s["A"]), resi_sel(s["M"])
    reset()
    rpi.load(s["cif"], "raw")
    cmd.remove(f"raw and not ({dom})")
    cmd.create("mod", "raw")
    move("mod", ref["R"], ref["t"])
    cmd.load(str(LS / "experimental/1Y57.cif"), "xt")
    cmd.remove("xt and not (chain A and polymer)")
    cmd.remove("xt and hydro")
    cmd.alter("xt", f"resi=str(int(resi)-{SRC_OFFSET})")
    cmd.sort("xt")
    cmd.remove(f"xt and not ({dom})")
    # the deposited crystal is the reference of the sampler, and the moved model reproduces the variable
    ym = np.array([cmd.get_coords(f"xt and name CA and resi {r}")[0] for r in s["M"]], float)
    xm = np.array([cmd.get_coords(f"mod and name CA and resi {r}")[0] for r in s["M"]], float)
    assert np.abs(ym - ref["y_M"]).max() < 2e-3, np.abs(ym - ref["y_M"]).max()
    assert abs(np.sqrt(((xm - ym) ** 2).sum(1).mean()) - ref["rmsd"]) < 2e-3
    # camera: the displacements of the measured atoms in the plane of the page, the measured set towards the viewer
    ax = pca_axes(ref["moved_M"] - ref["y_M"])
    zdir = ax[2]
    cen = np.vstack([ref["y_A"], ref["y_M"]]).mean(0)
    if (np.vstack([ref["y_M"], ref["moved_M"]]).mean(0) - cen) @ zdir < 0:
        zdir = -zdir
    right = ax[0]
    up = np.cross(zdir, right)
    whole = (px(SLOT["src_whole"][0]), px(SLOT["src_whole"][1]))
    ca = {o: np.asarray(cmd.get_coords(f"{o} and name CA"), float) for o in ("mod", "xt", "raw")}
    view, height = fit_view(right, up, np.vstack([ca["mod"], ca["xt"]]), whole[0] / whole[1], pad=1.5)
    items_x = [(f"mod and {selA}", "cartoon", "sage"), (f"mod and {selM}", "cartoon", "gold")]
    shot("src_sup", view, whole, under=[(f"xt and {selA}", "cartoon", "xgrey")], top=items_x + [(f"xt and {selM}", "cartoon", "slate")],
         under_alpha=0.9)
    box = box_around(np.vstack([ref["y_M"], ref["moved_M"]]), view, whole, 2.2, SLOT["src_zoom"][0] / SLOT["src_zoom"][1])
    SHOTS["src_sup"]["box"] = box
    zoom_shot("src_zoom", view, whole, box, "src_zoom",
              under=[(f"xt and {selA}", "cartoon", "xgrey"), (f"mod and {selA}", "cartoon", "sage")],
              top=[(f"mod and {selM}", "cartoon", "gold"), (f"xt and {selM}", "cartoon", "slate")], under_alpha=0.30)
    # the two structures alone, each in the frame in which it is stored, seen with the same camera at one scale
    small = (px(SLOT["src_small"][0]), px(SLOT["src_small"][1]))
    hs = max(fit_view(right, up, ca[o], small[0] / small[1], pad=1.5)[1] for o in ("raw", "xt"))
    shot("src_x", fit_view(right, up, ca["raw"], small[0] / small[1], height=hs)[0], small,
         top=[(f"raw and {selA}", "cartoon", "sage"), (f"raw and {selM}", "cartoon", "gold")])
    shot("src_y", fit_view(right, up, ca["xt"], small[0] / small[1], height=hs)[0], small,
         top=[(f"xt and {selA}", "cartoon", "xgrey"), (f"xt and {selM}", "cartoon", "slate")])


def crystal_copy(name, src, rows, Y):
    """A copy of a model object that holds the crystal coordinates of the atoms the crystal resolves."""
    cmd.create(name, src)
    lut = {(rows[k][2], str(rows[k][1]), rows[k][3]): tuple(float(v) for v in Y[k]) for k in Y}
    cmd.alter(name, "b = 1.0 if (resn, resi, name) in lut else 0.0", space={"lut": lut})
    cmd.remove(f"{name} and b < 0.5")
    cmd.alter_state(1, name, "(x, y, z) = lut[(resn, resi, name)]", space={"lut": lut})
    cmd.dss(name)


def open_side(z, lig, prot, radius=7.0):
    """+1 or -1: the side of the ligand along ``z`` with fewer protein atoms in front of it."""
    v = prot - lig.mean(0)
    along = v @ z
    near = np.linalg.norm(v - np.outer(along, z), axis=1) < radius
    return 1.0 if (along[near] > 0).sum() <= (along[near] < 0).sum() else -1.0


def ligand_camera(lig, prot, keep=None, tilt=0.0):
    """Screen axes that show a ligand flat, long axis across, from its more open side. With ``keep`` (a vector) the line of
    sight leans by ``tilt`` degrees off the normal of the ligand, away from that vector, which brings it into the page."""
    ax = pca_axes(lig)
    z = ax[2] * open_side(ax[2], lig, prot)
    if keep is not None and tilt:
        u = np.asarray(keep, float) / np.linalg.norm(keep)
        perp = u - (u @ z) * z
        perp /= np.linalg.norm(perp)
        a = np.radians(tilt)
        z = np.cos(a) * z - np.sign(u @ z) * np.sin(a) * perp
    right = ax[0] - (ax[0] @ z) * z
    right /= np.linalg.norm(right)
    return right, np.cross(z, right)


def scene_mek(D):
    d = D["mek1_S2"]
    rows, L = d["rows"], d["lig_idx"]
    isl = np.zeros(len(rows), bool)
    isl[L] = True
    reset()
    rpi.load(d["cif"], "mod")
    crystal_copy("xt", "mod", rows, d["Y"])
    move("mod", d["R"], d["t"])
    lig_m = np.asarray(cmd.get_coords("mod and not polymer"), float)
    assert abs(np.sqrt(((np.sort(lig_m, 0) - np.sort(d["moved"][L], 0)) ** 2).sum(1).mean())) < 2e-3
    both = np.vstack([d["moved"][L], d["lig_ref"]])
    cL, cP = d["moved"][L].mean(0), d["moved"][d["pocket_ca"]].mean(0)
    right, up = ligand_camera(both, d["moved"][~isl], keep=cL - cP, tilt=MEK_TILT)
    whole = (px(SLOT["mek_whole"][0]), px(SLOT["mek_whole"][1]))
    ca = np.array([d["moved"][k] for k, r in enumerate(rows) if r[3] == "CA"])
    view, _h = fit_view(right, up, ca, whole[0] / whole[1], pad=2.5)
    site = resi_sel(d["site_res"])
    cmd.set_bond("stick_radius", 0.55, "mod and not polymer")
    shot("mek_whole", view, whole, under=[("mod and polymer", "cartoon", "sage")], top=[("mod and not polymer", "sticks", "gold")])
    near = "mod and polymer and (byres (mod and polymer within 14 of (mod and not polymer)))"
    cmd.set_bond("stick_radius", 0.24, "(mod or xt) and not polymer")
    cmd.set_bond("stick_radius", 0.13, "mod and polymer")
    # close-up of the pose: the ligand in both poses and the backbone of the site
    box = box_around(both, view, whole, 3.4, SLOT["mek_zoom"][0] / SLOT["mek_zoom"][1])
    SHOTS["mek_whole"]["box_pose"] = box
    zoom_shot("mek_zoom", view, whole, box, "mek_zoom", under=[(near, "cartoon", "sage")],
              ghost=[(f"mod and polymer and {site} and name N+CA+C+O", "sticks", "sage")],
              top=[("xt and not polymer", "sticks", "slate"), ("mod and not polymer", "sticks", "gold")], under_alpha=0.22, ghost_alpha=0.95)
    # close-up of the pocket: the ligand of the model among the C-alpha atoms of the pocket residues
    pts = np.vstack([d["moved"][L], d["moved"][d["pocket_ca"]]])
    box = box_around(pts, view, whole, 1.6, SLOT["mek_pocket"][0] / SLOT["mek_pocket"][1])
    SHOTS["mek_whole"]["box_pocket"] = box
    zoom_shot("mek_pocket", view, whole, box, "mek_pocket", under=[(near, "cartoon", "sage")],
              top=[("mod and not polymer", "sticks", "gold")], under_alpha=0.22)


def scene_p38(D):
    d = D["p38_S1"]
    rows, L = d["rows"], d["lig_idx"]
    isl = np.zeros(len(rows), bool)
    isl[L] = True
    reset()
    rpi.load(d["cif"], "mod")
    crystal_copy("xt", "mod", rows, d["Y"])
    move("mod", d["R"], d["t"])
    # the two poses of the ligand alone, seen flat
    both = np.vstack([d["moved"][L], d["lig_ref"]])
    right, up = ligand_camera(both, d["moved"][~isl])
    size = (px(SLOT["sb2"][0]), px(SLOT["sb2"][1]))
    cmd.set_bond("stick_radius", 0.20, "(mod or xt) and not polymer")
    shot("sb2", fit_view(right, up, both, size[0] / size[1], pad=1.4)[0], size,
         top=[("xt and not polymer", "sticks", "slate"), ("mod and not polymer", "sticks", "gold")])
    # the whole kinase and the close-up of the contacts
    whole = (px(SLOT["p38_whole"][0]), px(SLOT["p38_whole"][1]))
    ca = np.array([d["moved"][k] for k, r in enumerate(rows) if r[3] == "CA"])
    view, _h = fit_view(right, up, ca, whole[0] / whole[1], pad=2.5)
    cmd.set_bond("stick_radius", 0.55, "mod and not polymer")
    shot("p38_whole", view, whole, under=[("mod and polymer", "cartoon", "sage")], top=[("mod and not polymer", "sticks", "gold")])
    box = box_around(d["moved"][L], view, whole, 4.4, SLOT["p38_zoom"][0] / SLOT["p38_zoom"][1])
    SHOTS["p38_whole"]["box"] = box
    pocket = resi_sel(d["pocket_res"])
    cmd.set_bond("stick_radius", 0.24, "mod and not polymer")
    cmd.set_bond("stick_radius", 0.11, "mod and polymer")
    zoom_shot("p38_zoom", view, whole, box, "p38_zoom", under=[(f"mod and polymer and {pocket}", "cartoon", "sage")],
              ghost=[(f"mod and polymer and {pocket}", "sticks", "sage")], top=[("mod and not polymer", "sticks", "gold")],
              under_alpha=0.18, ghost_alpha=0.60)


SCENES = {"chignolin": scene_chignolin, "eftu": scene_eftu, "src": scene_src, "mek": scene_mek, "p38": scene_p38}


def render(D, out, only=None):
    global SHOTS
    doc = out / "renders/render.json"
    SHOTS = json.loads(doc.read_text()) if doc.exists() else {}
    start_pymol(out)
    for name, fn in SCENES.items():
        if only and name not in only:
            continue
        print("scene", name, flush=True)
        fn(D)
        doc.write_text(json.dumps(SHOTS, indent=1))
    from scripts.paper import perfect_look

    perfect_look.uninstall(st)


# ---------------------------------------------------------------------------------------------------------------------
# the figures

C7, C8 = SLATE_D, "#b3401e"  # the two distances of chignolin
RMS = "#b3401e"  # a root mean square marked on a plot
LEAD = "0.35"


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.paper import case_figure_draw as C

    C.style(plt)
    global BOLD
    from matplotlib import font_manager as fm

    bold = Path.home() / ".local/share/fonts/cmu/cmunbx.otf"
    BOLD = fm.FontProperties(fname=str(bold), size=FS["letter"]) if bold.exists() else fm.FontProperties(weight="bold")
    plt.rcParams.update({"axes.linewidth": LW["spine"], "xtick.major.width": LW["spine"], "ytick.major.width": LW["spine"],
                         "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.labelsize": FS["tick"],
                         "ytick.labelsize": FS["tick"], "axes.labelsize": FS["label"], "legend.fontsize": FS["legend"],
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": FS["tick"]})
    return plt


class Page:
    """A figure laid out in inches from its bottom-left corner."""

    def __init__(self, plt, height):
        self.H = height
        self.fig = plt.figure(figsize=(W, height))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / W, y / self.H, w / W, h / self.H], **kw)

    def letter(self, x, y, s, title=""):
        self.fig.text(x / W, y / self.H, s, fontproperties=BOLD, va="baseline", ha="left", color=INK)
        if title:
            self.fig.text((x + 0.24) / W, y / self.H, title, fontsize=FS["title"], va="baseline", ha="left", color=INK)

    def text(self, x, y, s, **kw):
        kw = {"fontsize": FS["note"], "color": INK, "ha": "left", "va": "baseline", **kw}
        return self.fig.text(x / W, y / self.H, s, **kw)

    def width(self, s, **kw):
        """Printed width (inches) of a text."""
        t = self.text(0, 0, s, **kw)
        w = t.get_window_extent(self.fig.canvas.get_renderer()).width / self.fig.dpi
        t.remove()
        return w

    def key(self, x, y, items, gap=0.16):
        """A row of key entries (kind, colour, text); kind is 'line', 'dash', 'dot', 'ring', 'diamond' or 'thin'."""
        from matplotlib.lines import Line2D

        for kind, col, s in items:
            yy = (y + 0.045) / self.H
            if kind in ("line", "thin", "dash"):
                self.fig.add_artist(Line2D([x / W, (x + 0.20) / W], [yy, yy], color=col, lw={"line": 3.2, "thin": LW["vec"], "dash": 1.3}[kind],
                                           ls=(0, (3, 2)) if kind == "dash" else "-", solid_capstyle="round"))
                x += 0.26
            else:
                mk = {"dot": dict(marker="o", ms=4.6, mfc=col, mec=INK, mew=0.6), "ring": dict(marker="o", ms=5.6, mfc="white", mec=col, mew=1.3),
                      "diamond": dict(marker="D", ms=4.6, mfc=col, mec=INK, mew=0.6)}[kind]
                self.fig.add_artist(Line2D([(x + 0.05) / W], [yy], ls="", **mk))
                x += 0.14
            self.text(x, y, s)
            x += self.width(s) + gap
        return x

    def save(self, path):
        from scripts.paper.prx_figures.evals import truetype_fonts

        self.fig.savefig(path, dpi=DPI)  # the renders are embedded at their own resolution
        self.fig.savefig(path.with_suffix(".png"), dpi=170)
        # CMU Serif is embedded as CFF under a TrueType declaration, which pdf.js (Overleaf) misreads: re-embed as TrueType
        truetype_fonts.fix(str(path))


def halo(width=2.4):
    import matplotlib.patheffects as pe

    return [pe.withStroke(linewidth=width, foreground="white")]


def proj(shot, pts):
    from scripts.progress_report import inset_style as IS

    return IS.project(np.atleast_2d(np.asarray(pts, float)), shot["view"], *shot["size"])


def scale_of(shot):
    """Pixels of a render per angstrom."""
    return shot["size"][1] / (2.0 * abs(shot["view"][11]) * np.tan(np.radians(20.0 / 2.0)))


def show(pg, x, y, w, h, shot, frame=False):
    """A render in a slot (inches), on axes in its pixel coordinates."""
    from PIL import Image

    im = Image.open(shot["png"]).convert("RGBA")
    bg = Image.new("RGBA", im.size, "white")
    bg.alpha_composite(im)
    ax = pg.ax(x, y, w, h)
    Wp, Hp = shot["size"]
    ax.imshow(np.asarray(bg.convert("RGB")), extent=(0, Wp, Hp, 0), interpolation="lanczos", aspect="auto", zorder=0)
    ax.set_xlim(0, Wp)
    ax.set_ylim(Hp, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_visible(frame)
        sp.set_linewidth(0.8)
        sp.set_color("0.25")
    return ax


def dashed_box(ax, box, **kw):
    from matplotlib.patches import Rectangle

    l, t, r, b = box
    ax.add_patch(Rectangle((l, t), r - l, b - t, fill=False, ec=INK, lw=0.9, ls=(0, (3, 2)), zorder=6, **kw))


def link(pg, ax_box, box, ax_frame, side):
    """Two thin lines from a dashed box to the frame that enlarges it, which lies on ``side`` of the box."""
    from matplotlib.patches import ConnectionPatch

    l, t, r, b = box
    pairs = {"right": (((r, t), (0, 1)), ((r, b), (0, 0))), "left": (((l, t), (1, 1)), ((l, b), (1, 0)))}[side]
    for a, c in pairs:
        pg.fig.add_artist(ConnectionPatch(xyA=a, coordsA=ax_box.transData, xyB=c, coordsB=ax_frame.transAxes, color=LEAD, lw=LW["lead"], zorder=1))


def step_mark(pg, x, y, n):
    """A circled step number, baseline at y."""
    pg.fig.text(x / W, (y + 0.035) / pg.H, str(n), fontsize=FS["note"] - 0.4, ha="center", va="center", color=INK,
                bbox=dict(boxstyle="circle,pad=0.14", fc="white", ec=INK, lw=0.7))


def moved(shot, x):
    """Coordinates in the frame of a render whose object was moved rigidly."""
    if "move" not in shot:
        return np.asarray(x, float)
    return np.atleast_2d(x) @ np.array(shot["move"]["R"]).T + np.array(shot["move"]["t"])


def leader(ax, text, xy, xytext, ha="left", va="center", color=INK, fontsize=None, shrink=3.2, **kw):
    """A label in the margin of a view, joined to its point by a thin line."""
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fontsize or FS["note"], ha=ha, va=va, color=color, zorder=9, annotation_clip=False,
                arrowprops=dict(arrowstyle="-", color=LEAD, lw=LW["lead"], shrinkA=1.5, shrinkB=shrink), path_effects=halo(), **kw)


def nearest(points, target):
    """The projected point nearest a target pixel."""
    points = np.asarray(points)
    return points[np.argmin(np.linalg.norm(points - np.asarray(target), axis=1))]


def fig_protein(plt, D, S, out):
    from matplotlib.patches import Circle, FancyArrowPatch

    c, e, s = D["chignolin"], D["eftu"], D["src"]
    H = 6.70
    pg = Page(plt, H)
    yT = H - 0.33

    # ---- A: the distance between two named atoms
    pg.letter(0.10, yT, "A")
    pg.text(0.42, yT, r"$d_{a\mathrm{–}b}(\mathbf{x})=\Vert\mathbf{x}_a-\mathbf{x}_b\Vert$", fontsize=FS["label"])
    pg.text(3.22, yT, "chignolin", ha="right")
    cw, ch = SLOT["chig"]
    y0 = yT - 0.13 - ch
    tags = {"S1": "folded", "M": "misfolded"}
    for i, key in enumerate(("S1", "M")):
        sh = S[f"chig_{key}"]
        x0 = 0.28 + i * (cw + 0.14)
        ax = show(pg, x0, y0, cw, ch, sh)
        ax.set_zorder(3 - i)
        P = {n: proj(sh, moved(sh, c[key][n]))[0] for n in ("N3", "O7", "O8")}
        for n, col in (("O7", C7), ("O8", C8)):
            ax.plot([P["N3"][0], P[n][0]], [P["N3"][1], P[n][1]], color="white", lw=3.8, solid_capstyle="round", zorder=4)
            ax.plot([P["N3"][0], P[n][0]], [P["N3"][1], P[n][1]], color=col, lw=1.8, solid_capstyle="round", zorder=5)
        for n in P:
            ax.plot(*P[n], "o", ms=5.0, mfc="white", mec=INK, mew=1.0, zorder=6)
        c[key]["px"], c[key]["ax"] = P, ax
        pg.text(x0 + cw / 2, y0 - 0.15, tags[key], ha="center")
    # atoms named beside the first structure; each distance printed beside its line, in the colour of the line
    Wp, Hp = S["chig_S1"]["size"]
    ax, P = c["S1"]["ax"], c["S1"]["px"]
    leader(ax, "Asp3 N", P["N3"], (0.17 * Wp, 0.40 * Hp), ha="right")
    leader(ax, f"Gly7 O\n{c['S1']['d7']:.1f} Å", P["O7"], (0.74 * Wp, 0.17 * Hp), ha="left", color=C7, linespacing=1.05)
    leader(ax, f"Thr8 O\n{c['S1']['d8']:.1f} Å", P["O8"], (0.80 * Wp, 0.64 * Hp), ha="left", color=C8, linespacing=1.05)
    ax, P = c["M"]["ax"], c["M"]["px"]
    leader(ax, f"{c['M']['d7']:.1f} Å", (P["N3"] + P["O7"]) / 2, (0.06 * Wp, 0.80 * Hp), ha="left", color=C7, shrink=1.0)
    leader(ax, f"{c['M']['d8']:.1f} Å", (P["N3"] + P["O8"]) / 2, (0.80 * Wp, 0.36 * Hp), ha="left", color=C8, shrink=1.0)

    # ---- B: the radius of gyration
    xB = 3.40
    pg.letter(xB, yT, "B")
    pg.text(xB + 0.32, yT, r"$R_g=\left(\dfrac{1}{n}\sum_{a}\Vert\mathbf{x}_a-\bar{\mathbf{x}}\Vert^2\right)^{1/2}$", fontsize=FS["label"])
    pg.text(6.40, yT, "EF-Tu", ha="right")
    ew, eh = SLOT["eftu"]
    tags = {"S1": "compact", "S3": "open"}
    for i, key in enumerate(("S1", "S3")):
        sh = S[f"eftu_{key}"]
        x0 = xB + i * (ew + 0.04)
        ax = show(pg, x0, y0, ew, eh, sh)
        X = moved(sh, read_cif(e[key]["cif"])[1])
        cen = proj(sh, X.mean(0))[0]
        k = scale_of(sh)
        pick = proj(sh, X[170::350])  # a few of the vectors x_a - xbar: every 350th heavy atom
        for q in pick:
            ax.plot([cen[0], q[0]], [cen[1], q[1]], color="white", lw=1.9, solid_capstyle="round", zorder=4)
            ax.plot([cen[0], q[0]], [cen[1], q[1]], color=INK, lw=LW["vec"], solid_capstyle="round", zorder=5)
        ax.plot(pick[:, 0], pick[:, 1], "o", ms=3.4, mfc=INK, mec="white", mew=0.6, zorder=6)
        ax.add_patch(Circle(cen, e[key]["rg"] * k, fill=False, ec=INK, lw=1.4, ls=(0, (4, 2)), zorder=7))
        ax.plot(*cen, "o", ms=5.8, mfc="white", mec=INK, mew=1.3, zorder=8)
        e[key].update(ax=ax, cen_px=cen, k=k, pick=pick)
        pg.text(x0 + ew / 2, y0 - 0.15, tags[key], ha="center")
    Wp, Hp = S["eftu_S1"]["size"]
    ang = np.radians(50.0)
    for key in ("S1", "S3"):
        ax, cen, k = (e[key][n] for n in ("ax", "cen_px", "k"))
        rg = e[key]["rg"] * k
        lab = rf"$R_g={e[key]['rg']:.1f}$ Å" if key == "S1" else f"{e[key]['rg']:.1f} Å"
        leader(ax, lab, (cen[0] - rg * np.cos(ang), cen[1] + rg * np.sin(ang)), (0.02 * Wp, 0.93 * Hp), shrink=0.5)
    ax, cen, pick = (e["S1"][n] for n in ("ax", "cen_px", "pick"))
    leader(ax, r"$\bar{\mathbf{x}}$", cen, (0.05 * Wp, 0.12 * Hp), fontsize=FS["label"], shrink=3.6)
    far = pick[np.argmax(pick[:, 0] - pick[:, 1])]  # the picked atom nearest the upper right corner
    leader(ax, r"$\mathbf{x}_a$", far, (0.95 * Wp, 0.10 * Hp), ha="right", fontsize=FS["label"], shrink=2.4)

    # ---- C: RMSD to a crystal after superposition
    ref = s["ref"]["1Y57"]
    yC = y0 - 0.64
    pg.letter(0.10, yC, "C")
    sw, shh = SLOT["src_small"]
    mw, mh = SLOT["src_whole"]
    zw, zh = SLOT["src_zoom"]
    yv = yC - 0.12 - mh  # bottom of the three views
    xs, xm, xz = 0.10, 1.86, 4.08
    show(pg, xs, yv + mh - shh, sw, shh, S["src_x"])
    show(pg, xs, yv, sw, shh, S["src_y"])
    ax_m = show(pg, xm, yv, mw, mh, S["src_sup"])
    ax_z = show(pg, xz, yv, zw, zh, S["src_zoom"], frame=True)
    pg.text(xs + 0.42, yC, r"$\mathbf{x}$", fontsize=FS["label"])
    pg.text(xs + 0.02, yv + shh + 0.05, r"$\mathbf{y}^{R}$", fontsize=FS["label"])
    step_mark(pg, xm + 0.10, yC, 1)
    step_mark(pg, xz + 0.10, yC, 2)
    pg.text(6.40, yC, "Src", ha="right")
    # the rigid motion carries x onto the crystal, which stays where it is
    for y_from, lab, rad in ((yv + mh - shh / 2, r"$\mathbf{R}_{\star},\,\mathbf{t}_{\star}$", -0.18), (yv + shh / 2, "", 0.18)):
        pg.fig.add_artist(FancyArrowPatch(((xs + sw + 0.03) / W, y_from / H), ((xm + 0.02) / W, (yv + mh / 2 + (0.30 if rad < 0 else -0.30)) / H),
                                          connectionstyle=f"arc3,rad={rad}", arrowstyle="-|>", mutation_scale=9, color=INK, lw=1.0,
                                          transform=pg.fig.transFigure))
        if lab:
            pg.text(xs + sw + 0.26, y_from + 0.10, lab, ha="center", fontsize=FS["label"])
    # the two sets named on the superposed view
    Wp, Hp = S["src_sup"]["size"]
    pa, pm_ = proj(S["src_sup"], ref["moved_A"]), proj(S["src_sup"], ref["moved_M"])
    leader(ax_m, r"$\mathcal{A}$", nearest(pa, (0.30 * Wp, 0.20 * Hp)), (0.05 * Wp, 0.05 * Hp), color=SAGE_D, fontsize=FS["label"], shrink=1.0)
    leader(ax_m, r"$\mathcal{M}$", nearest(pm_, (0.36 * Wp, 0.90 * Hp)), (0.05 * Wp, 0.97 * Hp), color=GOLD_D, fontsize=FS["label"], shrink=1.0)
    box = S["src_sup"]["box"]
    dashed_box(ax_m, box)
    link(pg, ax_m, box, ax_z, "right")
    # close-up: the measured C-alpha atoms after the motion, their crystal positions, and the displacement of each
    a, b = proj(S["src_zoom"], ref["moved_M"]), proj(S["src_zoom"], ref["y_M"])
    for u, v in zip(a, b):
        ax_z.plot([u[0], v[0]], [u[1], v[1]], color="white", lw=2.0, solid_capstyle="round", zorder=4)
        ax_z.plot([u[0], v[0]], [u[1], v[1]], color=INK, lw=LW["vec"], solid_capstyle="round", zorder=5)
    ax_z.plot(a[:, 0], a[:, 1], "o", ms=3.9, mfc=GOLD, mec=INK, mew=0.6, zorder=6)
    ax_z.plot(b[:, 0], b[:, 1], "o", ms=3.9, mfc=SLATE, mec=INK, mew=0.6, zorder=6)
    yk = yv - 0.20
    pg.key(xz + 0.02, yk, [("dot", GOLD, r"$\mathbf{R}_{\star}\mathbf{x}_a+\mathbf{t}_{\star}$"), ("dot", SLATE, r"$\mathbf{y}^{R}_a$")], gap=0.24)
    # the two steps in symbols
    yf = yv - 0.72
    step_mark(pg, 0.20, yf, 1)
    pg.text(0.38, yf, r"$(\mathbf{R}_{\star},\mathbf{t}_{\star})=\underset{\mathbf{R},\,\mathbf{t}}{\mathrm{arg\,min}}\;\sum_{a\in\mathcal{A}}"
                      r"\Vert\mathbf{R}\mathbf{x}_a+\mathbf{t}-\mathbf{y}^{R}_a\Vert^2$", fontsize=FS["label"])
    step_mark(pg, 0.20, yf - 0.58, 2)
    pg.text(0.38, yf - 0.58, r"$\mathrm{RMSD}^{R}_{\mathcal{M}|\mathcal{A}}(\mathbf{x})=\left(\dfrac{1}{|\mathcal{M}|}\sum_{a\in\mathcal{M}}"
                             r"\Vert\mathbf{R}_{\star}\mathbf{x}_a+\mathbf{t}_{\star}-\mathbf{y}^{R}_a\Vert^2\right)^{1/2}$", fontsize=FS["label"])
    # the displacements of the close-up as bars, with their root mean square
    xb0, wb = 4.46, 1.92
    pg.text(xb0 - 0.30, yv - 0.52, r"$\Vert\mathbf{R}_{\star}\mathbf{x}_a+\mathbf{t}_{\star}-\mathbf{y}^{R}_a\Vert$ (Å)", fontsize=FS["label"])
    axb = pg.ax(xb0, yv - 1.44, wb, 0.82)
    M = np.array(s["M"])
    n1 = int((M <= 240).sum())
    pos = np.r_[np.arange(n1), np.arange(n1, len(M)) + 3.0]
    axb.bar(pos, ref["disp"], width=0.74, color="#6f6f6f", lw=0)
    axb.axhline(ref["rmsd"], color=RMS, lw=LW["line"], ls=(0, (4, 2)))
    axb.text(pos[0] - 0.4, ref["rmsd"] + 1.0, f"RMSD = {ref['rmsd']:.1f} Å", color=RMS, fontsize=FS["note"], ha="left", va="bottom")
    axb.set_xlim(pos[0] - 1.2, pos[-1] + 1.2)
    axb.set_ylim(0, 26)
    axb.set_yticks([0, 10, 20])
    axb.set_xticks([pos[:n1].mean(), pos[n1:].mean()], [f"{M[0]}–{M[n1 - 1]}", f"{M[n1]}–{M[-1]}"])
    axb.tick_params(axis="x", length=0, pad=3)
    axb.set_xlabel(r"$a\in\mathcal{M}$", labelpad=1)
    pg.save(out / "fig_si_cv_protein.pdf")


def fig_ligand(plt, D, S, out):
    from matplotlib.patches import ConnectionPatch, Rectangle

    d, p = D["mek1_S2"], D["p38_S1"]
    H = 7.34
    pg = Page(plt, H)
    yT = H - 0.27

    # ---- A, B: MAP2K1-FZC, the pose against the crystal and the pocket distance
    zw, zh = SLOT["mek_zoom"]
    ww, wh = SLOT["mek_whole"]
    xa, xw, xb = 0.10, 2.02, 3.59
    y0 = yT - 0.13 - zh
    pg.letter(xa, yT, "A")
    pg.letter(xb, yT, "B")
    pg.text(xw + ww / 2, yT, "MAP2K1–FZC", ha="center")
    ax_a = show(pg, xa, y0, zw, zh, S["mek_zoom"], frame=True)
    ax_w = show(pg, xw, y0, ww, wh, S["mek_whole"])
    ax_b = show(pg, xb, y0, zw, zh, S["mek_pocket"], frame=True)
    for key, axf, side in (("box_pose", ax_a, "left"), ("box_pocket", ax_b, "right")):
        dashed_box(ax_w, S["mek_whole"][key])
        link(pg, ax_w, S["mek_whole"][key], axf, side)
    L = d["lig_idx"]
    a, b = proj(S["mek_zoom"], d["moved"][L]), proj(S["mek_zoom"], d["lig_ref"][d["perms"][d["best"]]])
    for u, v in zip(a, b):
        ax_a.plot([u[0], v[0]], [u[1], v[1]], color=INK, lw=LW["vec"], solid_capstyle="round", zorder=5)
    yk = y0 - 0.20
    pg.key(xa, yk, [("line", SAGE, r"$\mathcal{A}$"), ("line", GOLD, r"$\mathcal{M},\ \mathbf{x}$"), ("line", SLATE, r"$\mathcal{M},\ \mathbf{y}^{R}$")], gap=0.20)
    pg.text(xa, yk - 0.25, rf"$\mathrm{{RMSD}}^{{\mathrm{{7XLP}}}}_{{\mathrm{{FZC}}}}={d['rmsd_soft']:.2f}$ Å", fontsize=FS["label"])
    # B: the C-alpha atoms of the pocket residues, their centroid and the centroid of the ligand
    ca = proj(S["mek_pocket"], d["moved"][d["pocket_ca"]])
    cP, cL = proj(S["mek_pocket"], d["moved"][d["pocket_ca"]].mean(0))[0], proj(S["mek_pocket"], d["moved"][L].mean(0))[0]
    for q in ca:
        ax_b.plot([cP[0], q[0]], [cP[1], q[1]], color=SAGE_D, lw=0.6, alpha=0.55, zorder=3)
    ax_b.plot(ca[:, 0], ca[:, 1], "o", ms=4.2, mfc=SAGE, mec=INK, mew=0.6, zorder=5)
    ax_b.plot(*cP, "o", ms=5.6, mfc="white", mec=SAGE_D, mew=1.3, zorder=7)
    ax_b.plot(*cL, "D", ms=4.4, mfc=GOLD, mec=INK, mew=0.6, zorder=8)
    # the two centroids enlarged, named under the lens
    k = scale_of(S["mek_pocket"])
    half = 0.80 * k  # the lens shows 1.6 A
    mid = (cP + cL) / 2
    lens = [mid[0] - half, mid[1] - half, mid[0] + half, mid[1] + half]
    lw_in = 0.84
    xl = xb + zw + 0.24
    yl = y0 + zh - lw_in
    ax_l = pg.ax(xl, yl, lw_in, lw_in)
    ax_l.set_xlim(lens[0], lens[2])
    ax_l.set_ylim(lens[3], lens[1])
    ax_l.set_xticks([])
    ax_l.set_yticks([])
    for sp in ax_l.spines.values():
        sp.set_visible(True)
        sp.set_linewidth(0.8)
        sp.set_color("0.25")
    ax_l.plot([cP[0], cL[0]], [cP[1], cL[1]], color=INK, lw=LW["thin"], zorder=3)
    ax_l.plot(*cP, "o", ms=8.5, mfc="white", mec=SAGE_D, mew=1.6, zorder=5)
    ax_l.plot(*cL, "D", ms=6.8, mfc=GOLD, mec=INK, mew=0.6, zorder=6)
    ax_b.add_patch(Rectangle((lens[0], lens[1]), 2 * half, 2 * half, fill=False, ec=INK, lw=0.7, zorder=9))
    link(pg, ax_b, lens, ax_l, "right")
    mag = (lw_in / (2 * half)) / (zh / S["mek_pocket"]["size"][1])
    pg.text(xl + lw_in, yT, rf"$\times{mag:.0f}$", ha="right")
    left_first = cP[0] <= cL[0]
    for pt, lab, col, is_left in ((cP, r"$\bar{\mathbf{x}}_{\mathcal{P}}$", SAGE_D, left_first), (cL, r"$\bar{\mathbf{x}}_{L}$", GOLD_D, not left_first)):
        xt = xl + (0.14 if is_left else lw_in - 0.14)
        pg.fig.add_artist(ConnectionPatch(xyA=tuple(pt), coordsA=ax_l.transData, xyB=(xt / W, (yl - 0.10) / H), coordsB=pg.fig.transFigure,
                                          color=LEAD, lw=LW["lead"], shrinkA=5.0, zorder=4))
        pg.text(xt, yl - 0.26, lab, ha="center", color=col, fontsize=FS["label"])
    ax_l.text(0.95, 0.93, f"{d['d_pocket']:.2f} Å", transform=ax_l.transAxes, ha="right", va="top", fontsize=FS["note"], color=INK)
    pg.key(xb, yk, [("dot", SAGE, r"$\mathcal{P}$")])
    pg.text(xb, yk - 0.25, r"$d_{\mathrm{pocket}}=\Vert\bar{\mathbf{x}}_{L}-\bar{\mathbf{x}}_{\mathcal{P}}\Vert$", fontsize=FS["label"])

    # ---- C: equivalent orderings of SB203580 and the soft minimum
    yC = yk - 0.25 - 0.40
    pg.letter(0.10, yC, "C")
    pg.text(0.42, yC, r"$\mathrm{RMSD}^{R}_{L}=\sum_{\pi}w_{\pi}\,\mathrm{RMSD}_{\pi}\qquad w_{\pi}\propto e^{-\mathrm{RMSD}_{\pi}/\tau}\qquad\tau=0.1$ Å",
            fontsize=FS["label"])
    lw_, lh_ = SLOT["sb2"]
    y1 = yC - 0.20 - lh_
    Lp = p["lig_idx"]
    for i, q in enumerate((0, p["best"])):
        x0 = 0.10 + i * (lw_ + 0.12)
        ax = show(pg, x0, y1, lw_, lh_, S["sb2"])
        a, b = proj(S["sb2"], p["moved"][Lp]), proj(S["sb2"], p["lig_ref"][p["perms"][q]])
        changed = p["perms"][q] != p["perms"][p["best"]]
        for u, v, chg in zip(a, b, changed):
            ax.plot([u[0], v[0]], [u[1], v[1]], color=RMS if chg else INK, lw=1.5 if chg else LW["vec"], solid_capstyle="round", zorder=5 + int(chg))
        pg.text(x0 + lw_ / 2, y1 - 0.13, rf"$\pi_{{{q + 1}}}$,  {p['rmsd_pi'][q]:.2f} Å", ha="center")
    pg.key(0.10, y1 - 0.38, [("line", GOLD, r"$\mathbf{x}$"), ("line", SLATE, r"$\mathbf{y}^{R}$"), ("thin", INK, r"$a\to\pi(a)$")], gap=0.22)
    axd = pg.ax(4.12, y1 - 0.14, 2.22, lh_ + 0.16)
    n = len(p["rmsd_pi"])
    axd.axhline(p["rmsd_soft"], color=RMS, lw=LW["line"], ls=(0, (4, 2)), zorder=2)
    axd.plot(np.arange(1, n + 1), p["rmsd_pi"], "o", ms=6.2, mfc=INK, mec=INK, zorder=4)
    for q in range(n):
        if p["w_pi"][q] >= 0.005:
            lab = rf"$w_{{\pi}}={p['w_pi'][q]:.2f}$" if q == p["best"] else f"{p['w_pi'][q]:.2f}"
            axd.text(q + 1, p["rmsd_pi"][q] + 0.085, lab, ha="center", va="bottom", fontsize=FS["note"], color=INK)
    axd.text(n + 0.45, p["rmsd_soft"] - 0.05, rf"$\mathrm{{RMSD}}^{{R}}_{{L}}={p['rmsd_soft']:.2f}$ Å", ha="right", va="top", fontsize=FS["note"], color=RMS)
    axd.set_xlim(0.45, n + 0.55)
    axd.set_ylim(0.70, 2.12)
    axd.set_xticks(range(1, n + 1))
    axd.set_yticks([1.0, 1.5, 2.0])
    axd.set_xlabel(r"$\pi$", labelpad=1)
    axd.set_ylabel(r"$\mathrm{RMSD}_{\pi}$ (Å)", labelpad=2)

    # ---- D: the contact number of SB203580 in its pocket
    yD = y1 - 0.38 - 0.50
    pg.letter(0.10, yD, "D")
    pg.text(0.42, yD, r"$N_c=\sum_{i\in L}\,\sum_{j\in\mathcal{P}}\;\dfrac{1}{1+(r_{ij}/r_0)^6}\qquad r_0=3.5$ Å", fontsize=FS["label"])
    pw, ph = SLOT["p38_whole"]
    cw, ch = SLOT["p38_zoom"]
    y2 = yD - 0.28 - ph
    ax_w = show(pg, 0.10, y2, pw, ph, S["p38_whole"])
    ax_c = show(pg, 1.58, y2, cw, ch, S["p38_zoom"], frame=True)
    dashed_box(ax_w, S["p38_whole"]["box"])
    link(pg, ax_w, S["p38_whole"]["box"], ax_c, "right")
    pg.text(0.10 + pw / 2, y2 - 0.20, r"p38$\alpha$–SB203580", ha="center")
    rij, sw_ = p["rij"], p["switch"]
    cut = 4.0
    li, pj = np.nonzero(rij <= cut)
    A, B = proj(S["p38_zoom"], p["moved"][Lp]), proj(S["p38_zoom"], p["moved"][p["pocket_heavy"]])
    for i, j in zip(li, pj):
        ax_c.plot([A[i, 0], B[j, 0]], [A[i, 1], B[j, 1]], color=INK, lw=0.5 + 1.1 * sw_[i, j], alpha=0.35 + 0.6 * sw_[i, j], solid_capstyle="round", zorder=5)
    pg.key(1.58, y2 - 0.20, [("line", GOLD, r"$L$"), ("line", SAGE, r"$\mathcal{P}$"), ("thin", INK, rf"$r_{{ij}}\leq{cut:.0f}$ Å")], gap=0.22)
    # the switching function and where the contact number comes from
    x_ax, w_ax = 4.50, 1.84
    ax_s = pg.ax(x_ax, y2 + ph - 0.50, w_ax, 0.50)
    r = np.linspace(2.0, 10.0, 400)
    ax_s.plot(r, 1 / (1 + (r / R0) ** 6), color=INK, lw=LW["line"])
    ax_s.plot([R0, R0], [0, 0.5], color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax_s.plot([2.0, R0], [0.5, 0.5], color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax_s.plot([R0], [0.5], "o", ms=4.6, mfc="white", mec=INK, mew=1.1, zorder=5)
    ax_s.text(R0 + 0.25, 0.52, r"$r_0$", fontsize=FS["label"], ha="left", va="bottom")
    ax_s.text(0.99, 0.96, r"$1/(1+(r/r_0)^6)$", transform=ax_s.transAxes, fontsize=FS["label"], ha="right", va="top")
    ax_s.set_xlim(2.0, 10.0)
    ax_s.set_ylim(0, 1.05)
    ax_s.set_yticks([0, 0.5, 1.0], ["0", "0.5", "1"])
    ax_s.set_xticks([2, 4, 6, 8, 10])
    ax_s.tick_params(labelbottom=False)
    ax_h = pg.ax(x_ax, y2 - 0.02, w_ax, 0.88)
    width = 0.25
    edges = np.arange(2.0, 10.0001, width)
    hist, _ = np.histogram(rij.ravel(), bins=edges, weights=sw_.ravel())
    ax_h.bar(edges[:-1], hist / width, width=width, align="edge", color=GOLD, ec=GOLD_D, lw=0.6)
    ax_h.axvline(R0, color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax_h.set_xlim(2.0, 10.0)
    ax_h.set_xticks([2, 4, 6, 8, 10])
    ax_h.set_ylim(0, 1.22 * hist.max() / width)
    ax_h.set_yticks([0, 20, 40])
    ax_h.set_xlabel(r"$r$ (Å)", labelpad=1)
    ax_h.set_ylabel(r"$\mathrm{d}N_c/\mathrm{d}r$ (Å$^{-1}$)", labelpad=2)
    ax_h.text(0.98, 0.95, rf"$N_c={p['n_c']:.1f}$", transform=ax_h.transAxes, fontsize=FS["label"], ha="right", va="top")
    pg.save(out / "fig_si_cv_ligand.pdf")


def compose(D, out):
    plt = setup()
    S = json.loads((out / "renders/render.json").read_text())
    fig_protein(plt, D, S, out)
    fig_ligand(plt, D, S, out)
    print("wrote", out / "fig_si_cv_protein.pdf", "and", out / "fig_si_cv_ligand.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--stage", nargs="+", default=["compute", "render", "compose"], choices=["compute", "render", "compose"])
    ap.add_argument("--only", nargs="*", default=None, help=f"scenes to render, of {', '.join(SCENES)} (default: all)")
    ap.add_argument("--paper-figures", type=Path, default=None, help="copy the two PDFs into this folder as well")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    D = calc_all()
    if "compute" in a.stage:
        (a.out / "numbers.json").write_text(json.dumps(numbers(D), indent=1, ensure_ascii=False))
        print("wrote", a.out / "numbers.json")
    if "render" in a.stage:
        render(D, a.out, a.only)
    if "compose" in a.stage:
        compose(D, a.out)
        if a.paper_figures:
            import shutil

            for name in ("fig_si_cv_protein.pdf", "fig_si_cv_ligand.pdf"):
                shutil.copy(a.out / name, a.paper_figures / name)


if __name__ == "__main__":
    main()

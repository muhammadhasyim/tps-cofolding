#!/usr/bin/env python
"""Teaching figure of the SI section "Structural Diagnostics" (29 Nov 2026).

The user on the SI: "I would love that we have a panel using a real protein structure and mathematically illustrate how
these ... are defined, how they're calculated ... a mishmash of our usual protein structure visualizations with
mathematical symbols denoting how different kinds of mathematical terms are computed with insets and zoom ins and zoom
outs and dash boxes". One figure, 6.5 in wide, in the family of ``cv_definitions.py`` (its render and compose helpers are
imported, the Page of ``sampling_pedagogy.py`` is extended), on generated structures of the paper and on the crystal 1HA3:

  fig_si_diagnostics.pdf   A  turn of domain I between two states (EF-Tu with GDP, Eq. si:eftu-turn-angle)
                           B  secondary structure of switch I by DSSP (EF-Tu with GDP, helix against hairpin)
                           C  heavy-atom overlaps (ternary complex, Eq. si:amber-overlaps)
                           D  handedness of a stereocenter (aurodox against 1HA3, Eq. si:amber-signed-volume)
                           E  dihedral across a double bond (aurodox against 1HA3, Eq. si:amber-dihedral)

Labels inside the figure are terse on the user's instruction (bold letters without titles, a symbol or one or two words
per object, each equation once, nothing written inside a close-up frame). A close-up is the dashed box of its whole view
rendered again with the same camera (``cv_definitions.zoom_view``). In D and E the second frame of each pair holds the
1HA3 ligand superposed on three atoms of the site of the generated one and seen with that camera, so that the two
frames differ only where the two molecules differ.

Every number printed in the figure is computed here from the coordinates by the definitions of ``anc/star_methods.tex``;
``numbers.json`` lists them (key ``printed``) with the atom sets and the checks against the SI text. Three points
where the code says more than the text of the section (found while reproducing its numbers):

* B: the helix rule counts DSSP letters H among residues 51-57, the strand rule counts letters E among all of 40-62
  (with E counted among 51-57 the 28% of the text becomes 2.7%);
* C: Eq. si:amber-overlaps as written also counts the covalent links between residues (402 peptide bonds, 75
  phosphodiester bonds and the ester of Phe-tRNA in the ternary complex); the "one to four pairs" of the text are the
  pairs without such a link, which the figure writes as a third indicator;
* A: the text takes the mean structures of the draws nearest each state, the figure the two representative structures.

    PYTHONPATH=src:. nice .pixi/envs/default/bin/python -P scripts/paper/si_figures/diagnostics_pedagogy.py [--stage compute render compose] [--only SCENE ...] [--out DIR]

Outputs (default ``outputs/analysis/si_pedagogy_20261129/diagnostics``): ``fig_si_diagnostics.pdf`` with a PNG preview,
``numbers.json`` and ``renders/``. No structure is downloaded: the crystals are in ``cache/``.
"""
from __future__ import annotations

import argparse
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.paper.si_figures import cv_definitions as CV  # noqa: E402  (render and compose helpers; not edited)
from scripts.paper.si_figures import sampling_pedagogy as SP  # noqa: E402  (Page, sizes, style)

OUT = REPO / "outputs/analysis/si_pedagogy_20261129/diagnostics"
ES = REPO / "outputs/analysis/eftu_expanded_20261101/structures"
XTAL_TTT = REPO / "cache/eftu_states/1TTT.cif"
GDP_IID = REPO / "outputs/eftu_switch_af3/eftu_gdp/iid/checkpoints"
XTAL_MAU = REPO / "cache/xtal_refs/eftu_switch/eftu_aurodox_mau_1HA3.npz"
FS, LW, W = SP.FS, {**CV.LW}, SP.W
INK, GREY = SP.INK, SP.GREY
SAGE, GOLD, SLATE, GHOST = CV.SAGE, CV.GOLD, CV.SLATE, CV.GHOST
SAGE_D, GOLD_D, SLATE_D = CV.SAGE_D, CV.GOLD_D, CV.SLATE_D
RUST, PLUM, TEAL = "#b3401e", "#6a3d9a", "#1b7a6e"  # the three vectors of a product, in the order of the formula
LEAD = CV.LEAD
DPI = CV.DPI
HB_LS = (0, (1.1, 1.3))  # a hydrogen bond of DSSP

# ---- the definitions of the section
DOM_I, DOM_II_III = (1, 210), (211, 403)  # residues of the construct, two below the T. thermophilus numbers
SWITCH, WINDOW = (40, 62), (51, 57)
N_HELIX, N_STRAND = 5, 4
OVERLAP = 1.80  # A
#: structures drawn: json keys of the planes (displayed state numbers of the main text in the comments)
TURN = ("gdp-couple_S3.cif", "gdp-couple_S4.cif")  # EF-Tu with GDP, states 1 and 4
FOLD = ("gdp-couple_S1.cif", "gdp-couple_S2.cif")  # EF-Tu with GDP, states 2 (helix) and 3 (hairpin)
TERNARY = "ternary-couple_S1.cif"  # ternary complex, state 1
AURODOX = "aurodox-antibiotic_S3.cif"  # EF-Tu with GDP and aurodox, state 2 of the pose plane
CENTER, BOND = "C29", "C37=C38"


# ---------------------------------------------------------------------------------------------------------------------
# coordinates and the definitions of star_methods.tex


def read_atoms(path):
    """Heavy atoms in file order: rows (chain, residue number, residue name, atom name, element), coordinates."""
    import gemmi

    st = gemmi.read_structure(str(path))
    st.remove_hydrogens()
    rows, X = [], []
    for ch in st[0]:
        for res in ch:
            for a in res:
                rows.append((ch.name, res.seqid.num, res.name, a.name, a.element.name))
                X.append(a.pos.tolist())
    return rows, np.array(X, dtype=float)


def ca_of(rows, X, lo, hi):
    return np.array([X[k] for k, r in enumerate(rows) if r[0] == "A" and r[3] == "CA" and lo <= r[1] <= hi])


def rotation_axis(R, t, near):
    """Angle (degrees), unit axis and the point of the axis nearest ``near`` of the rigid motion x -> R x + t."""
    theta = float(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)))  # Eq. si:eftu-turn-angle
    n = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]]) / (2.0 * np.sin(theta))
    slide = float(t @ n)
    c = np.linalg.lstsq(np.eye(3) - R, t - slide * n, rcond=None)[0]
    c = c + ((np.asarray(near) - c) @ n) * n
    return np.degrees(theta), n, c, slide


def calc_turn(f0=TURN[0], f1=TURN[1]):
    """The turn of domain I between two structures after superposing domains II-III (C-alpha atoms)."""
    r0, X0 = read_atoms(ES / f0)
    r1, X1 = read_atoms(ES / f1)
    fx0, fx1 = ca_of(r0, X0, *DOM_II_III), ca_of(r1, X1, *DOM_II_III)
    Rf, tf = CV.kabsch(fx1, fx0)  # the second structure onto the first, on the fixed part
    X1s = X1 @ Rf.T + tf
    m0, m1 = ca_of(r0, X0, *DOM_I), ca_of(r1, X1s, *DOM_I)
    R, t = CV.kabsch(m0, m1)  # R_star carries domain I of the first onto domain I of the second
    theta, n, c, slide = rotation_axis(R, t, m0.mean(0))
    rms = lambda a, b: float(np.sqrt(((a - b) ** 2).sum(1).mean()))  # noqa: E731
    return {"cif": (str(ES / f0), str(ES / f1)), "Rf": Rf, "tf": tf, "R": R, "t": t, "theta": theta, "axis": n, "point": c,
            "slide": slide, "c0": m0.mean(0), "c1": m1.mean(0), "fit_fixed": rms(fx1 @ Rf.T + tf, fx0),
            "residual": rms(m0 @ R.T + t, m1), "before": rms(m0, m1), "n_fixed": len(fx0), "n_moving": len(m0),
            "eig": np.linalg.eigvals(R)}


_TOP = {}


def dssp_of(rows, X):
    """DSSP letters of chain A (one per residue) and the Kabsch-Sander hydrogen bonds (residue of the C=O, residue of the
    N-H, energy in kcal/mol) from mdtraj."""
    import mdtraj as md

    keep = [k for k, r in enumerate(rows) if r[0] == "A"]
    key = tuple((rows[k][1], rows[k][3]) for k in keep[:40]) + (len(keep),)
    if key not in _TOP:
        top = md.Topology()
        ch, cur = top.add_chain(), None
        for k in keep:
            _c, num, resn, name, el = rows[k]
            if cur is None or cur[0] != num:
                cur = (num, top.add_residue(resn, ch, resSeq=num))
            top.add_atom(name, md.element.get_by_symbol(el), cur[1])
        top.create_standard_bonds()
        _TOP[key] = top
    tr = md.Trajectory(X[keep][None] / 10.0, _TOP[key])
    letters = "".join(c if c != " " else "-" for c in md.compute_dssp(tr, simplified=False)[0])
    ks = md.kabsch_sander(tr)[0].tocoo()
    first = rows[keep[0]][1]
    hb = sorted((int(i) + first, int(j) + first, float(e)) for i, j, e in zip(ks.row, ks.col, ks.data) if e < -0.5)
    return letters, hb


def fold_of(letters, first=1):
    sw = letters[SWITCH[0] - first:SWITCH[1] - first + 1]
    win = letters[WINDOW[0] - first:WINDOW[1] - first + 1]
    n_h, n_e = win.count("H"), sw.count("E")
    return {"switch": sw, "window": win, "n_H": n_h, "n_E": n_e, "n_E_window": win.count("E"),
            "helix": n_h >= N_HELIX, "strand": n_e >= N_STRAND}


def calc_fold():
    out = {}
    for key, f in zip(("helix", "hairpin"), FOLD):
        rows, X = read_atoms(ES / f)
        letters, hb = dssp_of(rows, X)
        at = {(r[1], r[3]): k for k, r in enumerate(rows) if r[0] == "A"}
        # hydrogen bonds with both residues in the switch: O of the accepting residue, N of the donating residue
        bonds = [(a, d, e, X[at[(a, "O")]], X[at[(d, "N")]]) for a, d, e in hb if SWITCH[0] <= d <= SWITCH[1] and SWITCH[0] <= a <= SWITCH[1]]
        out[key] = {"cif": str(ES / f), **fold_of(letters), "hbonds": bonds,
                    "ca_switch": ca_of(rows, X, *SWITCH), "ca_I": ca_of(rows, X, *DOM_I), "ca_all": ca_of(rows, X, 1, 403)}
    return out


def calc_fold_ensemble():
    """The rule over the stored independent structures of the GDP input (the 67% and 28% of the SI text)."""
    files = sorted(GDP_IID.glob("step_*/structures/r*.cif"))
    if not files:
        return None
    res = [fold_of(dssp_of(*read_atoms(f))[0]) for f in files]
    nh, ne, new = (np.array([r[k] for r in res]) for k in ("n_H", "n_E", "n_E_window"))
    return {"n": len(files), "helix": float((nh >= N_HELIX).mean()), "strand_over_switch": float((ne >= N_STRAND).mean()),
            "strand_over_window_51_57": float((new >= N_STRAND).mean()), "both": float(((nh >= N_HELIX) & (ne >= N_STRAND)).mean()),
            "neither": float(((nh < N_HELIX) & (ne < N_STRAND)).mean())}


def bonded(ra, rb):
    """The covalent link between two atoms of different residues, or None."""
    if ra[0] == rb[0] and abs(ra[1] - rb[1]) == 1:
        lo, hi = (ra, rb) if ra[1] < rb[1] else (rb, ra)
        if (lo[3], hi[3]) == ("C", "N"):
            return "peptide"
        if (lo[3], hi[3]) == ("O3'", "P"):
            return "phosphodiester"
    if ra[0] != rb[0] and {ra[3], rb[3]} == {"O3'", "C"} and "PHE" in (ra[2], rb[2]):
        return "ester"
    return None


def close_pairs(rows, X, cut):
    """Pairs of heavy atoms of different residues closer than ``cut``: (distance, a, b, covalent link or None)."""
    from scipy.spatial import cKDTree

    out = []
    for a, b in cKDTree(X).query_pairs(cut, output_type="ndarray"):
        if rows[a][:2] != rows[b][:2]:
            out.append((float(np.linalg.norm(X[a] - X[b])), int(a), int(b), bonded(rows[a], rows[b])))
    return sorted(out)


def atom_tag(r):
    return f"{r[0]}:{r[2]}{r[1]}:{r[3]}"


def calc_overlaps():
    rows, X = read_atoms(ES / TERNARY)
    pairs = close_pairs(rows, X, 2.6)
    ov = [p for p in pairs if p[0] < OVERLAP and p[3] is None]  # Eq. si:amber-overlaps, covalent links left out
    at = {(r[0], r[1], r[3]): k for k, r in enumerate(rows)}
    o3, ca, c = at[("B", 76, "O3'")], at[("E", 1, "CA")], at[("E", 1, "C")]
    v1, v2 = X[o3] - X[c], X[ca] - X[c]
    others = {}
    for f in sorted(ES.glob("ternary-*.cif")):
        r_, x_ = read_atoms(f)
        p_ = [p for p in close_pairs(r_, x_, OVERLAP) if p[3] is None]
        others[f.stem] = {"n_atoms": len(x_), "N_ov": len(p_), "pairs": [(round(d, 2), atom_tag(r_[a]), atom_tag(r_[b])) for d, a, b, _l in p_]}
    return {"cif": str(ES / TERNARY), "rows": rows, "X": X, "pairs": pairs, "overlaps": ov, "o3": o3, "ca": ca, "c": c,
            "d_o3_ca": float(np.linalg.norm(X[o3] - X[ca])), "d_o3_c": float(np.linalg.norm(X[o3] - X[c])),
            "angle_o3_c_ca": float(np.degrees(np.arccos(v1 @ v2 / np.linalg.norm(v1) / np.linalg.norm(v2)))),
            "n_literal": sum(1 for p in pairs if p[0] < OVERLAP), "representatives": others}


def crystal_overlaps(path=XTAL_TTT):
    """The same count on the crystal 1TTT (three complexes; first alternative location, waters left out)."""
    import gemmi
    from scipy.spatial import cKDTree

    st = gemmi.read_structure(str(path))
    st.remove_hydrogens()
    st.remove_waters()
    rows, X = [], []
    for ch in st[0]:
        for res in ch:
            for a in res:
                if a.altloc in ("\0", "A"):
                    rows.append((ch.name, res.seqid.num, res.name, a.name))
                    X.append(a.pos.tolist())
    X = np.array(X)
    out = []
    for a, b in cKDTree(X).query_pairs(OVERLAP, output_type="ndarray"):
        ra, rb = rows[a], rows[b]
        lo, hi = (ra, rb) if ra[1] < rb[1] else (rb, ra)
        link = ra[0] == rb[0] and abs(ra[1] - rb[1]) == 1 and ((lo[3], hi[3]) in (("C", "N"), ("O3'", "P")) or (hi[2] == "PHE" and (lo[3], hi[3]) == ("O3'", "C")))
        if ra[:2] != rb[:2] and not link:
            out.append((round(float(np.linalg.norm(X[a] - X[b])), 2), ":".join(map(str, ra)), ":".join(map(str, rb))))
    return {"n_heavy_atoms": len(X), "pairs": sorted(out)}


def signed_volume(xa, xb, xc, xe):
    """Eq. si:amber-signed-volume."""
    return float((xa - xe) @ np.cross(xb - xe, xc - xe))


def dihedral(x1, x2, x3, x4):
    """Eq. si:amber-dihedral, degrees."""
    b1, b2, b3 = x2 - x1, x3 - x2, x4 - x3
    return float(np.degrees(np.arctan2(np.linalg.norm(b2) * (b1 @ np.cross(b2, b3)), np.cross(b1, b2) @ np.cross(b2, b3))))


def calc_stereo():
    """The signed volume at one stereocenter and the dihedral across one double bond of the generated aurodox and of
    the 1HA3 ligand. Neighbors and their order come from ``aurodox_stereo.geometry`` (the audit of the paper)."""
    from rdkit import Chem

    from scripts.paper import aurodox_stereo as AS

    mol = Chem.RemoveHs(pickle.load(open(AS.CCD, "rb")))
    names = [a.GetProp("name") for a in mol.GetAtoms()]
    centres, bonds = AS.geometry(mol)
    _lo, _hi, dump_names = AS.ligand_slice(ES / AURODOX)
    order = [dump_names.index(n) for n in names]
    Y = np.load(XTAL_MAU, allow_pickle=True)["lig_ref"].astype(float)[order]  # the 1HA3 ligand, CCD atom order
    Xg = AS.read_cif_ligand(ES / AURODOX, names)
    idx, _nm, nb = next(c for c in centres if c[1] == CENTER)
    assert len(nb) == 4
    a, b, c, e = nb
    q = next(q for q in bonds if q[4] == BOND)
    out = {"cif": str(ES / AURODOX), "names": names, "gen": Xg, "xtal": Y, "centre": idx, "abce": (a, b, c, e), "bond": q[:4],
           "centre_names": [names[i] for i in (a, b, c, e)], "bond_names": [names[i] for i in q[:4]]}
    for key, Z in (("gen", Xg), ("xtal", Y)):
        out[f"xi_{key}"] = signed_volume(Z[a], Z[b], Z[c], Z[e])
        out[f"phi_{key}"] = dihedral(*(Z[i] for i in q[:4]))
        assert abs(out[f"xi_{key}"] - AS.signed_volume(Z, idx, nb)) < 1e-9
        assert abs(out[f"phi_{key}"] - AS.dihedral(Z, *q[:4])) < 1e-6  # the audit's formula gives the same angle
        out[f"all_xi_{key}"] = {nm: AS.signed_volume(Z, i, n_) for i, nm, n_ in centres}
        out[f"all_phi_{key}"] = {qq[4]: AS.dihedral(Z, *qq[:4]) for qq in bonds}
    out["mirrored"] = [nm for nm in out["all_xi_gen"] if np.sign(out["all_xi_gen"][nm]) != np.sign(out["all_xi_xtal"][nm])]
    out["flipped"] = [nm for nm in out["all_phi_gen"] if (abs(out["all_phi_gen"][nm]) < 90) != (abs(out["all_phi_xtal"][nm]) < 90)]
    return out


def calc_all():
    return {"turn": calc_turn(), "fold": calc_fold(), "ov": calc_overlaps(), "stereo": calc_stereo()}


def numbers(D, ensemble=True):
    t, f, o, s = D["turn"], D["fold"], D["ov"], D["stereo"]
    rows = o["rows"]
    n = {"A_turn": {"structures": t["cif"], "fixed": f"C-alpha of residues {DOM_II_III[0]}-{DOM_II_III[1]} ({t['n_fixed']} atoms)",
                    "moving": f"C-alpha of residues {DOM_I[0]}-{DOM_I[1]} ({t['n_moving']} atoms)", "theta_deg": t["theta"],
                    "trace_R": float(np.trace(t["R"])), "eigenvalue_angles_deg": sorted(float(np.degrees(np.angle(v))) for v in t["eig"]),
                    "rmsd_fixed_after_fit_A": t["fit_fixed"], "rmsd_domain_I_before_A": t["before"], "rmsd_domain_I_after_R_star_A": t["residual"],
                    "slide_along_axis_A": t["slide"], "axis": t["axis"].tolist(), "axis_point": t["point"].tolist(),
                    "other_pairs": {" -> ".join(p): calc_turn(*p)["theta"] for p in (("ternary-couple_S1.cif", "ternary-couple_S2.cif"),)}},
         "B_fold": {k: {"structure": f[k]["cif"], "dssp_40_62": f[k]["switch"], "dssp_51_57": f[k]["window"], "n_H_in_51_57": f[k]["n_H"],
                        "n_E_in_40_62": f[k]["n_E"], "n_E_in_51_57": f[k]["n_E_window"], "helix": f[k]["helix"], "strand": f[k]["strand"],
                        "hbonds_O_to_N": [(a, d, round(e, 2), round(float(np.linalg.norm(xn - xo)), 2)) for a, d, e, xo, xn in f[k]["hbonds"]]}
                    for k in f},
         "C_overlaps": {"structure": o["cif"], "n_heavy_atoms": len(rows), "N_ov": len(o["overlaps"]),
                        "pairs": [(round(d, 3), atom_tag(rows[a]), atom_tag(rows[b])) for d, a, b, _l in o["overlaps"]],
                        "pairs_of_different_residues_below_1.80_with_covalent_links": o["n_literal"],
                        "covalent_links_below_1.80": {k: sum(1 for p in o["pairs"] if p[0] < OVERLAP and p[3] == k) for k in ("peptide", "phosphodiester", "ester")},
                        "d_A76_O3'_Phe_CA": o["d_o3_ca"], "d_A76_O3'_Phe_C": o["d_o3_c"], "angle_O3'_C_CA_deg": o["angle_o3_c_ca"],
                        "eight_representatives": o["representatives"], "crystal_1TTT": crystal_overlaps()},
         "D_E_stereo": {"structure": s["cif"], "reference": str(XTAL_MAU), "center": CENTER, "a_b_c_e": s["centre_names"],
                        "Xi_generated_A3": s["xi_gen"], "Xi_1HA3_A3": s["xi_xtal"], "bond": BOND, "atoms_1_2_3_4": s["bond_names"],
                        "phi_generated_deg": s["phi_gen"], "phi_1HA3_deg": s["phi_xtal"], "mirrored_centers_of_this_structure": s["mirrored"],
                        "flipped_bonds_of_this_structure": s["flipped"], "Xi_all_generated": s["all_xi_gen"], "Xi_all_1HA3": s["all_xi_xtal"],
                        "phi_all_generated": s["all_phi_gen"], "phi_all_1HA3": s["all_phi_xtal"]}}
    if ensemble:
        n["B_fold"]["stored_independent_structures"] = calc_fold_ensemble()
    n["printed"] = printed(D)
    return n


def printed(D):
    """The strings of the figure, as they appear."""
    t, f, o, s = D["turn"], D["fold"], D["ov"], D["stereo"]
    return {"A": {"theta": f"{t['theta']:.0f}°"},
            "B": {"helix": f"n_H = {f['helix']['n_H']}", "hairpin": f"n_E = {f['hairpin']['n_E']}", "rule": f"n_H >= {N_HELIX}, n_E >= {N_STRAND}"},
            "C": {"N_ov": len(o["overlaps"]), "pair": f"{o['d_o3_ca']:.2f} Å", "threshold": f"{OVERLAP:.2f} Å"},
            "D": {"1HA3": f"{s['xi_xtal']:+.1f} Å^3", "generated": f"{s['xi_gen']:+.1f} Å^3"},
            "E": {"1HA3": f"{s['phi_xtal']:.1f}°", "generated": f"{s['phi_gen']:.1f}°"}}


def jsonable(x):
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    return x


# ---------------------------------------------------------------------------------------------------------------------
# PyMOL scenes (the helpers of cv_definitions: one camera per whole view, close-ups by ``zoom_view``)

#: slots (inches, width by height) that the renders fill; compose() lays the figure out with the same numbers
SLOT = {"turn": (2.30, 1.76), "fold_whole": (0.85, 1.00), "fold_zoom": (1.38, 1.00), "ov_whole": (2.10, 1.45), "ov_zoom": (1.45, 1.45),
        "mau_xi_whole": (0.80, 1.00), "mau_phi_whole": (1.00, 1.00), "mau_zoom": (1.00, 1.00)}
FRAME = (44, 62)  # residues of the switch that the close-ups of panel B hold


def px(inches):
    return CV.px(inches)


def size_of(slot):
    return (px(SLOT[slot][0]), px(SLOT[slot][1]))


def zoom_shot(stem, view, size, box, slot, **layers):
    """The pixel box of a whole view rendered again as a close-up of the height of ``slot``: the same camera, enlarged."""
    k = px(SLOT[slot][1]) / (box[3] - box[1])
    zsize = (int(round((box[2] - box[0]) * k)), int(round((box[3] - box[1]) * k)))
    return CV.shot(stem, CV.zoom_view(view, size, box), zsize, **layers)


def unit(v):
    v = np.asarray(v, float)
    return v / np.linalg.norm(v)


def scene_turn(D):
    """Two states of EF-Tu with GDP superposed on domains II-III, seen down the axis of the turn of domain I."""
    t = D["turn"]
    cmd, rpi = CV.cmd, CV.rpi
    CV.reset()
    rpi.load(t["cif"][0], "m0")
    rpi.load(t["cif"][1], "cur")
    cmd.remove("(m0 or cur) and not polymer")
    CV.move("cur", t["Rf"], t["tf"])
    n, c = t["axis"], t["point"]
    dom1, core = f"resi {DOM_I[0]}-{DOM_I[1]}", f"resi {DOM_II_III[0]}-{DOM_II_III[1]}"
    fixed = rpi.centroid(f"m0 and name CA and {core}")
    # the axis points at the reader (a turn by +theta runs counterclockwise); the bisector of the two radii points up,
    # so that domain I swings across the top of the picture
    r0, r1 = t["c0"] - c, t["c1"] - c
    up = unit(unit(r0 - (r0 @ n) * n) + unit(r1 - (r1 @ n) * n))
    right = np.cross(up, n)
    size = size_of("turn")
    pts = np.vstack([rpi.xyz(f"{o} and name CA") for o in ("m0", "cur")])
    view, _h = CV.fit_view(right, up, pts, size[0] / size[1], pad=2.0)
    CV.shot("turn", view, size, ghost=[(f"m0 and {dom1}", "cartoon", "ghost_solid")],
            top=[(f"cur and {core}", "cartoon", "sage"), (f"cur and {dom1}", "cartoon", "gold")], ghost_alpha=0.95)
    CV.SHOTS["turn"]["fixed_centroid"] = [float(v) for v in fixed]


def dssp_cartoon(obj, cif):
    """Cartoon classes from DSSP (H alpha-helix, E strand, everything else loop) and the residues of each class."""
    cmd = CV.cmd
    letters, _hb = dssp_of(*read_atoms(cif))
    ss = {str(i + 1): {"H": "H", "E": "S"}.get(c, "L") for i, c in enumerate(letters)}
    cmd.alter(f"{obj} and polymer", "ss = ss_of[resi]", space={"ss_of": ss})
    cmd.rebuild(obj)
    return ([i + 1 for i, c in enumerate(letters) if c == "H"], [i + 1 for i, c in enumerate(letters) if c == "E"])


def scene_fold(D):
    """Switch I of two states of EF-Tu with GDP, superposed on the rest of domain I: one whole view, two close-ups."""
    f = D["fold"]
    cmd, rpi = CV.cmd, CV.rpi
    CV.reset()
    rpi.load(f["helix"]["cif"], "hel")
    rpi.load(f["hairpin"]["cif"], "pin")
    cmd.remove("(hel or pin) and not polymer")
    sw = f"resi {SWITCH[0]}-{SWITCH[1]}"
    rest = f"resi {DOM_I[0]}-{SWITCH[0] - 1}+{SWITCH[1] + 1}-{DOM_I[1]}"
    X0 = rpi.xyz("pin")
    rpi.fit(f"pin and {rest}", f"hel and {rest}")
    R, t = CV.kabsch(X0, rpi.xyz("pin"))  # the rigid motion PyMOL applied
    cls = {o: dssp_cartoon(o, f[k]["cif"]) for o, k in (("hel", "helix"), ("pin", "hairpin"))}
    # camera: the hairpin face on and the helix from its side, both from the open side of the switch, long axis across
    pts = np.vstack([rpi.xyz(f"{o} and name CA and {sw}") for o in ("hel", "pin")])
    normal = CV.pca_axes(rpi.xyz(f"pin and name CA and resi {WINDOW[0] + 3}-{SWITCH[1] - 1}"))[2]
    helix = CV.pca_axes(rpi.xyz(f"hel and name CA and resi {WINDOW[0]}-{WINDOW[1]}"))[0]
    z = unit(normal - (normal @ helix) * helix)
    prot = rpi.xyz(f"hel and name CA and not {sw}")
    z = z * CV.open_side(z, pts, prot, radius=12.0)
    ax = CV.pca_axes(pts)
    right = unit(ax[0] - (ax[0] @ z) * z)
    up = np.cross(z, right)
    whole = size_of("fold_whole")
    view, _h = CV.fit_view(right, up, rpi.xyz("hel and name CA"), whole[0] / whole[1], pad=2.0)

    def items(o):
        h, e = cls[o]
        out = [(f"{o} and {sw}", "cartoon", "sage")]
        hs, es = [r for r in h if SWITCH[0] <= r <= SWITCH[1]], [r for r in e if SWITCH[0] <= r <= SWITCH[1]]
        if hs:
            out.append((f"{o} and {CV.resi_sel(hs)}", "cartoon", "slate"))
        if es:
            out.append((f"{o} and {CV.resi_sel(es)}", "cartoon", "gold"))
        return out

    CV.shot("fold_whole", view, whole, under=[(f"hel and not {sw}", "cartoon", "sage")], top=items("hel"), under_alpha=0.55)
    held = np.vstack([rpi.xyz(f"{o_} and name CA and resi {FRAME[0]}-{FRAME[1]}") for o_ in ("hel", "pin")])
    box = CV.box_around(held, view, whole, 3.2, SLOT["fold_zoom"][0] / SLOT["fold_zoom"][1])
    CV.SHOTS["fold_whole"]["box"] = box
    near = "{o} and not ({sw}) and (byres ({o} and polymer within 12 of ({o} and {sw})))"
    for o, k in (("hel", "helix"), ("pin", "hairpin")):
        zoom_shot(f"fold_{k}", view, whole, box, "fold_zoom", under=[(near.format(o=o, sw=sw), "cartoon", "ghost_solid")],
                  top=items(o), under_alpha=0.45)
    CV.SHOTS["fold_hairpin"]["move"] = {"R": np.asarray(R).tolist(), "t": np.asarray(t).tolist()}


TRNA_BLUE, LIG_DARK = "#7b8fc4", "#27356b"  # the tRNA and the nucleotide as in the EF-Tu figures of the main text


def atom_sel(obj, r):
    return f"{obj} and chain {r[0]} and resi {r[1]} and name {r[3]}"


def scene_overlap(D):
    """The ternary complex with its overlapping pairs, and the close-up of the pair at the ester."""
    o = D["ov"]
    rows, X = o["rows"], o["X"]
    cmd, rpi = CV.cmd, CV.rpi
    CV.reset()
    cmd.set_color("trna", CV.st.rgb(TRNA_BLUE))
    cmd.set_color("lig_dark", CV.st.rgb(LIG_DARK))
    rpi.load(o["cif"], "tc")
    # PyMOL joins atoms by distance, so it would draw every overlap as a bond: only the ester joins Phe to A76
    for _d, a, b, _l in o["overlaps"]:
        cmd.unbond(atom_sel("tc", rows[a]), atom_sel("tc", rows[b]))
    cmd.unbond("tc and chain E", "tc and not chain E")
    cmd.bond(atom_sel("tc", rows[o["o3"]]), atom_sel("tc", rows[o["c"]]))
    # camera: the flattest view of the complex, leaned as little as needed to put the O3'-C-alpha pair in the page,
    # from the side on which the ester is nearer than the middle of the complex
    cmd.orient("tc and polymer")
    m = np.array(cmd.get_view()[:9]).reshape(3, 3)
    pair = unit(X[o["ca"]] - X[o["o3"]])
    z = unit(m[:, 2] - (m[:, 2] @ pair) * pair)
    P = rpi.xyz("tc and polymer")
    if (X[o["o3"]] - P.mean(0)) @ z < 0:
        z = -z
    right = unit(m[:, 0] - (m[:, 0] @ z) * z)
    up = np.cross(z, right)
    whole = size_of("ov_whole")
    view, _h = CV.fit_view(right, up, P, whole[0] / whole[1], pad=2.0)
    lig = "tc and (resn GNP or chain E)"
    cmd.set_bond("stick_radius", 0.75, lig)
    CV.shot("ov_whole", view, whole, under=[("tc and chain A", "cartoon", "sage"), ("tc and chain B", "cartoon", "trna")],
            top=[(lig, "sticks", "el:lig_dark")])
    site = [X[k] for k, r in enumerate(rows) if (r[0], r[1]) in (("B", 76), ("E", 1))]
    site += [X[k] for _d, a, b, _l in o["overlaps"] for k in (a, b) if np.linalg.norm((X[a] + X[b]) / 2 - X[o["o3"]]) < 9.0]
    box = CV.box_around(np.array(site), view, whole, 1.6, SLOT["ov_zoom"][0] / SLOT["ov_zoom"][1])
    CV.SHOTS["ov_whole"]["box"] = box
    a76, phe = "tc and chain B and resi 76", "tc and chain E"
    near = f"tc and polymer and not ({a76}) and (byres (tc and polymer within 9 of ({phe})))"
    # every overlapping pair that falls into the box is drawn with its two residues
    inside, extra = [], []
    for k_, (_d, a, b, _l) in enumerate(o["overlaps"]):
        q = CV.st.project((X[a] + X[b]) / 2, view, *whole)[0]
        if box[0] < q[0] < box[2] and box[1] < q[1] < box[3]:
            inside.append(k_)
            for r in (rows[a], rows[b]):
                if (r[0], r[1]) not in (("B", 76), ("E", 1)):
                    extra.append((f"tc and chain {r[0]} and resi {r[1]}" + ("" if r[0] == "B" else " and not name N+C+O"), "sticks", "el:trna" if r[0] == "B" else "el:sage"))
    CV.SHOTS["ov_whole"]["inside"] = inside
    cmd.set_bond("stick_radius", 0.20, "tc and polymer or tc and chain E")
    zoom_shot("ov_zoom", view, whole, box, "ov_zoom", under=[(near, "cartoon", "sage"), ("tc and chain B and resi 70-74", "cartoon", "trna")],
              top=extra + [(a76, "sticks", "el:trna"), (phe, "sticks", "el:gold")], under_alpha=0.30)


def mau_objects(s):
    """The generated antibiotic and a copy with the coordinates of the 1HA3 ligand, both with the bonds of the CCD."""
    from rdkit import Chem

    from scripts.paper import aurodox_stereo as AS

    cmd, rpi = CV.cmd, CV.rpi
    rpi.load(s["cif"], "gen")
    cmd.remove("gen and not resn MAU")
    mol = Chem.RemoveHs(pickle.load(open(AS.CCD, "rb")))
    names = s["names"]
    cmd.unbond("gen", "gen")
    for b in mol.GetBonds():
        cmd.bond(f"gen and name {names[b.GetBeginAtomIdx()]}", f"gen and name {names[b.GetEndAtomIdx()]}")
    cmd.create("xt", "gen")
    return names


def place(obj, names, Z):
    lut = {n: tuple(float(v) for v in z) for n, z in zip(names, Z)}
    CV.cmd.alter_state(1, obj, "(x, y, z) = lut[name]", space={"lut": lut})


def sphere(n=20000):
    k = np.arange(n) + 0.5
    ph, th = np.arccos(1 - 2 * k / n), np.pi * (1 + 5 ** 0.5) * k
    return np.stack([np.cos(th) * np.sin(ph), np.sin(th) * np.sin(ph), np.cos(ph)], axis=1)


def fan_metrics(frag, z):
    """Of a stereocenter (rows center, a, b, c, e) seen along z: the shortest projected vector from e, the smallest
    angle between two of them, the projected distance of the center from e and from the nearest of the three vectors,
    and how far e lies in front of the other four atoms."""
    ce, a, b, c, e = frag
    flat = lambda v: v - (v @ z) * z  # noqa: E731
    V = np.array([flat(a - e), flat(b - e), flat(c - e)])
    L = np.linalg.norm(V, axis=1)
    ang = min(np.degrees(np.arccos(np.clip(V[i] @ V[j] / L[i] / L[j], -1, 1))) for i, j in ((0, 1), (0, 2), (1, 2)))
    pc = flat(ce - e)
    clear = min(np.linalg.norm(pc - np.clip(pc @ v / (v @ v), 0, 1) * v) for v in V)
    return L.min(), ang, np.linalg.norm(pc), clear, min((e - x) @ z for x in (a, b, c, ce))


def fan_view(frags):
    """The line of sight (towards the reader) for the three vectors e->a, e->b, e->c of a stereocenter: e in front, the
    three vectors spread wide and none of them short, the center out from behind e and clear of the vectors."""
    best = None
    for z in sphere():
        score = 9.0
        for frag in frags:
            L, ang, off, clear, front = fan_metrics(frag, z)
            score = min(score, L / 1.3, ang / 85.0, clear / 0.33, off / 0.5, 1.0 if front > 0.2 else 0.0)
        if best is None or score > best[0]:
            best = (score, z)
    return best[1]


def scene_stereo(D):
    """One stereocenter and one double bond of the generated antibiotic (whole view and close-up, one camera per
    site) and the same atoms of the 1HA3 ligand, superposed on three atoms of the site and seen with that camera."""
    s = D["stereo"]
    cmd = CV.cmd
    CV.reset()
    names = mau_objects(s)
    G, Y = s["gen"], s["xtal"]
    place("gen", names, G)
    zslot = SLOT["mau_zoom"]
    a, b, c, e = s["abce"]
    ce = s["centre"]
    q = list(s["bond"])
    jobs = {}
    # D: the crystal ligand on the center, e and a of the generated one
    R, t = CV.kabsch(Y[[ce, e, a]], G[[ce, e, a]])
    Yd = Y @ R.T + t
    z = fan_view([G[[ce, a, b, c, e]], Yd[[ce, a, b, c, e]]])
    long_axis = CV.pca_axes(G - np.outer(G @ z, z))[0]  # the antibiotic upright in its narrow slot
    up = unit(long_axis - (long_axis @ z) * z)
    if (G[a] - G[e]) @ up < 0:
        up = -up
    jobs["xi"] = (np.cross(up, z), up, [ce, a, b, c, e], Yd, (R, t))
    # E: the crystal ligand on atoms 1, 2, 3 of the generated one; the plane of the four atoms in the page, b2 across
    R, t = CV.kabsch(Y[q[:3]], G[q[:3]])
    Ye = Y @ R.T + t
    z = CV.pca_axes(G[q])[2]
    b2 = unit(G[q[2]] - G[q[1]])
    right = unit(b2 - (b2 @ z) * z)
    up = np.cross(z, right)
    if (G[q[0]] - G[q[1]]) @ up > 0:  # atom 1 below the bond
        z, up = -z, -up
    jobs["phi"] = (right, up, q, Ye, (R, t))
    cmd.set("sphere_scale", 0.14)
    for key, (right, up, site, Ys, (R, t)) in jobs.items():
        whole = size_of(f"mau_{key}_whole")
        view, _h = CV.fit_view(right, up, G, whole[0] / whole[1], pad=1.6)
        cmd.set_bond("stick_radius", 0.34, "gen")
        CV.shot(f"mau_{key}_whole", view, whole, top=[("gen", "sticks", "el:gold")])
        box = CV.box_around(np.vstack([G[site], Ys[site]]), view, whole, 1.25, zslot[0] / zslot[1])
        CV.SHOTS[f"mau_{key}_whole"]["box"] = box
        place("xt", names, Ys)
        cmd.set_bond("stick_radius", 0.085, "gen or xt")
        atoms = "name " + "+".join(names[i] for i in site)
        for obj, kind, col in (("gen", "gen", "el:gold"), ("xt", "xtal", "el:slate")):
            # the atoms of the formula as balls on sticks, the rest of the antibiotic faint
            zoom_shot(f"mau_{key}_{kind}", view, whole, box, "mau_zoom", under=[(f"{obj} and not ({atoms})", "sticks", col)],
                      top=[(f"{obj} and ({atoms})", "sticks", col), (f"{obj} and ({atoms})", "spheres", col)], under_alpha=0.40)
        CV.SHOTS[f"mau_{key}_xtal"]["move"] = {"R": np.asarray(R).tolist(), "t": np.asarray(t).tolist()}


SCENES = {"turn": scene_turn, "fold": scene_fold, "overlap": scene_overlap, "stereo": scene_stereo}


def render(D, out, only=None):
    doc = out / "renders/render.json"
    CV.SHOTS = json.loads(doc.read_text()) if doc.exists() else {}
    CV.start_pymol(out)
    for name, fn in SCENES.items():
        if only and name not in only:
            continue
        print("scene", name, flush=True)
        fn(D)
        doc.write_text(json.dumps(CV.SHOTS, indent=1))
    from scripts.paper import perfect_look

    perfect_look.uninstall(CV.st)


# ---------------------------------------------------------------------------------------------------------------------
# the figure


class Page(SP.Page):
    """The page of ``sampling_pedagogy`` (inches from the bottom-left corner) with text helpers; renders keep their pixels."""

    def text(self, x, y, s, **kw):
        kw = {"fontsize": FS["note"], "color": INK, "ha": "left", "va": "baseline", **kw}
        return self.fig.text(x / W, y / self.H, s, **kw)

    def width(self, s, **kw):
        t = self.text(0, 0, s, **kw)
        w = t.get_window_extent(self.fig.canvas.get_renderer()).width / self.fig.dpi
        t.remove()
        return w

    def tokens(self, x, y, toks, fontsize, draw=True):
        """One formula with pieces in different colors, each (math source without the dollars, color). The whole formula
        is set once per color and each copy is clipped to the pieces of that color, so the glyphs sit where the formula
        puts them; a piece ends where the formula up to and including it ends. Returns the right end."""
        from matplotlib.patches import Rectangle

        full = "$" + "".join(src for src, _c in toks) + "$"
        edges, done = [x - 0.05], ""
        for src, _c in toks:
            done += src
            edges.append(x + self.width(f"${done}$", fontsize=fontsize) + 0.008)
        edges[-1] += 0.05
        if draw:
            for k, (_src, col) in enumerate(toks):
                t = self.text(x, y, full, color=col, fontsize=fontsize)
                t.set_clip_path(Rectangle((edges[k] / W, (y - 0.25) / self.H), (edges[k + 1] - edges[k]) / W, 0.6 / self.H, transform=self.fig.transFigure))
        return x + self.width(full, fontsize=fontsize)

    def swatch(self, x, y, col, size=0.10):
        from matplotlib.patches import Rectangle

        self.fig.add_artist(Rectangle((x / W, (y - 0.005) / self.H), size / W, size / self.H, fc=col, ec=INK, lw=0.6, transform=self.fig.transFigure))

    def save(self, path):
        import pymupdf

        from scripts.paper.prx_figures.evals import truetype_fonts

        self.fig.savefig(path, dpi=DPI)
        truetype_fonts.fix(str(path))  # CMU Serif as TrueType outlines, for the viewer of Overleaf
        pymupdf.open(path)[0].get_pixmap(dpi=170).save(path.with_suffix(".png"))  # the preview is the PDF as a viewer draws it


def show(pg, x, y, w, h, shot, frame=False):
    """``cv_definitions.show`` with the render embedded pixel for pixel (resampling leaves a hairline at an edge)."""
    ax = CV.show(pg, x, y, w, h, shot, frame=frame)
    ax.images[0].set_interpolation("none")
    return ax


def white(width=2.6):
    return CV.halo(width)


def arrow(ax, p, q, color, lw=1.5, ms=8.5, shrink=(0.0, 0.0), z=7):
    """A thin arrow over a white outline, in the pixel coordinates of a render."""
    from matplotlib.patches import FancyArrowPatch

    for col, w, zz in (("white", lw + 1.5, z), (color, lw, z + 1)):
        ax.add_patch(FancyArrowPatch(tuple(p), tuple(q), arrowstyle="-|>", mutation_scale=ms, color=col, lw=w, shrinkA=shrink[0],
                                     shrinkB=shrink[1], joinstyle="miter", capstyle="butt", zorder=zz))


def fig_diagnostics(plt, D, S, out):
    from matplotlib.lines import Line2D
    from matplotlib.patches import Rectangle

    t, f, o, s = D["turn"], D["fold"], D["ov"], D["stereo"]
    H = 6.56
    pg = Page(plt, H)
    yT = H - 0.27
    proj, leader = CV.proj, CV.leader

    # ---- A: the turn of domain I between two states
    pg.letter(0.10, yT, "A")
    pg.text(0.40, yT, r"$\theta=\arccos\left[(\mathrm{tr}\,\mathbf{R}_{\star}-1)/2\right]$", fontsize=FS["label"])
    sh = S["turn"]
    aw, ah = SLOT["turn"]
    yA = yT - 0.14 - ah
    ax = show(pg, 0.10, yA, aw, ah, sh)
    Wp, Hp = sh["size"]
    n, c = t["axis"], t["point"]
    pc, p0, p1 = (proj(sh, v)[0] for v in (c, t["c0"], t["c1"]))
    for q in (p0, p1):
        ax.plot([pc[0], q[0]], [pc[1], q[1]], color="white", lw=2.8, solid_capstyle="round", zorder=4)
        ax.plot([pc[0], q[0]], [pc[1], q[1]], color=INK, lw=LW["thin"], solid_capstyle="round", zorder=5)
    ax.plot(*p0, "o", ms=4.8, mfc="#c3ccc6", mec=INK, mew=0.8, zorder=7)
    ax.plot(*p1, "o", ms=4.8, mfc=GOLD, mec=INK, mew=0.8, zorder=7)
    # the arc: the radius of the first state turned about the axis by 0 ... theta (Rodrigues' formula), projected
    r0 = (t["c0"] - c) - ((t["c0"] - c) @ n) * n
    al = np.radians(np.linspace(0.0, t["theta"], 90))
    arc = proj(sh, c + 0.50 * (np.outer(np.cos(al), r0) + np.outer(np.sin(al), np.cross(n, r0))))
    ax.plot(arc[:-4, 0], arc[:-4, 1], color="white", lw=3.3, solid_capstyle="butt", zorder=5)
    ax.plot(arc[:-4, 0], arc[:-4, 1], color=INK, lw=1.4, solid_capstyle="butt", zorder=6)
    tip = arc[-1] - arc[-6]  # the head: a triangle along the end of the arc (the y axis of a render points down)
    ax.plot(*arc[-4], marker=(3, 0, np.degrees(np.arctan2(-tip[1], tip[0])) - 90.0), ms=8.0, mfc=INK, mec="white", mew=0.7, zorder=7)
    ax.plot(*pc, "o", ms=8.2, mfc="white", mec=INK, mew=1.2, zorder=8)  # the axis, end on
    ax.plot(*pc, "o", ms=2.4, mfc=INK, mec=INK, zorder=9)
    mid = arc[len(arc) // 2]
    off = (mid - pc) / np.linalg.norm(mid - pc)
    ax.text(*(pc + 0.78 * np.linalg.norm(p0 - pc) * off), rf"$\theta={t['theta']:.0f}^\circ$", fontsize=FS["label"], ha="center", va="center",
            color=INK, zorder=10, bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.86))
    leader(ax, "axis", pc, (0.36 * Wp, 0.955 * Hp), ha="right", shrink=5.0)
    leader(ax, "I", p1 + np.array([-0.10 * Wp, -0.12 * Hp]), (0.02 * Wp, 0.10 * Hp), ha="left", color=GOLD_D, fontsize=FS["label"], shrink=1.0)
    fixed = proj(sh, np.array(sh["fixed_centroid"]))[0]
    leader(ax, "II–III", fixed + np.array([0.08 * Wp, -0.02 * Hp]), (0.995 * Wp, 0.66 * Hp), ha="right", color=SAGE_D, fontsize=FS["label"], shrink=1.0)

    # ---- B: the secondary structure of switch I
    wl, hl = SLOT["fold_whole"]
    fw, fh = SLOT["fold_zoom"]
    gap_f = 0.18
    xB = 6.43 - (wl + 0.12 + 2 * fw + gap_f)
    pg.letter(xB, yT, "B")
    x = xB + 0.32
    for col, txt in ((SLATE, rf"$n_{{\mathrm{{H}}}}\geq{N_HELIX}$"), (GOLD, rf"$n_{{\mathrm{{E}}}}\geq{N_STRAND}$")):
        pg.swatch(x, yT, col)
        pg.text(x + 0.15, yT, txt, fontsize=FS["label"])
        x += 0.15 + pg.width(txt, fontsize=FS["label"]) + 0.26
    pg.fig.add_artist(Line2D([x / W, (x + 0.24) / W], [(yT + 0.045) / H] * 2, color=INK, lw=LW["thin"], ls=HB_LS, marker="o", ms=2.6, mfc=INK, mec="white", mew=0.6))
    pg.text(x + 0.30, yT, r"$\mathrm{O}_i\cdots\mathrm{N}_j$", fontsize=FS["label"])
    yF = yT - 0.14 - fh
    ax_w = show(pg, xB, yF + fh - hl, wl, hl, S["fold_whole"])
    CV.dashed_box(ax_w, S["fold_whole"]["box"])
    xs = (xB + wl + 0.12, xB + wl + 0.12 + fw + gap_f)
    cell = fw / (SWITCH[1] - SWITCH[0] + 1)
    for x0, key, lab, col in ((xs[0], "helix", "H", SLATE_D), (xs[1], "hairpin", "E", GOLD_D)):
        shz = S[f"fold_{key}"]
        axz = show(pg, x0, yF, fw, fh, shz, frame=True)
        if key == "helix":
            CV.link(pg, ax_w, S["fold_whole"]["box"], axz, "right")
        for a_, d_, _e, xo, xn in f[key]["hbonds"]:
            if abs(a_ - d_) < 3:  # the weak contacts of neighbors two apart are left out of the drawing
                continue
            u, v = proj(shz, CV.moved(shz, xo))[0], proj(shz, CV.moved(shz, xn))[0]
            axz.plot([u[0], v[0]], [u[1], v[1]], color="white", lw=2.5, solid_capstyle="round", zorder=4)
            axz.plot([u[0], v[0]], [u[1], v[1]], color=INK, lw=LW["thin"], ls=HB_LS, zorder=5)
            axz.plot([u[0], v[0]], [u[1], v[1]], ls="", marker="o", ms=2.6, mfc=INK, mec="white", mew=0.6, zorder=6)
        # the DSSP letter of every residue of the switch as a strip of cells, the window of the helix count outlined
        ys = yF - 0.10 - 0.13
        for k, ch in enumerate(f[key]["switch"]):
            fc = {"H": SLATE, "E": GOLD}.get(ch, "white")
            pg.fig.add_artist(Rectangle(((x0 + k * cell) / W, ys / H), cell / W, 0.13 / H, fc=fc, ec="0.45", lw=0.6, transform=pg.fig.transFigure))
        # the residues over which the count runs: the window for helical residues, the whole switch for strand residues
        k0, k1 = (WINDOW[0] - SWITCH[0], WINDOW[1] - SWITCH[0] + 1) if lab == "H" else (0, SWITCH[1] - SWITCH[0] + 1)
        pg.fig.add_artist(Rectangle(((x0 + k0 * cell) / W, (ys - 0.025) / H), (k1 - k0) * cell / W, 0.18 / H, fill=False, ec=INK, lw=1.1,
                                    transform=pg.fig.transFigure, zorder=5))
        pg.text(x0, ys - 0.20, f"{SWITCH[0]}", ha="left")
        if lab == "H":
            pg.text(x0 + (k0 + k1) / 2 * cell, ys - 0.20, f"{WINDOW[0]}–{WINDOW[1]}", ha="center")
        pg.text(x0 + fw, ys - 0.20, f"{SWITCH[1]}", ha="right")
        cnt = f[key]["n_H"] if lab == "H" else f[key]["n_E"]
        pg.text(x0 + fw / 2, ys - 0.42, rf"$n_{{\mathrm{{{lab}}}}}={cnt}$", ha="center", fontsize=FS["label"], color=col)
    yB = yF - 0.10 - 0.13 - 0.42

    # ---- C: heavy-atom overlaps
    yC = min(yA, yB) - 0.38
    pg.letter(0.10, yC, "C")
    pg.text(0.40, yC, r"$N_{\mathrm{ov}}=\sum_{a<b}\,\mathbf{1}[\mathrm{res}(a)\neq\mathrm{res}(b)]\;\,\mathbf{1}[a\nsim b]\;\,\mathbf{1}[d_{ab}<1.80\ \mathrm{\AA}]$",
            fontsize=FS["label"])
    rows, X = o["rows"], o["X"]
    ww, wh = SLOT["ov_whole"]
    zw, zh = SLOT["ov_zoom"]
    yv = yC - 0.20 - zh
    xz = 2.46
    ax_w = show(pg, 0.10, yv + (zh - wh) / 2, ww, wh, S["ov_whole"])
    ax_z = show(pg, xz, yv, zw, zh, S["ov_zoom"], frame=True)
    box = S["ov_whole"]["box"]
    CV.dashed_box(ax_w, box)
    CV.link(pg, ax_w, box, ax_z, "right")
    marks = ["o", "s"]
    drawn = []
    for k_, (d_, a_, b_, _l) in enumerate(o["overlaps"]):
        if k_ not in S["ov_whole"]["inside"]:  # a pair outside the box: a dot on the whole view
            ax_w.plot(*proj(S["ov_whole"], (X[a_] + X[b_]) / 2)[0], "o", ms=4.6, mfc=RUST, mec="white", mew=0.7, zorder=8)
            continue
        ester = {a_, b_} == {o["o3"], o["ca"]}
        mk = marks[0 if ester else 1]
        u, v = proj(S["ov_zoom"], X[a_])[0], proj(S["ov_zoom"], X[b_])[0]
        ax_z.plot([u[0], v[0]], [u[1], v[1]], color="white", lw=4.2, solid_capstyle="round", zorder=5)
        ax_z.plot([u[0], v[0]], [u[1], v[1]], color=RUST, lw=2.0, solid_capstyle="butt", zorder=6)
        for q in (u, v):
            ax_z.plot(*q, mk, ms=5.4 if ester else 4.9, mfc="white", mec=RUST, mew=1.3, zorder=7)
        ra, rb = sorted((rows[a_], rows[b_]), key=lambda r: r[0] != "B" if ester else r[0] != "A")
        drawn.append((mk, f"{res_name(ra)} {atom_name(ra[3])}, {res_name(rb)} {atom_name(rb[3])}", 0 if ester else 1))
    yk = yv - 0.21
    pg.fig.add_artist(Line2D([0.17 / W], [(yk + 0.045) / H], ls="", marker="o", ms=4.6, mfc=RUST, mec="white", mew=0.7))
    pg.text(0.27, yk, r"$d_{ab}<1.80$ Å")
    x = xz
    for mk, txt, _k in sorted(drawn, key=lambda q: q[2]):
        pg.fig.add_artist(Line2D([x / W, (x + 0.22) / W], [(yk + 0.045) / H] * 2, color=RUST, lw=2.0, marker=mk, ms=5.4 if mk == "o" else 4.9,
                                 mfc="white", mec=RUST, mew=1.3))
        pg.text(x + 0.32, yk, txt)
        x += 0.32 + pg.width(txt) + 0.26
    # the pairs of atoms of different residues by distance, without the covalent links
    xp, wp = 4.36, 2.02
    axp = pg.ax(xp, yv + 0.50, wp, 0.78)
    lo, hi = 1.30, 2.10
    near = [p_ for p_ in o["pairs"] if p_[3] is None and p_[0] < hi - 0.02]
    dd = np.array([p_[0] for p_ in near])
    is_ester = np.array([{p_[1], p_[2]} == {o["o3"], o["ca"]} for p_ in near])
    axp.axvspan(lo, OVERLAP, color=RUST, alpha=0.10, lw=0)
    axp.axvline(OVERLAP, color=RUST, lw=LW["thin"], ls=(0, (4, 2)))
    level = np.zeros(len(dd))
    for i in range(len(dd)):  # dots that would touch step up
        while any(abs(dd[i] - dd[j]) < 0.036 and level[j] == level[i] for j in range(i)):
            level[i] += 1
    for x_, l_, es in zip(dd, level, is_ester):
        axp.plot(x_, 0.5 + l_, "o", ms=5.4, mfc=RUST if x_ < OVERLAP else "#9a9a9a", mec=INK if es else "white", mew=1.1 if es else 0.6, zorder=4)
    axp.set_xlim(lo, hi)
    axp.set_ylim(0, 4.4)
    axp.set_yticks([])
    axp.spines["left"].set_visible(False)
    axp.set_xticks([1.4, 1.6, 1.8, 2.0], ["1.4", "1.6", "1.80", "2.0"])
    axp.set_xlabel(r"$d_{ab}$ (Å)", labelpad=1)
    axp.text((lo + OVERLAP) / 2, 4.25, rf"$N_{{\mathrm{{ov}}}}={len(o['overlaps'])}$", ha="center", va="top", fontsize=FS["label"], color=RUST)
    xe, le = dd[is_ester][0], level[is_ester][0]
    axp.annotate(f"{o['d_o3_ca']:.2f} Å", xy=(xe, 0.5 + le), xytext=(OVERLAP + 0.035, 3.45), fontsize=FS["note"], ha="left", va="center", color=INK,
                 arrowprops=dict(arrowstyle="-", color=LEAD, lw=LW["lead"], shrinkA=1.5, shrinkB=3.8))

    # ---- D, E: the handedness of a stereocenter and the dihedral across a double bond
    yD = yk - 0.44
    zs = SLOT["mau_zoom"][0]
    a, b, c_, e = s["abce"]
    q4 = list(s["bond"])
    G, Yx = s["gen"], s["xtal"]
    vec = (RUST, PLUM, TEAL)
    xa, xb, xc = (rf"(\mathbf{{x}}_{k}-\mathbf{{x}}_e)" for k in "abc")
    eq_d = [(r"\Xi=", INK), (xa, vec[0]), (r"\cdot[", INK), (xb, vec[1]), (r"\times", INK), (xc, vec[2]), ("]", INK)]
    b1, b2, b3 = ((rf"\mathbf{{b}}_{k}", vec[k - 1]) for k in (1, 2, 3))
    op = lambda s_: (s_, INK)  # noqa: E731
    eq_e = [op(r"\phi=\mathrm{atan2}\,(\Vert"), b2, op(r"\Vert\,"), b1, op(r"\cdot("), b2, op(r"\times"), b3, op(r"),\ ("), b1, op(r"\times"), b2,
            op(r")\cdot("), b2, op(r"\times"), b3, op("))")]
    gaps_e = (0.14, 0.14)
    xD, xE = 0.10, 6.43 - (SLOT["mau_phi_whole"][0] + gaps_e[0] + 2 * zs + gaps_e[1])
    fs_eq = next(fs for fs in (FS["label"], 10.0, 9.6, 9.4) if pg.tokens(xE + 0.30, 0, eq_e, fs, draw=False) <= 6.44 or fs == 9.4)
    for x0, letter, eq, key, pts, gaps in ((xD, "D", eq_d, "xi", [e, a, b, c_], (0.08, 0.05)), (xE, "E", eq_e, "phi", q4, gaps_e)):
        pg.letter(x0, yD, letter)
        pg.tokens(x0 + 0.30, yD, eq, fs_eq)
        y0 = yD - 0.16 - zs
        lw_, lh_ = SLOT[f"mau_{key}_whole"]
        shw = S[f"mau_{key}_whole"]
        ax_l = show(pg, x0, y0 + (zs - lh_) / 2, lw_, lh_, shw)
        CV.dashed_box(ax_l, shw["box"])
        xg = x0 + lw_ + gaps[0]
        for xf, kind, Z, tag in ((xg, "gen", G, "generated"), (xg + zs + gaps[1], "xtal", Yx, "1HA3")):
            shz = S[f"mau_{key}_{kind}"]
            axz = show(pg, xf, y0, zs, zs, shz, frame=True)
            if kind == "gen":
                CV.link(pg, ax_l, shw["box"], axz, "right")
            P = proj(shz, CV.moved(shz, Z[pts]))
            if key == "xi":  # the three vectors from e
                for k in (1, 2, 3):
                    arrow(axz, P[0], P[k], vec[k - 1], shrink=(3.8, 0.5))
                axz.plot(*P[0], "o", ms=7.0, mfc="none", mec=INK, mew=1.2, zorder=10)
                val = rf"$\Xi={'+' if s[f'xi_{kind}'] > 0 else '−'}{abs(s[f'xi_{kind}']):.1f}$ Å$^3$"
            else:  # the three bond vectors, head to tail
                for k in (0, 1, 2):
                    arrow(axz, P[k], P[k + 1], vec[k], shrink=(1.5, 1.5))
                tag = f"{tag}, {'cis' if abs(s[f'phi_{kind}']) < 90 else 'trans'}"
                val = rf"$\phi={s[f'phi_{kind}']:.1f}^\circ$".replace("-", "−")
            pg.text(xf + zs / 2, y0 - 0.19, tag, ha="center", color=GOLD_D if kind == "gen" else SLATE_D)
            pg.text(xf + zs / 2, y0 - 0.41, val, ha="center", fontsize=FS["label"])
        pg.text(x0 + lw_ / 2, y0 - 0.19, "aurodox", ha="center")
    pg.save(out / "fig_si_diagnostics.pdf")
    print("height", H, "lowest baseline at", round(yD - 0.16 - zs - 0.41, 2), "equation size of D and E", fs_eq)


def res_name(r):
    return {"PHE": "Phe", "LYS": "Lys", "ARG": "Arg", "GLU": "Glu", "GLN": "Gln"}.get(r[2], r[2]) + (str(r[1]) if r[0] != "E" else "")


def atom_name(n):
    greek = {"A": r"\alpha", "B": r"\beta", "G": r"\gamma", "D": r"\delta", "E": r"\epsilon", "Z": r"\zeta", "H": r"\eta"}
    if n.endswith("'"):
        return n[:-1] + "$'$"
    if len(n) >= 2 and n[0] in "CNOS" and n[1] in greek and not n[1:].isdigit() and n not in ("OP1", "OP2"):
        return f"{n[0]}${greek[n[1]]}$" + (f"$_{n[2:]}$" if n[2:] else "")
    return n


def compose(D, out):
    plt = SP.setup()
    S = json.loads((out / "renders/render.json").read_text())
    fig_diagnostics(plt, D, S, out)
    print("wrote", out / "fig_si_diagnostics.pdf")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--stage", nargs="+", default=["compute", "render", "compose"], choices=["compute", "render", "compose"])
    ap.add_argument("--only", nargs="*", default=None, help="scenes to render (default: all)")
    ap.add_argument("--no-ensemble", action="store_true", help="skip DSSP over the 1,820 stored structures of the GDP input")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    D = calc_all()
    if "compute" in a.stage:
        (a.out / "numbers.json").write_text(json.dumps(jsonable(numbers(D, not a.no_ensemble)), indent=1, ensure_ascii=False))
        print("wrote", a.out / "numbers.json")
        print(json.dumps(printed(D), indent=1, ensure_ascii=False))
    if "render" in a.stage:
        render(D, a.out, a.only)
    if "compose" in a.stage:
        compose(D, a.out)


if __name__ == "__main__":
    main()

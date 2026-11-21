#!/usr/bin/env python
"""Structure panels of the EF-Tu branch figures that the route renderer does not draw (17 Nov 2026, the user's comments
on the GTP- and GDP-branch figures: "What is actually moving? ... take a (much) bigger view of the ternary complex and
then zoom in to the Domain I so we see how it moves").

``ternary``: two panels for the ternary complex on the domain-I versus tRNA plane, written beside the route insets
(``<analysis>/insets``):

* ``ternary_whole``: the whole complex in the hollow (domain I gold, domains II and III sage, the tRNA blue, the
  nucleotide and the Phe as heavy sticks) over domain I and the tRNA of state 1 in grey, with the hinge axis of domain I (dashed, with the rotation symbol and the angle),
  a dashed box around domain I (anchors ``zoombox0:0..3``) and the displacement of the tRNA's anticodon arm (arrow,
  enlarged, labelled with its length);
* ``ternary_domI``: domain I seen along the hinge axis, the hollow's domain I (gold) over that of state 1 (grey), both
  structures superposed on domains II and III (sage, underneath). The hinge is marked, and the turn is one large arrow
  swept past the far rim of domain I (``hinge`` in the JSON, drawn by ``case_figure_draw.draw_inset``).

The turn is the best-fit (Kabsch) rotation of the C-alpha atoms of residues 1-210 between the two structures after
the superposition on residues 211-403; its axis and the point where it passes follow from that rotation.

``aurodox``: a close-up of the antibiotic for each branch of the aurodox pose plane (``render_aurodox``).

    PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -m scripts.paper.eftu_branch_insets ternary aurodox
"""
from __future__ import annotations

import argparse
import json

import numpy as np

CORE = "chain A and resi 211-403"
DOM1 = "chain A and resi 1-210"
ANTICODON = "chain B and resi 27-43 and name P"
R_FRAC = 1.07  # the swept arrow of the close-up lies at this multiple of the hinge-to-rim distance
ARC_ROOM = 5.0  # A beside domain I in the close-up, for that arrow
TRNA = "#7b8fc4"  # the tRNA, blue as in the cycle figure
STICK_WHOLE, STICK_ZOOM = 0.75, 0.50  # A, stick radius of the nucleotide and the Phe in the whole view and in the close-up
LIGAND = "#27356b"  # carbons of the nucleotide and of the Phe (spheres; heteroatoms in element colours)
ARROW_SCALE = 4.0  # the anticodon arm's displacement is drawn this many times longer (a 2-3 A shift on a 110 A complex)


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t with Q ~ P @ R.T + t."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def screw(R: np.ndarray, t: np.ndarray, near: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Angle (degrees), unit axis (right-handed for that angle) and the point of the axis nearest ``near``."""
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
    a = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    a /= np.linalg.norm(a)
    c = np.linalg.lstsq(np.eye(3) - R, t - (t @ a) * a, rcond=None)[0]
    return ang, a, c + ((near - c) @ a) * a


def paired(cmd, sel0: str, sel1: str) -> tuple[np.ndarray, np.ndarray, list]:
    """Coordinates of the atoms two selections share, by (chain, residue, name)."""
    m0 = {(a.chain, a.resi, a.name): np.array(a.coord) for a in cmd.get_model(sel0).atom}
    keys, P0, P1 = [], [], []
    for a in cmd.get_model(sel1).atom:
        k = (a.chain, a.resi, a.name)
        if k in m0:
            keys.append(k)
            P0.append(m0[k])
            P1.append(np.array(a.coord))
    return np.array(P0), np.array(P1), keys


def look(view, ex: np.ndarray, ey: np.ndarray, ez: np.ndarray, centre: np.ndarray, height_A: float, st) -> list:
    """A view with the screen axes ``ex`` (right), ``ey`` (up) and ``ez`` (toward the viewer), centred on ``centre`` and
    ``height_A`` high."""
    v = list(view)
    v[0:9] = np.column_stack([ex, ey, ez]).flatten().tolist()
    dist = height_A / (2.0 * np.tan(np.radians(st.FOV / 2.0)))
    v[9:12] = [0.0, 0.0, -dist]
    v[12:15] = list(map(float, centre))
    v[15], v[16] = max(dist - 200.0, 1.0), dist + 200.0
    return v


def unproject(px: float, py: float, depth_of: np.ndarray, view, size, st) -> np.ndarray:
    """The model-space point that an orthoscopic render of ``view`` draws at pixel (px, py), at the depth of ``depth_of``."""
    W, H = size
    m, cam, origin = st.view_matrices(view)
    h = 2.0 * abs(cam[2]) * np.tan(np.radians(st.FOV / 2.0))
    w = h * W / H
    z = float(((np.asarray(depth_of) - origin) @ m + cam)[2])
    return (np.array([(px / W - 0.5) * w, (0.5 - py / H) * h, z]) - cam) @ m.T + origin


def render_ternary() -> dict:
    from scripts.paper import eftu_biochemical_figure as B
    from scripts.paper import eftu_complexes as E

    E.point_out(out_dir=B.DEFAULT_EXPANDED_DIR)
    import pymol
    from pymol import cmd

    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    rpi.OUT = E.OUT / "insets"
    rpi.TMP = rpi.OUT / "layers"
    rpi.TMP.mkdir(parents=True, exist_ok=True)
    marks = {m["key"]: m for m in json.loads((E.OUT / "ternary-trna_structures.json").read_text())["marks"]}
    rpi.reset()
    rpi.load(marks["S1"]["cif"], "m0")
    rpi.load(marks["S2"]["cif"], "m1")
    fit = rpi.fit(f"m1 and {CORE}", f"m0 and {CORE}")
    P0, P1, keys = paired(cmd, f"m0 and {DOM1} and name CA", f"m1 and {DOM1} and name CA")
    R, t = kabsch(P0, P1)
    cI = P0.mean(0)
    ang, axis, foot = screw(R, t, cI)
    resid = float(np.sqrt((((P0 @ R.T + t) - P1) ** 2).sum(1).mean()))
    disp = np.linalg.norm(P1 - P0, axis=1)
    far = int(np.argmax(disp))
    T0, T1, _k = paired(cmd, f"m0 and {ANTICODON}", f"m1 and {ANTICODON}")
    d_ac = float(np.linalg.norm(T1.mean(0) - T0.mean(0)))
    Pt0, Pt1, _k = paired(cmd, "m0 and chain B and name P", "m1 and chain B and name P")
    Rt, _tt = kabsch(Pt0, Pt1)
    ang_t = float(np.degrees(np.arccos(np.clip((np.trace(Rt) - 1.0) / 2.0, -1.0, 1.0))))
    notes = {"core_fit_rmsd_A": round(float(fit), 2), "domain_I_turn_deg": round(ang, 2), "rigid_residual_A": round(resid, 2),
             "domain_I_ca_rms_A": round(float(np.sqrt((disp ** 2).mean())), 2), "domain_I_ca_max_A": round(float(disp.max()), 2),
             "most_displaced_residue": int(keys[far][1]), "hinge_from_domain_I_centroid_A": round(float(np.linalg.norm(cI - foot)), 1),
             "tRNA_turn_deg": round(ang_t, 2), "anticodon_arm_shift_A": round(d_ac, 2),
             "cifs": [marks["S1"]["cif"], marks["S2"]["cif"]]}
    print("ternary:", json.dumps(notes), flush=True)

    # ---- the whole complex of state 1, its long axis across the page
    cmd.set_color("trna", st.rgb(TRNA))
    cmd.set_color("lig_dark", st.rgb(LIGAND))
    cmd.set_color("el_Mg", st.rgb("#1f7a57"))
    # the nucleotide and the Phe of Phe-tRNA as heavy sticks (17 Nov 2026, the user: "I don't want space-filling version
    # of the ligand in Panel C"; spheres before), the Mg2+ a small sphere
    lig = "resn GNP or (chain E and resn PHE)"
    cmd.set_bond("stick_radius", STICK_WHOLE, f"(m0 or m1) and ({lig})")
    cmd.set("sphere_scale", 0.55, "resn MG")
    cmd.orient("m0 and polymer")
    m, _cam, _o = st.view_matrices(cmd.get_view())
    # the frame fitted to the complex (PyMOL's zoom fits a sphere and leaves an elongated complex small)
    every = rpi.xyz("m0 and polymer")
    q = (every - every.mean(0)) @ m[:, :2]
    wA, hA = float(np.ptp(q[:, 0])) + 16.0, float(np.ptp(q[:, 1])) + 16.0  # room for the anticodon arrow and the axis
    centre0 = every.mean(0) + m[:, 0] * 0.5 * (q[:, 0].max() + q[:, 0].min()) + m[:, 1] * 0.5 * (q[:, 1].max() + q[:, 1].min())
    size = (2000, int(round(2000 * hA / wA)))
    view = look(cmd.get_view(), m[:, 0], m[:, 1], m[:, 2], centre0, hA, st)
    d = axis if (axis @ m[:, 0]) * np.sign(((cI - rpi.centroid("m0 and chain B")) @ m[:, 0])) > 0 else -axis  # away from the tRNA
    ins = rpi.Inset("ternary_whole", size)
    ins.arrow(foot - 16.0 * d, foot + 36.0 * d, kind="spin", label=f"{ang:.0f}°")
    ins.arrow(T0.mean(0), T1.mean(0), scale=ARROW_SCALE, label=f"{d_ac:.1f} Å")
    for name, sel in (("I", DOM1), ("II", "chain A and resi 211-300"), ("III", "chain A and resi 301-403"), ("tRNA", "chain B"),
                      ("GNP", "resn GNP"), ("Phe", "chain E and resn PHE")):
        ins.anchor(f"lab:{name}", rpi.centroid(f"m1 and ({sel})"))
    both = np.vstack([rpi.xyz(f"m0 and {DOM1}"), rpi.xyz(f"m1 and {DOM1}")])
    px = st.project(both, view, *size)
    pad = 2.0 * size[1] / (2.0 * abs(st.view_matrices(view)[1][2]) * np.tan(np.radians(st.FOV / 2.0)))  # 2 A in pixels
    x0, y0, x1, y1 = px[:, 0].min() - pad, px[:, 1].min() - pad, px[:, 0].max() + pad, px[:, 1].max() + pad
    for n_, (qx, qy) in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
        ins.anchor(f"zoombox0:{n_}", unproject(qx, qy, cI, view, size, st))
    # the hollow in colour over state 1 in grey, for both parts that move (17 Nov 2026, the user: "even the t-RNA is
    # moving by two angstrom? Why I can't see the shadow reference of the t-RNA?"; state 1 alone was drawn before)
    ins.notes = {"mark": "S2", "over": "S1", **notes}
    png = rpi.render(ins.stem, view, size,
                     ghost=[("m0 and chain B", "cartoon", "ghost"), (f"m0 and {DOM1}", "cartoon", "ghost")], ghost_alpha=1.0,
                     top=[("m1 and chain A", "cartoon", "sage"), ("m1 and chain B", "cartoon", "trna"),
                          (f"m1 and {DOM1}", "cartoon", "gold"), (f"m1 and ({lig})", "sticks", "el:lig_dark"),
                          ("m1 and resn MG", "spheres", "el_Mg")])
    ins.finish(view, png)

    # ---- domain I along the hinge axis: the viewer at the EF-Tu end, domain I above the hinge
    ez = axis if (rpi.centroid("m0 and chain A") - rpi.centroid("m0 and chain B")) @ axis > 0 else -axis
    up = cI - foot
    ey = up - (up @ ez) * ez
    ey /= np.linalg.norm(ey)
    ex = np.cross(ey, ez)
    c_ = (both - foot) @ np.column_stack([ex, ey])  # the two domain-I positions about the hinge, in the page
    r_rim = float(np.linalg.norm((P0[far] - foot) @ np.column_stack([ex, ey])))
    # the hinge and the top of domains II-III under it; above and beside domain I, room for the arrow swept past its rim
    lo = np.array([min(c_[:, 0].min(), -6.0) - ARC_ROOM, -7.0])
    hi = np.array([max(c_[:, 0].max(), 6.0) + ARC_ROOM, max(c_[:, 1].max(), R_FRAC * r_rim) + 4.0])
    w_A, h_A = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    centre = foot + 0.5 * (lo[0] + hi[0]) * ex + 0.5 * (lo[1] + hi[1]) * ey
    zsize = (1100, int(round(1100 * h_A / w_A)))
    zview = look(view, ex, ey, ez, centre, h_A, st)
    cmd.set_bond("stick_radius", STICK_ZOOM, f"(m0 or m1) and ({lig})")
    zin = rpi.Inset("ternary_domI", zsize)
    zin.anchor("lab:hinge", foot)
    zin.anchor("lab:I", P1.mean(0))
    zin.anchor("lab:II", rpi.centroid("m0 and chain A and resi 211-300"))
    zin.anchor("lab:GNP", rpi.centroid("m1 and resn GNP"))
    zin.notes = {"mark": "S2", **notes, "view": "along the hinge axis of domain I, from the EF-Tu end"}
    zpng = rpi.render(zin.stem, zview, zsize,
                      under=[(f"m0 and {CORE}", "cartoon", "sage")],
                      ghost=[(f"m0 and {DOM1}", "cartoon", "ghost")],
                      top=[(f"m1 and {DOM1}", "cartoon", "gold"), ("m1 and resn GNP", "sticks", "el:lig_dark"),
                           ("m1 and resn MG", "spheres", "el_Mg")], ghost_alpha=1.0)
    zin.finish(zview, zpng, box=(0, 0, *zsize))
    # the turn as one large arrow swept past the far rim of domain I, about the hinge (``case_figure_draw.draw_inset``)
    path = rpi.OUT / "ternary_domI.json"
    doc = json.loads(path.read_text())
    pj = lambda p_: np.array(st.project(p_, zview, *zsize)[0], dtype=float)  # noqa: E731
    h_px, r0, r1 = pj(foot), pj(P0[far]), pj(P1[far])
    u0, du = r0 - h_px, r1 - r0
    doc["hinge"] = {"at": h_px.tolist(), "rim": r0.tolist(), "label": f"{ang:.0f}°", "r_frac": R_FRAC, "half_span": 26.0,
                    "sense": float(np.sign(u0[0] * du[1] - u0[1] * du[0])), "rim_shift_A": round(float(disp[far]), 1)}
    path.write_text(json.dumps(doc, indent=1))
    return notes


#: Paths 2-5 of the aurodox pose plane: the state where each starts and the state where it ends (keys of the analysis).
AURODOX_BRANCHES = [("S3", "S5"), ("S4", "S1"), ("S4", "S6"), ("S4", "S10")]
MAU = "resn MAU"
BRANCH_ASPECT = 1.25  # width / height of a ligand close-up
BRANCH_PAD = 3.0  # A around the two poses in it


def render_aurodox() -> dict:
    """A close-up of aurodox for every branch of the pose plane (``branch_aurodox-antibiotic_<last state>``): its pose in
    the first state of the path (grey sticks) and in the last (gold, heteroatoms in element colours), in the frame of
    the path insets (domain I superposed), seen along the axis that spreads the two poses most. The motion is split
    into the shift of the centroid, the turn (best-fit rotation of the heavy atoms) and the internal change (heavy-atom
    RMSD after that fit); the arrow is the shift, the arc the turn. The path inset of the last state receives the box
    of the close-up (anchors ``zoombox0:0..3``). Needs path insets rendered with the camera in their notes."""
    from scripts.paper import eftu_biochemical_figure as B
    from scripts.paper import eftu_complexes as E

    E.point_out(out_dir=B.DEFAULT_EXPANDED_DIR)
    import pymol
    from pymol import cmd

    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    rpi.OUT = E.OUT / "insets"
    rpi.TMP = rpi.OUT / "layers"
    rpi.TMP.mkdir(parents=True, exist_ok=True)
    t = "aurodox-antibiotic"
    marks = {m["key"]: m for m in json.loads((E.OUT / f"{t}_structures.json").read_text())["marks"]}
    out = {}
    for ka, kb in AURODOX_BRANCHES:
        main_path = rpi.OUT / f"path_{t}_{kb}.json"
        mj = json.loads(main_path.read_text())
        nt = mj["notes"]
        view, size, core = nt["view"], tuple(nt["render_size"]), nt["core"]
        rpi.reset()
        rpi.load(nt["first"], "m0")
        rpi.load(marks[ka]["cif"], "pfirst")
        rpi.load(marks[kb]["cif"], "plast")
        rpi.fit(f"pfirst and ({core})", f"m0 and ({core})")
        rpi.fit(f"plast and ({core})", f"m0 and ({core})")
        A, Bc, keys = paired(cmd, f"pfirst and {MAU}", f"plast and {MAU}")
        shift = float(np.linalg.norm(Bc.mean(0) - A.mean(0)))
        R, tv = kabsch(A, Bc)
        turn = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
        internal = float(np.sqrt((((A @ R.T + tv) - Bc) ** 2).sum(1).mean()))
        rmsd = float(np.sqrt(((A - Bc) ** 2).sum(1).mean()))
        # the axis of the turn against the long axis of the molecule (first principal axis of the first pose): near 0,
        # a spin about its own length; near 90, end over end
        ax_r = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
        ax_r /= np.linalg.norm(ax_r)
        long_ax = np.linalg.svd(A - A.mean(0))[2][0]
        axis_long = float(np.degrees(np.arccos(abs(float(ax_r @ long_ax)))))
        ext = np.sqrt(np.linalg.svd(A - A.mean(0), compute_uv=False) ** 2 / len(A))
        motion = {"shift_A": round(shift, 1), "turn_deg": round(turn, 0), "internal_A": round(internal, 1), "rmsd_A": round(rmsd, 1),
                  "axis_to_long_axis_deg": round(axis_long, 0), "extent_sd_A": [round(float(v), 1) for v in ext],
                  "n_atoms": int(len(A)), "from": ka, "to": kb}
        out[kb] = motion
        print(f"aurodox {ka} -> {kb}:", json.dumps(motion), flush=True)
        # the box of the close-up in the path inset of the last state (its pixels: full render minus the crop)
        off = st.project(Bc.mean(0), view, *size)[0] - np.array(mj["anchors"]["ligand"], dtype=float)
        px = st.project(np.vstack([A, Bc]), view, *size) - off
        pad = 1.5 * mj["px_per_A"]
        x0, y0, x1, y1 = px[:, 0].min() - pad, px[:, 1].min() - pad, px[:, 0].max() + pad, px[:, 1].max() + pad
        for n_, q in enumerate(((x0, y0), (x1, y0), (x1, y1), (x0, y1))):
            mj["anchors"][f"zoombox0:{n_}"] = [float(q[0]), float(q[1])]
        main_path.write_text(json.dumps(mj, indent=1))
        # the close-up: the two poses spread across the page
        cmd.disable("m0")
        cmd.orient(f"(pfirst and {MAU}) or (plast and {MAU})")
        m, _cam, _o = st.view_matrices(cmd.get_view())
        pts = np.vstack([A, Bc])
        q = (pts - pts.mean(0)) @ m[:, :2]
        wA, hA = float(np.ptp(q[:, 0])) + 2 * BRANCH_PAD, float(np.ptp(q[:, 1])) + 2 * BRANCH_PAD
        wA, hA = (hA * BRANCH_ASPECT, hA) if wA / hA < BRANCH_ASPECT else (wA, wA / BRANCH_ASPECT)
        centre = pts.mean(0) + m[:, 0] * 0.5 * (q[:, 0].max() + q[:, 0].min()) + m[:, 1] * 0.5 * (q[:, 1].max() + q[:, 1].min())
        isize = (900, int(round(900 * hA / wA)))
        iview = look(cmd.get_view(), m[:, 0], m[:, 1], m[:, 2], centre, hA, st)
        ins = rpi.Inset(f"branch_{t}_{kb}", isize)
        # one arrow, from the first to the last place of the atom that travels farthest: where the motion is
        i = int(np.argmax(np.linalg.norm(Bc - A, axis=1)))
        ins.arrow(A[i], Bc[i], rad=0.3, label=f"{np.linalg.norm(Bc[i] - A[i]):.0f} Å")
        motion["far_atom"] = "/".join(keys[i][1:])
        motion["far_atom_A"] = round(float(np.linalg.norm(Bc[i] - A[i])), 1)
        ins.notes = {"mark": kb, "motion": motion, "cifs": [marks[ka]["cif"], marks[kb]["cif"]], "frame": core}
        cmd.set_bond("stick_radius", 0.48, f"(pfirst or plast) and {MAU}")
        png = rpi.render(ins.stem, iview, isize, ghost=[(f"pfirst and {MAU}", "sticks", "ghost")],
                         top=[(f"plast and {MAU}", "sticks", "el:gold")], ghost_alpha=1.0)
        ins.finish(iview, png, box=(0, 0, *isize))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("panels", nargs="+", choices=["ternary", "aurodox"])
    a = ap.parse_args()
    if "ternary" in a.panels:
        render_ternary()
    if "aurodox" in a.panels:
        render_aurodox()


if __name__ == "__main__":
    main()

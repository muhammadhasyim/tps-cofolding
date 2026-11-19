#!/usr/bin/env python
"""PyMOL renders for the p38alpha two-site figure (17 Nov 2026), in the style of the MAP2K1-FZC row.

The figure has one row per ligand context (the user, 17 Nov 2026: "why the protein viz only shows one protein that has two
ligands in there? Shouldn't it be like we have two identical proteins but different ligand placements, each of them we can
zoom in to the two pockets"): (a) the cell with 4-FPP alone (``p38_gg5``) and (b) the cell with SB203580 and 4-FPP
(``p38_sb2_gg5``). Every structure is superposed on state 1 of (b) over the C-terminal lobe core and drawn with one
camera, so the two rows show the same protein from the same side.

Every panel shows the difference between the two wells of its row (the user, the same day: "Take like state (1) as the
reference and show also with arrows like what structural motion occur when you switch between the two conformational
states"): state 2 in colour over state 1, the reference, in grey, with an arrow for each part that moves. Per row:

``p38ts_<r>_whole``  the whole kinase, both pockets in gold, the ligand(s) of state 2 as heavy sticks, the ligand that
                     moves at its place in state 1 in grey and the arrow of its move; the two close-up frames dashed
                     (anchors ``zoombox0:*`` the ATP site, ``zoombox1:*`` the lipid pocket)
``p38ts_<r>_atp``    ATP-site close-up in the camera of the whole view: (a) 4-FPP of state 1 in grey (gone in state 2)
                     and the gatekeeper Thr106, which turns; (b) SB203580, which stays
``p38ts_<r>_lipid``  lipid-pocket close-up: (a) 4-FPP of state 2 with Trp197 and Met198 pushed aside; (b) 4-FPP of
                     state 1 in grey and of state 2 (json S3) outside the pocket, with the arrow of its slide

Row (c) is state 3 of (b) (json S2), in which the two ligands exchange pockets: the whole kinase with the two arrows of
the exchange, and each pocket with the ligand that holds it in state 3 alone (the ligand of state 1 is not drawn under it).

    PYTHONPATH=src:. pixi run python -m scripts.paper.p38_two_site_render
"""
from __future__ import annotations

import json

import numpy as np

from scripts.paper.landscape_states import OUT as LS
from scripts.progress_report import inset_style as st
from scripts.progress_report import render_paper_insets as rpi

CORE = "name CA and resi 110-300"
# objects: the two-ligand cell (m0 state 1, m1 the swapped state, m2 the saddle, m3 the slid-out state) and the cell with
# 4-FPP alone (n0 state 1, 4-FPP in the ATP site; n1 state 2, 4-FPP in the lipid pocket)
KEYS = {"S1": "m0", "S2": "m1", "T1-3-0": "m2", "S3": "m3"}
KEYS_ONE = {"S1": "n0", "S2": "n1"}
LIG = {"sb": "not polymer and resn SB2", "fp": "not polymer and resn GG5"}
LABELS_ATP = {"Met109": "resi 106 and name CB+CG+SD+CE", "Lys53": "resi 50 and name CE+NZ"}  # model numbering = UniProt - 3
LABELS_LIP = {"Trp197": "resi 194 and name CD1+CE2+CZ2+CH2", "Met198": "resi 195 and name CG+SD+CE"}


def frame(view, size, focus: str, buffer: float):
    """Camera of a close-up that keeps the rotation of ``view`` and zooms on ``focus`` (``render_crystal``'s recipe); the
    four corners of its frame as the whole view sees them, in model coordinates."""
    zw, zh = size
    m, cam, origin = st.view_matrices(view)
    c_ = (rpi.xyz(focus) - origin) @ m + cam
    fw, fh = np.ptp(c_[:, 0]) + 2 * buffer, np.ptp(c_[:, 1]) + 2 * buffer
    fw, fh = (fh * zw / zh, fh) if fw / fh < zw / zh else (fw, fw * zh / zw)
    centre = np.array([c_[:, 0].min() + np.ptp(c_[:, 0]) / 2, c_[:, 1].min() + np.ptp(c_[:, 1]) / 2, c_[:, 2].mean()])
    dist = fh / (2.0 * np.tan(np.radians(st.FOV / 2.0)))
    vz = list(view)
    vz[9:12] = [0.0, 0.0, -dist]
    vz[12:15] = list((centre - cam) @ m.T + origin)
    vz[15], vz[16] = 1.0, dist + 200.0
    m2, cam2, origin2 = st.view_matrices(vz)
    corners = [(np.array([sx * fw / 2, sy * fh / 2, cam2[2]]) - cam2) @ m2.T + origin2 for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    return vz, corners


def show_only(*objs: str) -> None:
    from pymol import cmd

    for o in (*KEYS.values(), *KEYS_ONE.values()):
        (cmd.enable if o in objs else cmd.disable)(o)


def main() -> None:
    import pymol
    from pymol import cmd

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    marks = {m["key"]: m for m in json.loads((LS / "p38_sb2_gg5_structures.json").read_text())["marks"]}
    marks_one = {m["key"]: m for m in json.loads((LS / "p38_gg5_structures.json").read_text())["marks"]}
    rpi.reset()
    cmd.set_color("clash", [0.80, 0.16, 0.16])
    for k, o in KEYS.items():
        rpi.load(marks[k]["cif"], o)
        if k != "S1":
            rpi.fit(f"{o} and ({CORE})", f"m0 and ({CORE})")
    for k, o in KEYS_ONE.items():
        rpi.load(marks_one[k]["cif"], o)
        rpi.fit(f"{o} and ({CORE})", f"m0 and ({CORE})")
    show_only("m0")
    sb0, fp0 = rpi.centroid(f"m0 and ({LIG['sb']})"), rpi.centroid(f"m0 and ({LIG['fp']})")
    fp = {k: rpi.centroid(f"{o} and ({LIG['fp']})") for k, o in KEYS.items()}
    fpn = {k: rpi.centroid(f"{o} and ({LIG['fp']})") for k, o in KEYS_ONE.items()}
    slide = float(np.linalg.norm(fp["S3"] - fp["S1"]))
    pocket_atp = "m0 and polymer and (byres (polymer within 5 of (m0 and " + LIG["sb"] + ")))"
    pocket_lip = "m0 and polymer and (byres (polymer within 5 of (m0 and " + LIG["fp"] + ")))"

    def resi(sel: str) -> str:
        return "resi " + "+".join(map(str, sorted({int(a_.resi) for a_ in cmd.get_model(sel).atom})))

    res_atp, res_lip = resi(pocket_atp), resi(pocket_lip)  # the same residues are gold in both rows

    # the whole view looks along the direction that is most nearly normal to the planes of the five ligand poses of the
    # two-ligand cell (so that each ligand is seen face-on), with the two pockets side by side
    def normal(sel: str) -> np.ndarray:
        X = rpi.xyz(sel)
        return np.linalg.svd(X - X.mean(0))[2][-1]

    ns = [normal(f"m0 and ({LIG['sb']})"), normal(f"m1 and ({LIG['fp']})"), normal(f"m0 and ({LIG['fp']})"),
          normal(f"m1 and ({LIG['sb']})"), normal(f"m3 and ({LIG['fp']})")]
    A = sum(np.outer(n, n) for n in ns)
    ez = np.linalg.eigh(A)[1][:, -1]
    ex = (fp0 - sb0) - ((fp0 - sb0) @ ez) * ez
    ex /= np.linalg.norm(ex)
    ey = np.cross(ez, ex)
    cmd.orient("m0 and polymer")
    view = list(cmd.get_view())
    view[0:9] = np.column_stack([ex, ey, ez]).ravel().tolist()
    cmd.set_view(view)
    view = cmd.get_view()
    print("face-on alignment of the five ligands |n.z|:", [round(abs(float(n @ ez)), 2) for n in ns], flush=True)
    size = (760, 900)
    pad = 1.5
    m, cam, origin = st.view_matrices(view)
    c_ = (rpi.xyz("m0 and polymer") - origin) @ m + cam
    fw, fh = np.ptp(c_[:, 0]) + 2 * pad, np.ptp(c_[:, 1]) + 2 * pad
    fw, fh = (fh * size[0] / size[1], fh) if fw / fh < size[0] / size[1] else (fw, fw * size[1] / size[0])
    centre = np.array([c_[:, 0].min() + np.ptp(c_[:, 0]) / 2, c_[:, 1].min() + np.ptp(c_[:, 1]) / 2, c_[:, 2].mean()])
    dist = fh / (2.0 * np.tan(np.radians(st.FOV / 2.0)))
    vw = list(view)
    vw[9:12] = [0.0, 0.0, -dist]
    vw[12:15] = list((centre - cam) @ m.T + origin)
    vw[15], vw[16] = 1.0, dist + 300.0

    # the close-up frames are those of the earlier one-row figure, shared by both rows
    zooms = {
        "atp": dict(focus=f"(m0 and ({LIG['sb']})) or (m1 and ({LIG['fp']}))", buffer=3.0, size=(700, 560)),
        "lipid": dict(focus=f"(m0 and ({LIG['fp']})) or (m3 and ({LIG['fp']})) or (m1 and ({LIG['sb']}))", buffer=2.5, size=(700, 700)),
    }
    cams = {k: frame(vw, z["size"], z["focus"], z["buffer"]) for k, z in zooms.items()}

    def far_atom(ref: str, obj: str, res_: int):
        """The side-chain atom of residue ``res_`` that lies farthest from its place in ``ref``: (from, to, distance)."""
        sel = "polymer and resi %d and not name N+C+O" % res_
        m1 = {a_.name: np.array(a_.coord) for a_ in cmd.get_model(f"{ref} and {sel}").atom}
        m2 = {a_.name: np.array(a_.coord) for a_ in cmd.get_model(f"{obj} and {sel}").atom}
        k = max(m1, key=lambda n_: float(np.linalg.norm(m2[n_] - m1[n_])))
        return m1[k], m2[k], float(np.linalg.norm(m2[k] - m1[k]))

    def whole(stem: str, ref: str, obj: str, ligands: list[tuple[str, str, str]], moved, label: bool = True, grey: bool = True):
        """The whole kinase of a rare state (``obj``) with its ligands (label, selection, colour) as heavy sticks, and an
        arrow for every ligand of ``moved`` ((selection, bow of the arrow[, lift]), one or a list) from its place in state 1
        (``ref``), drawn there in grey unless ``grey`` is off (the exchanged state, where the other ligand has taken
        that place). Finished by the caller, so that all rows are cut to one frame and show the protein at one place and size."""
        moved = [moved] if isinstance(moved[0], str) else list(moved)
        ins = rpi.Inset(stem, size)
        for i, k in enumerate(("atp", "lipid")):
            for n_, c in enumerate(cams[k][1]):
                ins.anchor(f"zoombox{i}:{n_}", c)
        for lab, sel, _col in ligands:
            ins.anchor(f"lab:{lab}", rpi.centroid(f"{obj} and ({sel})"))
        up = st.view_matrices(vw)[0][:, 1]  # the screen's upward direction, in model coordinates
        for q, mv in enumerate(moved):
            msel, bow, lift = mv[0], mv[1], (float(mv[2]) if len(mv) > 2 else 0.0)
            p1, p2 = rpi.centroid(f"{ref} and ({msel})"), rpi.centroid(f"{obj} and ({msel})")
            if q == 0 and len(moved) == 1:
                ins.anchor("state1", p1)
                ins.anchor("state2", p2)
            dist_ = float(np.linalg.norm(p2 - p1))
            # ``lift`` (A) moves the whole arrow up the screen: two arrows that exchange places then pass above and
            # below the ligands in place of closing a ring on them (18 Nov 2026, the user: the two arrows of the
            # exchange "overlap too much")
            ins.arrow(p1 + lift * up, p2 + lift * up, scale=1.0, rad=float(bow),
                      label=("" if not label else f"{dist_:.0f} Å" if dist_ >= 20 else f"{dist_:.1f} Å"))
        show_only(ref, obj)
        cmd.set_view(vw)
        # 17 Nov 2026 (the user: "the two ligands in the protein ... by their normal viz not this space filling one"): heavy
        # sticks in element colours over the ribbon, so that they still show at the size of the whole kinase
        cmd.set_bond("stick_radius", 0.55, f"({ref} or {obj}) and not polymer")
        png = rpi.render(stem, vw, size, under=[(f"{obj} and polymer", "cartoon", "sage"), (f"{obj} and polymer and {res_atp}", "cartoon", "gold"),
                                                (f"{obj} and polymer and {res_lip}", "cartoon", "gold")],
                         ghost=[(f"{ref} and ({msel})", "sticks", "ghost") for msel, _bow in moved] if grey else [], ghost_alpha=0.95,
                         top=[(f"{obj} and ({sel})", "sticks", col) for _lab, sel, col in ligands])
        cmd.set_bond("stick_radius", 0.22, f"({ref} or {obj}) and not polymer")
        ins.notes = {"mark": "S1"}
        return ins, png

    #: Depth cue of the close-ups (17 Nov 2026, the user: "if the protein structure is behind the ligand, we can fade it; if it is
    #: in front we can bold the color ... keep the quasi-2D color scheme"). Each residue of the ribbon and the lining side chains
    #: goes into one of four layers by how far its atoms lie behind the plane of the ligand along the line of sight (``DEPTH_BINS``:
    #: lower limit in A behind the ligand, opacity); the layers are painted far to near, so that a nearer residue covers a farther
    #: one, and the ligands, their grey references and the moved residues stay on top, unfaded.
    CHAIN_REACH = 2
    DEPTH_BINS = ((4.0, 0.35), (1.5, 0.50), (-1.5, 0.65), (-1e9, 0.80))
    OVER = 2  # the layers from this index on (level with and in front of the ligand) are painted over it, so that they veil it

    def depth_render(stem, vz, size_, obj, site, ghost, top):
        from pymol import cmd as cmd_

        m_, cam_, origin_ = st.view_matrices(list(vz))

        def depth(X):
            return -(((np.asarray(X, dtype=float) - origin_) @ m_) + cam_)[:, 2]

        d0 = float(depth(rpi.xyz(site)).mean())
        res = {}
        for a_ in cmd_.get_model(f"{obj} and polymer and (byres (polymer within 8 of ({site})))").atom:
            res.setdefault(int(a_.resi), []).append(a_.coord)
        lining_ids = {int(a_.resi) for a_ in cmd_.get_model(f"{obj} and polymer and (byres (polymer within 4.5 of ({site})))").atom}
        rel = {r: float(depth(np.array(X)).mean()) - d0 for r, X in res.items()}
        chain_ids = {int(a_.resi) for a_ in cmd_.get_model(f"{obj} and polymer and name CA").atom}
        layers, over = [], []
        for k, (lo, alpha) in enumerate(DEPTH_BINS):
            hi = DEPTH_BINS[k - 1][0] if k else 1e9
            ids = sorted(r for r, d in rel.items() if lo < d <= hi) if k else sorted(r for r, d in rel.items() if d > lo)
            if k == len(DEPTH_BINS) - 1:
                ids = sorted(r for r, d in rel.items() if d <= hi)
            if not ids:
                continue
            # the ribbon of a layer runs two residues past its residues along the chain (nearer layers paint over the overlap), so
            # that every side chain sits on a continuous stretch of backbone instead of floating beside a stub
            span = sorted({r + d for r in ids for d in range(-CHAIN_REACH, CHAIN_REACH + 1)} & chain_ids)
            sel = f"{obj} and polymer and resi {'+'.join(map(str, span))}"
            items = [(sel, "cartoon", "sage")]
            stick_ids = [r for r in ids if r in lining_ids]
            if stick_ids:
                items.append((f"{obj} and polymer and resi {'+'.join(map(str, stick_ids))} and not name N+C+O", "sticks", "sage"))
            rpi.show_set(items)
            cmd_.set("ray_trace_color", "outline_ink")
            cmd_.set_view(vz)
            png = rpi.TMP / f"{stem}_depth{k}.png"
            cmd_.png(str(png), width=size_[0], height=size_[1], ray=1)
            (over if k >= OVER else layers).append((png, alpha))
        for tag, items, ink, alpha in (("ghost", list(ghost), "ghost_ink", 0.95), ("top", list(top), "outline_ink", 1.0)):
            if not items:
                continue
            rpi.show_set(items)
            cmd_.set("ray_trace_color", ink)
            cmd_.set_view(vz)
            png = rpi.TMP / f"{stem}_{tag}.png"
            cmd_.png(str(png), width=size_[0], height=size_[1], ray=1)
            layers.append((png, alpha))
        out = rpi.OUT / f"{stem}_full.png"
        st.stack(layers + over, out)
        return out

    def close_up(stem: str, kind: str, ref: str, obj: str, site: str, *, top=(), ghost=(), moved=(), labels=None, anchors=None,
                 arrow=None) -> None:
        """A pocket close-up of state 2 (``obj``) over state 1 (``ref``) in grey, in the camera of the whole view.
        ``site`` is the selection the pocket is built around: the ribbon of ``obj`` within 8 A of it under the lining side
        chains (within 4.5 A), then the grey reference and the ligands of ``top``. A residue of ``moved`` (number, name) is
        drawn dark over its place in state 1 in grey, with an arrow along the side-chain atom that moves farthest."""
        z, vz = zooms[kind], cams[kind][0]
        ins = rpi.Inset(stem, z["size"])
        for k, sel in (labels or {}).items():
            ins.anchor(f"lab:{k}", rpi.centroid(f"{obj} and ({sel})"))
        for k, p_ in (anchors or {}).items():
            ins.anchor(k, p_)
        if arrow is not None:
            ins.arrow(arrow[0], arrow[1], scale=1.0, label="")  # the figure prints the distance (notes) where it fits the frame
        ghost, top, notes = list(ghost), list(top), {}
        for res_, name_ in moved:
            p1, p2, dist_ = far_atom(ref, obj, res_)
            ins.arrow(p1, p2, scale=1.0, label="")  # the figure names the residue beside its arrow (notes: moved_A)
            ins.anchor(f"lab:{name_}", rpi.centroid(f"{obj} and polymer and resi {res_} and not name N+C+O"))
            ghost.append((f"{ref} and polymer and resi {res_} and not name N+C+O", "sticks", "ghost"))
            top.insert(0, (f"{obj} and polymer and resi {res_} and not name N+C+O", "sticks", "sage_dark"))
            notes[name_] = round(dist_, 2)
        show_only(ref, obj)
        cmd.set_view(vz)
        near = f"{obj} and polymer and (byres (polymer within 8 of ({site})))"
        lining = f"{obj} and polymer and (byres (polymer within 4.5 of ({site}))) and not name N+C+O"
        png = depth_render(stem, vz, z["size"], obj, site, ghost, top)
        ins.notes = {"mark": "S1", "slide_A": round(slide, 2), "moved_A": notes}
        ins.finish(vz, png, box=(0, 0, *z["size"]))

    # Convention of every panel: state 2 in colour over state 1, the reference, in grey; an arrow for each part that moves.
    # row (a): 4-FPP alone. From state 1 to state 2 the ligand leaves the ATP site for the lipid pocket (33 A); there Trp197
    # and Met198 are pushed aside, and in the emptied ATP site the gatekeeper Thr106 turns (p38_state_shift.py: the only
    # side chains near a pocket beyond three standard deviations of the state-1 draws).
    wholes = [whole("p38ts_a_whole", "n0", "n1", [("4-FPP", LIG["fp"], "el:gold")], (LIG["fp"], -0.35)),
              whole("p38ts_b_whole", "m0", "m3", [("SB203580", LIG["sb"], "el:slate"), ("4-FPP", LIG["fp"], "el:gold")], (LIG["fp"], 0.0),
                    label=False),  # the slide is measured in the lipid-pocket close-up
              # row (c): state 3 of (b) (json S2, m1), where the two ligands have exchanged pockets (4-FPP 33 A, SB203580
              # 31 A; no side chain near a pocket moves beyond the spread of state 1). The ligand that held a pocket in
              # state 1 is not drawn under the one that holds it now: two molecules in one site is what the user read
              # as simultaneous occupancy.
              whole("p38ts_c_whole", "m0", "m1", [("4-FPP", LIG["fp"], "el:gold"), ("SB203580", LIG["sb"], "el:slate")],
                    [(LIG["fp"], 0.42, 6.0), (LIG["sb"], 0.42, -6.0)], grey=False, label=False)]  # the distances are in the caption
    crops = [st.crop_box(png, pad=16) for _ins, png in wholes]
    common = (min(c[0] for c in crops), min(c[1] for c in crops), max(c[2] for c in crops), max(c[3] for c in crops))
    for ins, png in wholes:
        ins.finish(vw, png, box=common)
    close_up("p38ts_a_atp", "atp", "n0", "n1", f"n0 and ({LIG['fp']})", ghost=[(f"n0 and ({LIG['fp']})", "sticks", "ghost")],
             moved=[(103, "Thr106")], labels={"Met109": LABELS_ATP["Met109"]}, anchors={"fp1": fpn["S1"]})
    close_up("p38ts_a_lipid", "lipid", "n0", "n1", f"n1 and ({LIG['fp']})", top=[(f"n1 and ({LIG['fp']})", "sticks", "el:gold")],
             moved=[(194, "Trp197"), (195, "Met198")], anchors={"fp2": fpn["S2"]})
    # row (b): SB203580 and 4-FPP. From state 1 to state 2 (json S3) only 4-FPP moves: it slides out of the lipid pocket
    # over the saddle, while SB203580 (0.2 A) and the side chains of both pockets stay in place.
    sb_shift = float(np.linalg.norm(rpi.centroid(f"m3 and ({LIG['sb']})") - sb0))
    close_up("p38ts_b_atp", "atp", "m0", "m3", f"m3 and ({LIG['sb']})", ghost=[(f"m0 and ({LIG['sb']})", "sticks", "ghost")],
             top=[(f"m3 and ({LIG['sb']})", "sticks", "el:slate")], labels=LABELS_ATP, anchors={"sb": sb0})
    close_up("p38ts_b_lipid", "lipid", "m0", "m3", f"(m0 or m3) and ({LIG['fp']})", ghost=[(f"m0 and ({LIG['fp']})", "sticks", "ghost")],
             top=[(f"m3 and ({LIG['fp']})", "sticks", "el:gold")], labels=LABELS_LIP,
             anchors={"fp1": fp["S1"], "fp3": fp["S3"], "fpT": fp["T1-3-0"]}, arrow=(fp["S1"], fp["S3"]))
    close_up("p38ts_c_atp", "atp", "m0", "m1", f"m1 and ({LIG['fp']})", top=[(f"m1 and ({LIG['fp']})", "sticks", "el:gold")], labels=LABELS_ATP)
    close_up("p38ts_c_lipid", "lipid", "m0", "m1", f"m1 and ({LIG['sb']})", top=[(f"m1 and ({LIG['sb']})", "sticks", "el:slate")], labels=LABELS_LIP)
    print(f"4-FPP slides {slide:.1f} A (state 1 -> json S3); saddle {np.linalg.norm(fp['T1-3-0'] - fp['S1']):.1f} A; SB203580 moves {sb_shift:.1f} A; "
          f"4-FPP alone: ATP-site pose to lipid-pocket pose {np.linalg.norm(fpn['S2'] - fpn['S1']):.1f} A", flush=True)

if __name__ == "__main__":
    main()

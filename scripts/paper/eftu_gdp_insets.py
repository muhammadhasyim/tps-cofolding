#!/usr/bin/env python
"""Whole-protein views and nucleotide-site close-ups of the EF-Tu GDP and GppNHp figures (21 Nov 2026).

The user on the caption of the GDP figure: "Also show the zoom-in inset of the GDP in the bottom row of this current row
of structue visualizations. Also, considering that the opening of this state mimixs Figure 9, why not orient the protein
int he same way?", then on the previews: "is it possible to make the the box around it and them the dashed inset on the
structuves above it?" and "The close ups don't have the same orientation as the protein, I guess? Don't you find that
weird?", and on the GppNHp panel of the GTP figure: "is it weird that I cannot see the full protein here? ... I prefer
that I can see the full protein and we just zoom in to the inset for ... state 1".

``whole``: the route insets of the GDP domain-I versus switch-I plane (``path_gdp-couple_<mark>``) drawn again in the
camera of the nucleotide-free figure. That camera is recomputed as ``render_path_insets.render_target`` sets it for the
nucleotide-free route (``orient`` on its first structure, turned so that the swing of domain I runs across the page),
checked against the anchors stored with those renders, and carried into the frame of the GDP structures by the
superposition of domains II and III (C-alpha of residues 211-403) of the two first structures. The nucleotide is drawn
as heavy dark sticks with its Mg2+ as a sphere, so that it can be found in the whole protein.

``site``: a close-up of the nucleotide site for the five structures of the figure's row (``path_gdp-site_<mark>``), in
the frame and the camera of the whole view over it (``render_zooms``), whose JSON receives the field of the close-up
as its box.

``gnp-whole``, ``gnp-site``: the same pair for the GppNHp panel: the whole protein of state 1
(``path_gnp-whole_S1``) and the close-ups of the switch-I plane (``path_gnp-switch_<mark>``), all in its camera.

    PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -m scripts.paper.eftu_gdp_insets whole site gnp-whole gnp-site
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
APO_LS = REPO / "outputs/analysis/landscape_states"  # the nucleotide-free route and its structures
APO_INS = REPO / "outputs/analysis/paper_insets"  # ... and its renders
PLANE = "gdp-couple"
SITE = "gdp-site"
ROW = ["S3", "S1", "S2", "T2-4-0", "S4"]  # the structures of the figure's row, in path order (states 1, 2, 3, the saddle, 4)
GNP_PLANE, GNP_WHOLE = "gnp-switch", "gnp-whole"
GNP_KEYS = ("S1", "S2", "T2-3-0", "S3")  # the structures of the GppNHp panel (``eftu_context_figures.GTP_ROWS``)
SWITCH = "chain A and resi 40-66"
DOM1 = "chain A and resi 1-210"
THR62 = "chain A and resi 60 and not name N+C+O"  # model numbering is T. thermophilus numbering - 2
THR62_OG1 = "chain A and resi 60 and name OG1"
CHECK_PX = 3.0  # the recomputed nucleotide-free camera must put the stored anchors within this many pixels
ZOOM_PAD_A = 2.0  # A of room around switch I, the nucleotide and its Mg2+ in the field of a close-up
SWING_MAX_DEG = 15.0  # a turn of domain I from the first structure, kept in the notes of a close-up
ARC_RAD = 0.22  # curvature of a close-up's motion arrows (21 Nov 2026: "the arrows shown are too straight")
SAME_MOTION_DEG = 15.0  # below this angle on the picture the Thr62 travel is the switch motion: one arrow carries both
BOX_EDGE_PX = 4.0  # pixels kept between the box of a close-up and the edge of the picture of its whole view
#: opacity of the four depth layers of a close-up's context (``render_paper_insets.DEPTH_BINS``, far to near): in the
#: camera of the whole protein nearly all of the protein lies behind the nucleotide, and its 0.35 left the ribbon too pale
DEPTH_ALPHA = (0.55, 0.65, 0.75, 0.85)
NAME = {"GDP": "GDP", "GNP": "GppNHp"}

_APO: dict = {}


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t with Q ~ P @ R.T + t."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def session():
    from scripts.paper import eftu_biochemical_figure as B
    from scripts.paper import eftu_complexes as E

    E.point_out(out_dir=B.DEFAULT_EXPANDED_DIR)
    import pymol
    from pymol import cmd

    from scripts.paper import render_path_insets as R

    pymol.finish_launching(["pymol", "-qc"])
    R.rpi.cmd = cmd
    R.rpi.OUT = E.OUT / "insets"
    R.rpi.TMP = R.rpi.OUT / "layers"
    R.rpi.STRUCT = E.OUT / "structures_temp"
    R.rpi.TMP.mkdir(parents=True, exist_ok=True)
    return E, R, cmd


def apo_camera(R, cmd) -> None:
    """The camera of the nucleotide-free row and the C-alpha atoms of the core of its first structure, into ``_APO``."""
    from scripts.progress_report import inset_style as st

    rpi = R.rpi
    cfg = R.CFG["cryptic"]
    route = json.loads((APO_LS / "cryptic_route.json").read_text())
    marks = {m["key"]: m for m in json.loads((APO_LS / "cryptic_structures.json").read_text())["marks"]}
    keys = [k for k in route["order"] if marks.get(k, {}).get("cif")]
    rpi.reset()
    for j, k in enumerate(keys):
        rpi.load(marks[k]["cif"], f"m{j}")
        if j:
            rpi.fit(f"m{j} and ({cfg['core']})", f"m0 and ({cfg['core']})")
    cmd.orient("m0 and polymer")
    c0 = rpi.centroid(f"m0 and ({cfg['in_plane']})")
    cs = [rpi.centroid(f"m{j} and ({cfg['in_plane']})") for j in range(len(keys))]
    rpi.in_plane(c0, max(cs, key=lambda c: np.linalg.norm(c - c0)))
    cmd.zoom("(" + " or ".join(f"m{j}" for j in range(len(keys))) + ") and polymer", cfg.get("zoom", 2.0))
    view = list(cmd.get_view())
    # the same picture as the stored renders: the offsets between their label anchors, which no crop changes
    size = tuple(cfg.get("inset_size", (900, 760)))
    worst = 0.0
    for j, k in ((0, keys[0]), (len(keys) - 1, keys[-1])):
        doc = json.loads((APO_INS / f"path_cryptic_{k}.json").read_text())
        names = [n for n in cfg["labels"] if f"lab:{n}" in doc["anchors"]]
        now = {n: st.project(rpi.centroid(f"m{j} and ({cfg['labels'][n]})"), view, *size)[0] for n in names}
        for n in names[1:]:
            d_now = now[n] - now[names[0]]
            d_old = np.array(doc["anchors"][f"lab:{n}"]) - np.array(doc["anchors"][f"lab:{names[0]}"])
            worst = max(worst, float(np.abs(d_now - d_old).max()))
    print(f"nucleotide-free camera recomputed: anchors within {worst:.2f} px of the stored renders", flush=True)
    if worst > CHECK_PX:
        raise RuntimeError(f"the recomputed nucleotide-free camera differs from the stored renders by {worst:.1f} px")
    _APO["view"] = view
    _APO["core"] = {int(a.resi): np.array(a.coord, dtype=float) for a in cmd.get_model(f"m0 and ({cfg['core']})").atom}


def camera_like_apo(cfg: dict, n: int) -> str:
    """``render_path_insets.CAMERAS`` entry: the nucleotide-free camera in the frame of this route's first structure."""
    from scripts.paper import render_path_insets as R
    from scripts.progress_report import inset_style as st

    cmd = R.rpi.cmd
    here = {int(a.resi): np.array(a.coord, dtype=float) for a in cmd.get_model(f"m0 and ({cfg['core']})").atom}
    common = sorted(set(here) & set(_APO["core"]))
    P, Q = np.array([here[r] for r in common]), np.array([_APO["core"][r] for r in common])
    Rm, t = kabsch(P, Q)
    fit = float(np.sqrt(((P @ Rm.T + t - Q) ** 2).sum(1).mean()))
    print(f"  domains II-III of the first structure on those of the nucleotide-free one: {fit:.2f} A over {len(common)} C-alpha", flush=True)
    m, _cam, origin = st.view_matrices(_APO["view"])
    # x_apo = x @ Rm.T + t, and the camera sees (x_apo - origin) @ m: the same picture from (x - origin') @ (Rm.T @ m)
    v = list(_APO["view"])
    v[0:9] = (Rm.T @ m).reshape(-1)
    v[12:15] = (origin - t) @ Rm
    cmd.set_view(v)
    cmd.zoom("(" + " or ".join(f"m{j}" for j in range(n)) + ") and polymer", cfg.get("zoom", 2.0))
    return "all"


def whole_cfg(E, A, lig: str) -> dict:
    """The whole protein in the camera of the nucleotide-free figure: domain I gold, switch I slate, the rest sage, the
    nucleotide as heavy dark sticks with its Mg2+ as a sphere."""
    cfg = {**E.inset_cfg(PLANE), **A.EFTU[PLANE], "camera": "like_apo",
           "ligand_color": "el:lig_dark", "ligand_stick_radius": 0.75, "ion_spheres": "MG"}
    cfg["labels"] = {**cfg["labels"], "nucleotide": f"resn {lig}"}
    return cfg


def render_alias(E, R, plane: str, name: str, keys: list[str]) -> list[dict]:
    """Structures ``keys`` of ``plane`` rendered as a route of their own (``name``, settings ``R.CFG[name]``)."""
    alias = R.rpi.OUT / "alias"
    alias.mkdir(parents=True, exist_ok=True)
    route = json.loads((E.OUT / f"{plane}_route.json").read_text())
    doc = json.loads((E.OUT / f"{plane}_structures.json").read_text())
    (alias / f"{name}_route.json").write_text(json.dumps({**route, "target": name, "order": keys,
                                                          "prev": {b: a for a, b in zip(keys, keys[1:])}}, indent=1))
    (alias / f"{name}_structures.json").write_text(json.dumps({**doc, "marks": [m for m in doc["marks"] if m["key"] in keys]}, indent=1))
    ls = R.LS
    try:
        R.LS = alias
        res = R.render_target(name)
    finally:
        R.LS = ls
    (R.rpi.OUT / f"{name}_insets.json").write_text(json.dumps(res, indent=1))
    return res


def render_zooms(E, R, cmd, plane: str, keys: list[str], lig: str, whole_of, out_stem: str, box_keys=None,
                 aspect_min: float = 1.15, whole_key=None) -> None:
    """True close-ups of the nucleotide site (21 Nov 2026, the user on close-ups drawn in a camera of their own: "The
    close ups don't have the same orientation as the protein, I guess? Don't you find that weird?"): each structure in
    the frame and the camera of its whole view (``whole_of(key)``, a stem), enlarged on switch I, the nucleotide and its
    Mg2+. All close-ups of a row have one field (the largest extent of those atoms over the row, ``ZOOM_PAD_A`` around
    it), centred on each structure's own site and moved, where it would reach past the picture of the whole view, back
    inside it. The field is written into the whole view as its box (anchors ``zoombox0:0..3``; ``box_keys``: only for
    these structures, a row with one whole view), so the box holds exactly what the close-up shows. ``whole_key``:
    key -> the structure its whole view shows (itself when None).

    Drawn: domain I in pale gold and the other domains in sage, both fading with depth behind the nucleotide; switch I
    in slate with the side chain of Thr62; the nucleotide as dark sticks, its Mg2+ a sphere, dashes to the Thr62
    hydroxyl where it binds. Switch I of the first structure stands in solid grey in every frame, placed by
    superposing its domain I on this structure's, so that the frames share one reference and the switch's own motion
    is read apart from the swing of domain I. Two arcs carry the motion: the C-alpha of the switch that travelled
    farthest from that grey reference, and, where Thr62 has left the Mg2+, the travel of its hydroxyl from the place
    where it held the ion."""
    from scripts.paper.eftu_branch_insets import look
    from scripts.progress_report import inset_style as st

    rpi = R.rpi
    marks = {m["key"]: m for m in json.loads((E.OUT / f"{plane}_structures.json").read_text())["marks"]}
    wn = json.loads((rpi.OUT / f"{whole_of(keys[0])}.json").read_text())["notes"]
    core, wview = wn["core"], wn["view"]
    m, _cam, _o = st.view_matrices(wview)  # columns: the screen's right, up and toward-the-viewer directions
    site = f"({SWITCH}) or resn {lig}+MG"

    def load(k: str) -> None:
        rpi.reset()
        cmd.set_color("gold_ctx", list(cmd.get_color_tuple("gold")))
        cmd.set_color("lig_dark", [0.153, 0.208, 0.420])
        cmd.set_color("el_Mg", [0.122, 0.478, 0.341])
        cmd.set_color("ghost_solid", [0.74, 0.76, 0.74])
        rpi.load(wn["first"], "m0")
        rpi.load(marks[k]["cif"], "cur")
        rpi.fit(f"cur and ({core})", f"m0 and ({core})")  # the frame of the whole views
        rpi.load(wn["first"], "ref")
        rpi.fit(f"ref and {DOM1}", f"cur and {DOM1}")  # the first structure's switch on this structure's domain I

    geo = {}
    for k in keys:
        load(k)
        pts = rpi.xyz(f"cur and ({site})")
        q = (pts - pts.mean(0)) @ m[:, :2]
        geo[k] = {"mean": pts.mean(0), "lo": q.min(0), "hi": q.max(0), "nuc": rpi.centroid(f"cur and resn {lig}")}
    Wf = max(g["hi"][0] - g["lo"][0] for g in geo.values()) + 2 * ZOOM_PAD_A
    Hf = max(g["hi"][1] - g["lo"][1] for g in geo.values()) + 2 * ZOOM_PAD_A
    Wf = max(Wf, aspect_min * Hf)  # width / height at the least: a row of frames stays low on the page
    isize = (900, int(round(900 * Hf / Wf)))
    print(f"{out_stem}: field {Wf:.1f} x {Hf:.1f} A, {isize[0]} x {isize[1]} px", flush=True)
    res = []
    alphas, rpi.DEPTH_BINS = rpi.DEPTH_BINS, tuple((lo, a) for (lo, _a), a in zip(rpi.DEPTH_BINS, DEPTH_ALPHA))
    for k in keys:
        load(k)
        g = geo[k]
        mid = 0.5 * (g["lo"] + g["hi"])
        centre = g["mean"] + m[:, 0] * mid[0] + m[:, 1] * mid[1]
        # the field as a box in the picture of the whole view (its pixels: the full render minus its crop, fixed by
        # the anchor of the nucleotide); a box that reaches past the picture is moved back inside it
        wdoc = json.loads((rpi.OUT / f"{whole_of(k)}.json").read_text())
        wsize = tuple(wdoc["notes"]["render_size"])
        boxed = box_keys is None or k in box_keys
        nuc = geo[whole_key(k) if whole_key else k]["nuc"]  # the nucleotide of the structure that whole view shows
        off = st.project(nuc, wview, *wsize)[0] - np.array(wdoc["anchors"]["lab:nucleotide"], dtype=float)
        c_px = st.project(centre, wview, *wsize)[0] - off
        half = 0.5 * np.array([Wf, Hf]) * wdoc["px_per_A"]
        lim = np.array(wdoc["size"], dtype=float)
        move = np.clip(c_px, half + BOX_EDGE_PX, lim - half - BOX_EDGE_PX) - c_px  # pixels, y down
        ok = lim >= 2 * (half + BOX_EDGE_PX)  # an axis on which the picture is smaller than the box: left as it is
        move = np.where(ok, move, 0.0) / wdoc["px_per_A"]
        centre = centre + move[0] * m[:, 0] - move[1] * m[:, 1]
        iview = look(wview, m[:, 0], m[:, 1], m[:, 2], centre, Hf, st)
        ins = rpi.Inset(f"{out_stem}_{k}", isize)
        ins.anchor(f"lab:{NAME[lig]}", rpi.centroid(f"cur and resn {lig}"))
        ins.anchor("lab:Mg", rpi.centroid("cur and resn MG"))
        ins.anchor("lab:switch I", rpi.centroid("cur and chain A and resi 52"))
        ins.anchor("lab:Thr62", rpi.centroid(f"cur and {THR62}"))
        c0 = {a.resi: np.array(a.coord) for a in cmd.get_model(f"ref and name CA and {SWITCH}").atom}
        pairs = [(c0[a.resi], np.array(a.coord)) for a in cmd.get_model(f"cur and name CA and {SWITCH}").atom if a.resi in c0]
        a0, a1 = max(pairs, key=lambda pq: np.linalg.norm(pq[1] - pq[0]))
        far = float(np.linalg.norm(a1 - a0))
        rms = float(np.sqrt(np.mean([((b - a) ** 2).sum() for a, b in pairs])))
        d0 = {a.resi: np.array(a.coord) for a in cmd.get_model(f"m0 and name CA and {DOM1}").atom}
        dp = [(d0[a.resi], np.array(a.coord)) for a in cmd.get_model(f"cur and name CA and {DOM1}").atom if a.resi in d0]
        swing = R.kabsch_angle(np.array([a for a, _b in dp]), np.array([b for _a, b in dp]))  # domain I, common frame
        # 21 Nov 2026, the user: "Why the inset have missing arrows in the last two insets AND the arrows shown are
        # too straight here. You should have two different arrows one for the ligand and the other for effector helix
        # turning into beta hairpin." Every frame now carries the switch arrow, measured against the first structure
        # on this structure's own domain I, so a swing of domain I no longer suppresses it, and the arrows are drawn
        # as arcs. The second arrow is the one that can be measured: the nucleotide does not move in the frame of
        # domain I (its pose holds to a median of 0.4 A), whereas Thr62, which holds the Mg2+ in the first structure,
        # leaves it.
        own = far >= 2.5  # the switch has moved against the first structure, in the frame of domain I
        if own:
            ins.arrow(a0, a1, rad=ARC_RAD, label=f"{far:.0f} Å")
        mg, og = rpi.centroid("cur and resn MG"), rpi.centroid(f"cur and {THR62_OG1}")
        d_mg = float(np.linalg.norm(mg - og))
        og0 = rpi.centroid(f"ref and {THR62_OG1}")  # where Thr62 held the Mg2+ in the first structure
        d_og = float(np.linalg.norm(og - og0))
        # The contact is broken: a second arc runs from where Thr62 held the ion. Where that travel is the switch
        # motion itself (the two displacements within ``SAME_MOTION_DEG``, as in state 2, where they lie 1 degree
        # apart), one arrow carries both and the second is left out.
        def _px(q):  # the point as the close-up's camera draws it: the overlap is a question of the picture
            return np.asarray(st.project(np.asarray(q, float), iview, *isize)[0], float)

        v_s, v_t = _px(a1) - _px(a0), _px(og) - _px(og0)
        nn = np.linalg.norm(v_s) * np.linalg.norm(v_t)
        par = float(np.degrees(np.arccos(np.clip(np.dot(v_s, v_t) / nn, -1.0, 1.0)))) if own and nn > 1e-9 else 180.0
        if d_mg > 3.0 and d_og >= 2.5 and par >= SAME_MOTION_DEG:
            ins.arrow(og0, og, rad=-1.7 * ARC_RAD, label=f"Thr62 {d_og:.0f} Å")  # bowed the other way, clear of the switch label
        hb = []
        if d_mg <= 3.0:
            hb.append(rpi.hbond(f"hb_{k.replace('-', '_')}", "cur and resn MG", f"cur and {THR62_OG1}"))
            ins.line(mg, og)
        cmd.set_bond("stick_radius", 0.5, "cur and not polymer")
        cmd.set("sphere_scale", 0.5, "cur and resn MG")
        # the first structure's switch in solid grey under the slate one (both over the faded context), or, where
        # domain I has swung, the grey ghost of the whole view: domain I of the first structure in the common frame
        first_switch = [(f"ref and polymer and {SWITCH}", "cartoon", "ghost_solid")]  # every frame: one grey reference
        ghost = []
        png = rpi.render(ins.stem, iview, isize,
                         under=[(f"cur and polymer and not ({DOM1})", "cartoon", "sage"),
                                (f"cur and polymer and {DOM1}", "cartoon", "gold_ctx")],
                         ghost=ghost,
                         top=first_switch + [(f"cur and polymer and {SWITCH}", "cartoon", "slate"), (f"cur and {THR62}", "sticks", "slate"),
                                             (f"cur and resn {lig}", "sticks", "el:lig_dark"), ("cur and resn MG", "spheres", "el_Mg")],
                         extra=hb, depth_site=f"cur and resn {lig}", depth_colours=("sage", "gold_ctx"))
        ins.notes = {"mark": k, "cif": marks[k]["cif"], "view": [float(v) for v in iview], "render_size": list(isize),
                     "field_A": [round(Wf, 2), round(Hf, 2)], "frame": core, "whole": whole_of(k),
                     "mg_thr62_og1_A": round(d_mg, 2), "switch_far_ca_A": round(far, 1), "switch_ca_rmsd_vs_first_A": round(rms, 2), "thr62_og1_vs_first_A": round(d_og, 1), "switch_thr62_angle_px_deg": round(par, 1),
                     "domain_I_turn_deg": round(float(swing), 1)}
        ins.finish(iview, png, box=(0, 0, *isize))
        res.append({"key": k, "stem": ins.stem, "prev": None})
        print(f"  {ins.stem}: Mg-Thr62 OG1 {d_mg:.2f} A, switch I farthest C-alpha {far:.1f} A, RMSD {rms:.1f} A, "
              f"domain I turned {swing:.1f} deg", flush=True)
        if not boxed:
            continue
        corners = [centre + sx * 0.5 * Wf * m[:, 0] + sy * 0.5 * Hf * m[:, 1] for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
        for n_, q in enumerate(st.project(np.array(corners), wview, *wsize) - off):
            wdoc["anchors"][f"zoombox0:{n_}"] = [float(q[0]), float(q[1])]
        (rpi.OUT / f"{whole_of(k)}.json").write_text(json.dumps(wdoc, indent=1))
    rpi.DEPTH_BINS = alphas
    (rpi.OUT / f"{out_stem.removeprefix('path_')}_insets.json").write_text(json.dumps(res, indent=1))


def render_whole(E, R, cmd, A) -> None:
    R.CAMERAS["like_apo"] = camera_like_apo
    apo_camera(R, cmd)
    R.CFG[PLANE] = whole_cfg(E, A, "GDP")
    res = R.render_target(PLANE)
    (E.OUT / f"{PLANE}_insets.json").write_text(json.dumps(res, indent=1))
    print(PLANE, [r["key"] for r in res], flush=True)


def render_site(E, R, cmd, A) -> None:
    render_zooms(E, R, cmd, PLANE, ROW, "GDP", lambda k: f"path_{PLANE}_{k}", f"path_{SITE}")


def render_gnp_whole(E, R, cmd, A) -> None:
    R.CAMERAS["like_apo"] = camera_like_apo
    apo_camera(R, cmd)
    R.CFG[GNP_WHOLE] = whole_cfg(E, A, "GNP")
    render_alias(E, R, GNP_PLANE, GNP_WHOLE, ["S1"])


def render_gnp_site(E, R, cmd, A) -> None:
    """The close-ups of the GppNHp switch-I plane, all in the frame and the camera of the whole view of state 1, which
    receives the field of the state-1 close-up as its box (the other close-ups have the same field about their own
    switch). The render index of the plane is rewritten for them."""
    route = json.loads((E.OUT / f"{GNP_PLANE}_route.json").read_text())
    marks = {m["key"] for m in json.loads((E.OUT / f"{GNP_PLANE}_structures.json").read_text())["marks"] if m.get("cif")}
    keys = [k for k in route["order"] if k in marks and k in GNP_KEYS]
    # the switch of states 2 and 3 runs up the side of domain I in this camera: a field taller than wide
    render_zooms(E, R, cmd, GNP_PLANE, keys, "GNP", lambda k: f"path_{GNP_WHOLE}_S1", f"path_{GNP_PLANE}", box_keys=("S1",),
                 aspect_min=0.9, whole_key=lambda k: "S1")
    idx = json.loads((R.rpi.OUT / f"{GNP_PLANE}_insets.json").read_text())
    (E.OUT / f"{GNP_PLANE}_insets.json").write_text(json.dumps(
        [{**r, "prev": route.get("prev", {}).get(r["key"])} for r in idx], indent=1))


STEPS = {"whole": render_whole, "site": render_site, "gnp-whole": render_gnp_whole, "gnp-site": render_gnp_site}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("rows", nargs="+", choices=list(STEPS))
    a = ap.parse_args()
    E, R, cmd = session()
    from scripts.paper import render_anchored_insets as A

    for name in STEPS:  # whole views before the close-ups that write their boxes into them
        if name in a.rows:
            STEPS[name](E, R, cmd, A)


if __name__ == "__main__":
    main()

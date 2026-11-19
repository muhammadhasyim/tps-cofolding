#!/usr/bin/env python
"""The ten structures of path 1 of the aurodox pose plane, drawn so that their motion can be read (18 Nov 2026, the
user's comment on the figure: "it's not clear how things move relative to the reference configuration, i.e., is it
turning? What is the hinge, and what rotation, etc.?").

Measured first, in the frame of domain I (C-alpha of residues 1-210 superposed on state 1), two things move along
this path:

* domains II and III (residues 211-403) turn as ONE rigid body against domain I: by 4-27 degrees up to state 4, and
  by 57-86 degrees in the open structures (state 7 on), with a residual of 0.4-1.4 A. The axes of states 7, 8, 9 and of
  the last transition state agree within 3 degrees and pass the linker between domains I and II (residues 214-215):
  one hinge;
* the antibiotic shifts and turns. At state 4 it has swung by 148 degrees about its pyridone end (that end moves
  4.9 A, the other 36 A) from domain II into the cleft of domains I and III; in state 9 it lies on domain II as in
  state 1 (2.8 A in the frame of domains II-III) and is carried along by their turn.

Every structure is therefore drawn from ONE camera that looks down that hinge axis, domain I left of the hinge, in one
frame of one size (the panels can be compared place by place): domain I in sage (the fixed frame), domains II-III in
slate over their place in state 1 in grey, the antibiotic as heavy gold sticks over its state-1 pose in grey, with its
pyridone ring as a dark bead so that a turn end over end shows as the bead changing sides. The layers are flat and the
antibiotic is drawn last, so that no ribbon hides it. The JSON of each panel holds the pixels of the hinge, of the rim
of domains II-III and of the two ends of the antibiotic in both structures, and the measured numbers
(``notes["motion"]``); ``scripts.paper.body_figures.eftu_aurodox_path1`` draws the arcs and the angles from them.

    PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -P -m scripts.paper.eftu_aurodox_hinge_insets
"""
from __future__ import annotations

import json

import numpy as np

T = "aurodox-antibiotic"
PATH1 = ["S2", "T2-3-0", "S3", "T3-4-0", "S4", "S10", "T4-8-0", "S8", "T7-8-0", "S7"]
STEM = "hinge1_" + T + "_{}"
DOM1 = "chain A and resi 1-210"
DOM23 = "chain A and resi 211-403"
MAU = "resn MAU"
HINGE_KEYS = ("S10", "S8", "T7-8-0", "S7")  # the open structures whose axes agree: the hinge is their mean axis
STICK = 0.85  # A, stick radius of the antibiotic
PAD = 7.0  # A around everything drawn, in every panel: room for the arc past the rim of domains II-III
WIDTH = 1500  # pixels of a panel
END_DARK, END_GHOST, SLATE_BODY = "#3a2a10", "#8d948f", "#aab4d8"


def ring_with(names: list, X: np.ndarray, start: str, size: int = 6) -> list:
    """The atoms of the ring of ``size`` members through ``start`` (bonds from distances below 1.75 A)."""
    i0 = names.index(start)
    nb = [np.flatnonzero((np.linalg.norm(X - X[i], axis=1) < 1.75) & (np.arange(len(X)) != i)) for i in range(len(X))]

    def walk(path):
        if len(path) == size:
            return path if i0 in nb[path[-1]] else None
        for j in nb[path[-1]]:
            if j not in path:
                got = walk(path + [j])
                if got:
                    return got
        return None

    ring = walk([i0])
    if ring is None:
        raise ValueError(f"no {size}-ring through {start}")
    return [names[i] for i in ring]


def render() -> dict:
    from scripts.paper import eftu_biochemical_figure as B
    from scripts.paper import eftu_branch_insets as BI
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
    marks = {m["key"]: m for m in json.loads((E.OUT / f"{T}_structures.json").read_text())["marks"]}
    rpi.reset()
    for name, col in (("end_dark", END_DARK), ("end_ghost", END_GHOST), ("slate_body", SLATE_BODY)):
        cmd.set_color(name, st.rgb(col))
    rpi.load(marks[PATH1[0]]["cif"], "m0")
    obj = {PATH1[0]: "m0"}
    for i, k in enumerate(PATH1[1:], 1):
        obj[k] = f"p{i}"
        rpi.load(marks[k]["cif"], obj[k])
        rpi.fit(f"{obj[k]} and {DOM1}", f"m0 and {DOM1}")

    # ---- the antibiotic in state 1: its atoms, its long axis, its pyridone ring (the ring that holds N1)
    lig0 = {a.name: np.array(a.coord) for a in cmd.get_model(f"m0 and {MAU}").atom}
    names = sorted(lig0)
    A = np.array([lig0[n] for n in names])
    ring = ring_with(names, A, "N1")
    ring_sel = "name " + "+".join(ring)
    long_ax = np.linalg.svd(A - A.mean(0))[2][0]
    proj = (A - A.mean(0)) @ long_ax
    if proj[[names.index(n) for n in ring]].mean() > 0:
        proj = -proj  # the pyridone end is the low end
    far = [names[i] for i in np.argsort(proj)[-8:]]  # the eight atoms of the other end
    far_i = [names.index(n) for n in far]
    ring_i = [names.index(n) for n in ring]

    # ---- the motion of every structure against state 1
    motion, geom = {}, {}
    for k in PATH1[1:]:
        o = obj[k]
        P0, P1, _keys = BI.paired(cmd, f"m0 and {DOM23} and name CA", f"{o} and {DOM23} and name CA")
        R, tv = BI.kabsch(P0, P1)
        ang, axis, foot = BI.screw(R, tv, P0.mean(0))
        resid = float(np.sqrt((((P0 @ R.T + tv) - P1) ** 2).sum(1).mean()))
        lig = {a.name: np.array(a.coord) for a in cmd.get_model(f"{o} and {MAU}").atom}
        Bc = np.array([lig[n] for n in names])
        Rl, tl = BI.kabsch(A, Bc)
        turn = float(np.degrees(np.arccos(np.clip((np.trace(Rl) - 1.0) / 2.0, -1.0, 1.0))))
        d = np.linalg.norm(Bc - A, axis=1)
        # the antibiotic seen from domains II-III: both poses in the frame of those domains
        Rb, tb = BI.kabsch(P1, P0)
        Bd = Bc @ Rb.T + tb
        Rd, _td = BI.kabsch(A, Bd)
        motion[k] = {"domains_turn_deg": round(ang, 1), "domains_rigid_residual_A": round(resid, 2),
                     "aurodox_shift_A": round(float(np.linalg.norm(Bc.mean(0) - A.mean(0))), 1), "aurodox_turn_deg": round(turn, 0),
                     "aurodox_internal_A": round(float(np.sqrt((((A @ Rl.T + tl) - Bc) ** 2).sum(1).mean())), 1),
                     "aurodox_ring_end_A": round(float(d[ring_i].mean()), 1), "aurodox_far_end_A": round(float(d[far_i].mean()), 1),
                     "in_domains_frame": {"shift_A": round(float(np.linalg.norm(Bd.mean(0) - A.mean(0))), 1),
                                          "turn_deg": round(float(np.degrees(np.arccos(np.clip((np.trace(Rd) - 1.0) / 2.0, -1.0, 1.0)))), 0),
                                          "rmsd_A": round(float(np.sqrt(((Bd - A) ** 2).sum(1).mean())), 1)}}
        geom[k] = (axis, foot, P0, P1, Bc)
    ref = geom[HINGE_KEYS[0]][0]
    axes = np.array([geom[k][0] * np.sign(geom[k][0] @ ref) for k in HINGE_KEYS])
    hinge_axis = axes.mean(0) / np.linalg.norm(axes.mean(0))
    hinge = np.mean([geom[k][1] for k in HINGE_KEYS], axis=0)
    for k in PATH1[1:]:
        motion[k]["axis_to_hinge_deg"] = round(float(np.degrees(np.arccos(np.clip(abs(geom[k][0] @ hinge_axis), 0, 1)))), 0)
        print(k, json.dumps(motion[k]), flush=True)
    ca = {int(a.resi): np.array(a.coord) for a in cmd.get_model("m0 and chain A and name CA").atom}
    res_sorted = sorted(ca)
    dist = np.linalg.norm(np.cross(np.array([ca[r] for r in res_sorted]) - hinge, hinge_axis), axis=1)
    hinge_res = [res_sorted[i] for i in np.argsort(dist)[:5]]
    print("hinge: residues nearest the axis", hinge_res, "; pyridone ring", ring, "; far end", far, flush=True)

    # ---- one camera down the hinge axis, domain I beside the hinge; one frame for the ten panels
    cI = rpi.centroid(f"m0 and {DOM1}")
    ez = hinge_axis if (A.mean(0) - rpi.centroid("m0 and chain A")) @ hinge_axis > 0 else -hinge_axis
    up = cI - hinge
    ey = up - (up @ ez) * ez
    ey /= np.linalg.norm(ey)
    ex = np.cross(ey, ez)
    ex, ey = -ey, ex  # the page turned a quarter: domain I at the left, domains II-III beside it (a frame wider than high)
    every = np.vstack([rpi.xyz(f"{o} and (chain A or {MAU})") for o in obj.values()])
    q = (every - hinge) @ np.column_stack([ex, ey])
    lo, hi = q.min(0) - PAD, q.max(0) + PAD
    wA, hA = float(hi[0] - lo[0]), float(hi[1] - lo[1])
    centre = hinge + 0.5 * (lo[0] + hi[0]) * ex + 0.5 * (lo[1] + hi[1]) * ey
    size = (WIDTH, int(round(WIDTH * hA / wA)))
    cmd.orient("m0 and polymer")
    view = BI.look(cmd.get_view(), ex, ey, ez, centre, hA, st)
    P0all = geom[HINGE_KEYS[0]][2]
    rim_i = int(np.argmax(np.linalg.norm((P0all - hinge) @ np.column_stack([ex, ey]), axis=1)))  # the rim of domains II-III
    cmd.set_bond("stick_radius", STICK, MAU)
    cmd.set("sphere_scale", 0.95, f"{MAU} and {ring_sel}")
    cmd.set_bond("stick_radius", 0.45, "resn GDP")
    W, H = size

    def layer(stem: str, tag: str, items: list, ink: str):
        rpi.show_set(items)
        cmd.set("ray_trace_color", ink)
        cmd.set_view(view)
        png = rpi.TMP / f"{stem}_{tag}.png"
        cmd.png(str(png), width=W, height=H, ray=1)
        return png

    for k in PATH1:
        o, stem = obj[k], STEM.format(k)
        first = k == PATH1[0]
        layers = [(layer(stem, "frame", [(f"{o} and {DOM1}", "cartoon", "sage"), (f"{o} and resn GDP", "sticks", "sage_dark")], "outline_ink"), 1.0)]
        if not first:
            layers.append((layer(stem, "ghostdom", [(f"m0 and {DOM23}", "cartoon", "ghost")], "ghost_ink"), 1.0))
        layers.append((layer(stem, "dom", [(f"{o} and {DOM23}", "cartoon", "slate_body")], "outline_ink"), 1.0))
        if not first:
            layers.append((layer(stem, "ghostlig", [(f"m0 and {MAU}", "sticks", "ghost"), (f"m0 and {MAU} and {ring_sel}", "spheres", "end_ghost")], "ghost_ink"), 1.0))
        layers.append((layer(stem, "lig", [(f"{o} and {MAU}", "sticks", "el:gold"), (f"{o} and {MAU} and {ring_sel}", "spheres", "end_dark")], "outline_ink"), 1.0))
        full = rpi.OUT / f"{stem}_full.png"
        st.stack(layers, full)
        ins = rpi.Inset(stem, size)
        ins.anchor("hinge", hinge)
        ins.anchor("lig0:ring", A[ring_i].mean(0))
        ins.anchor("lig0:far", A[far_i].mean(0))
        ins.anchor("lig0:c", A.mean(0))
        ins.anchor("rim0", P0all[rim_i])
        ins.anchor("dom0", P0all.mean(0))
        if first:
            Bc, P1 = A, P0all
            for name, sel in (("I", DOM1), ("II", "chain A and resi 211-300"), ("III", "chain A and resi 301-403"), ("GDP", "resn GDP")):
                ins.anchor(f"lab:{name}", rpi.centroid(f"m0 and ({sel})"))
        else:
            _axis, _foot, _P0, P1, Bc = geom[k]
        ins.anchor("lig:ring", Bc[ring_i].mean(0))
        ins.anchor("lig:far", Bc[far_i].mean(0))
        ins.anchor("lig:c", Bc.mean(0))
        ins.anchor("rim", P1[rim_i])
        ins.anchor("dom", P1.mean(0))
        ins.notes = {"mark": k, "over": PATH1[0], "cif": marks[k]["cif"], "first": marks[PATH1[0]]["cif"], "frame": DOM1,
                     "view": list(map(float, view)), "render_size": list(size), "hinge_residues": hinge_res,
                     "pyridone_ring": ring, "far_end": far, "motion": motion.get(k, {})}
        ins.finish(view, full, box=(0, 0, W, H))
    return motion


if __name__ == "__main__":
    render()

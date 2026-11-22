#!/usr/bin/env python
"""Whole views and pocket close-ups of the three Runs N' Poses complexes of Figure 14 (22 Nov 2026).

The user on the caption of that figure: "If there's a state 3, we should also display that? Why we are not visualizing
this well? Also, why the transition goes from 1 to three? This makes no sense for 8A3A. ... I don't mind if it requires
you to make the figure taller and become a single page figure. ... I don't understand the C02 C10 R and S thing ... Make
the structural visualizations as 'simple' as the rest of the other figures in this paper".

So every state of a complex gets one panel, drawn as the other case studies draw theirs: the whole protein of state 1
with a dashed box, the framed close-up of that box (a true zoom: the same frame of superposition, the same camera), and
each further state of the site in the same field, in colour over the grey pose of state 1, with one arc for the atom
that travels farthest and the turn of the ligand. A state at another site (8C3U, state 3) cannot stand in that field,
so it is drawn in the whole protein, in colour over the grey pose of state 1, with the distance between the sites.

Frame: every structure is superposed on state 1 over the pocket C-alpha atoms of the frozen measurements
(``measurements.json``, ``core_CA_keys``), which reproduces their turn, shift and internal RMSD (checked below).
Camera: the two largest principal axes of the atoms of state 1 and of the complex's main alternative lie on the page
(for 8C3U the line between the two sites runs across the page), seen from the solvent side of the site.

    PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -m scripts.paper.rnp_pose_insets [--look perfect]

``--look perfect`` (22 Nov 2026, the user on the ``perfect_viz`` ribbons: "Figure 14 first") renders the same panels
with the lighting, ribbon geometry and palette of ``perfect_viz`` (``scripts/paper/perfect_look.py``) into
``OUT_PERFECT``; cameras, fields, arrows and anchors are the same, and the grey pose of state 1 is a shade darker than
that palette's grey for ribbons, which is too pale for sticks.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
BASE = REPO / "outputs/analysis/string_drag_20261113/figure_preview/fig_fonts_20261118/rnp_base"
OUT = REPO / "outputs/analysis/rnp_poses_20261122"
OUT_PERFECT = REPO / "outputs/analysis/rnp_poses_perfect_20261122"
LOOK = "flat"  # or "perfect"
#: the grey pose of state 1 (close-ups, ghost layer) and the grey ligand of a whole view, per look
GREYS = {"flat": ("#c9cfca", "#bdc2bd"), "perfect": ("#a9b3ad", "#b3bdb7")}
#: per complex: the states that share the site of state 1 (close-ups, in the order of the figure), the states at another
#: site (whole views), the pair of states whose atoms set the camera, and the pocket side chains drawn as sticks (model
#: numbering, the residues the earlier panels named)
CFG = {
    "rnp_8a3a_kyr": dict(site=["S1", "S2", "S4"], far=[], pair=("S1", "S4"), residues={"Phe77": 77, "Asp123": 123}),
    "rnp_8cjg_uv3": dict(site=["S1", "S2"], far=[], pair=("S1", "S2"), residues={"Met224": 224, "Ser531": 531}),
    "rnp_8c3u_t9c": dict(site=["S1", "S2"], far=["S3"], pair=("S1", "S2"), residues={"Glu105": 105, "Met148": 148}),
}
THREE = {"Phe": "PHE", "Asp": "ASP", "Asn": "ASN", "Met": "MET", "Ser": "SER", "Gln": "GLN", "Glu": "GLU", "Val": "VAL"}
ASPECT = 1.7  # width / height of a close-up (the camera lays the poses along the page, so a wide field keeps them large)
PAD_A = 2.5  # room around the ligands in a close-up
RES_PAD_A = 0.8  # ... and around the centres of the named side chains, which the field must hold
WHOLE_PAD_A = 2.5
MIN_ARROW_A = 2.0  # the farthest atom must travel this far for a motion arc
LIG_R, WHOLE_LIG_R = 0.36, 0.75  # stick radii of the ligand in a close-up and in the whole protein
CHECK = dict(rotation_degrees=0.6, centroid_shift_A=0.06, internal_rmsd_A=0.06)  # agreement with the frozen measurements


def kabsch(P: np.ndarray, Q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """R, t with Q ~ P @ R.T + t."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    return R, qc - R @ pc


def pose_metrics(P0: np.ndarray, P1: np.ndarray) -> dict:
    """Turn, centroid shift and internal RMSD of a ligand between two poses (matched atoms, one frame)."""
    R, t = kabsch(P0, P1)
    ang = float(np.degrees(np.arccos(np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0))))
    fit = P0 @ R.T + t
    return {"rotation_degrees": ang, "centroid_shift_A": float(np.linalg.norm(P1.mean(0) - P0.mean(0))),
            "internal_rmsd_A": float(np.sqrt(((fit - P1) ** 2).sum(1).mean())),
            "pocket_frame_rmsd_A": float(np.sqrt(((P0 - P1) ** 2).sum(1).mean()))}


def session(out: Path = OUT):
    import pymol
    from pymol import cmd

    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    pymol.finish_launching(["pymol", "-qc"])
    if LOOK == "perfect":
        from scripts.paper import perfect_look

        perfect_look.install(st)
    rpi.cmd = cmd
    rpi.OUT = out
    rpi.TMP = out / "layers"
    rpi.TMP.mkdir(parents=True, exist_ok=True)
    return rpi, st, cmd


def render_target(t: str, rpi, st, cmd, ribbon: bool) -> list[dict]:
    from scripts.paper.eftu_branch_insets import look

    cfg = CFG[t]
    meas = json.loads((BASE / "measurements.json").read_text())[t]
    core = "chain A and resi " + "+".join(r for _c, r, _a in meas["core_CA_keys"])
    cif = {k: str(BASE / "structures" / f"{t}_{k}.cif") for k in cfg["site"] + cfg["far"]}
    res_sel = "chain A and resi " + "+".join(str(r) for r in cfg["residues"].values())

    def load(k: str) -> None:
        rpi.reset()
        for name, col in zip(("ghost_lig", "ghost_solid"), GREYS[LOOK]):
            cmd.set_color(name, st.rgb(col))
        rpi.load(cif["S1"], "m0")
        rpi.load(cif[k], "cur")
        if k != "S1":
            rpi.fit(f"cur and ({core})", f"m0 and ({core})")

    def lig(obj: str) -> dict:
        return {a.name: np.array(a.coord, dtype=float) for a in cmd.get_model(f"{obj} and not polymer").atom}

    # every pose in the frame of state 1, and its metrics against the frozen ones
    poses, metrics = {}, {}
    for k in cfg["site"] + cfg["far"]:
        load(k)
        if k == "S1":
            for name, r in cfg["residues"].items():
                resn = {a.resn for a in cmd.get_model(f"m0 and chain A and resi {r}").atom}
                assert resn == {THREE[name[:3]]}, (t, name, resn)
            prot = rpi.xyz("m0 and polymer")
            side = np.array([rpi.centroid(f"m0 and chain A and resi {r} and not name N+C+O+CA") for r in cfg["residues"].values()])
        poses[k] = lig("cur")
    names = sorted(set.intersection(*(set(p) for p in poses.values())))
    P = {k: np.array([poses[k][n] for n in names]) for k in poses}
    for k in poses:
        if k == "S1":
            continue
        metrics[k] = pose_metrics(P["S1"], P[k])
        old = meas["states"][k]["metrics"]
        for key, tol in CHECK.items():
            assert abs(metrics[k][key] - old[key]) <= tol, (t, k, key, metrics[k][key], old[key])
        print(f"  {t} {k}: turn {metrics[k]['rotation_degrees']:.1f} deg, shift {metrics[k]['centroid_shift_A']:.2f} A, "
              f"internal {metrics[k]['internal_rmsd_A']:.2f} A (frozen measurements reproduced)", flush=True)

    # the camera
    X = np.vstack([P[cfg["pair"][0]], P[cfg["pair"][1]]])
    c = X.mean(0)
    if cfg["far"]:
        ex = P[cfg["far"][0]].mean(0) - P["S1"].mean(0)
        ex /= np.linalg.norm(ex)
        Y = (X - c) - np.outer((X - c) @ ex, ex)
        ey = np.linalg.eigh(Y.T @ Y)[1][:, -1]
        ey -= (ey @ ex) * ex
        ey /= np.linalg.norm(ey)
    else:
        v = np.linalg.eigh((X - c).T @ (X - c))[1]
        ex, ey = v[:, -1], v[:, -2]
    ez = np.cross(ex, ey)
    if ez @ (c - prot.mean(0)) < 0:  # the camera stands on the solvent side of the site
        ey, ez = -ey, -ez
    m = np.column_stack([ex, ey, ez])

    # one field for the close-ups of the site
    S = np.vstack([P[k] for k in cfg["site"]])
    q, qr = (S - c) @ m[:, :2], (side - c) @ m[:, :2]
    lo = np.minimum(q.min(0) - PAD_A, qr.min(0) - RES_PAD_A)
    hi = np.maximum(q.max(0) + PAD_A, qr.max(0) + RES_PAD_A)
    Wf, Hf = hi - lo
    Wf, Hf = max(Wf, ASPECT * Hf), max(Hf, Wf / ASPECT)
    mid = 0.5 * (lo + hi)
    centre = c + mid[0] * ex + mid[1] * ey
    isize = (900, int(round(900 / ASPECT)))
    load("S1")
    base_view = list(cmd.get_view())
    iview = look(base_view, ex, ey, ez, centre, Hf, st)
    print(f"  {t}: close-up field {Wf:.1f} x {Hf:.1f} A", flush=True)

    # the whole protein in the same camera, with room for the box of the close-ups
    corners = [centre + sx * 0.5 * Wf * ex + sy * 0.5 * Hf * ey for sx, sy in ((-1, 1), (1, 1), (1, -1), (-1, -1))]
    A = np.vstack([prot] + [P[k] for k in poses] + [np.array(corners)])
    qa = (A - c) @ m[:, :2]
    wlo, whi = qa.min(0) - WHOLE_PAD_A, qa.max(0) + WHOLE_PAD_A
    Ww, Hw = whi - wlo
    wcentre = c + 0.5 * (wlo[0] + whi[0]) * ex + 0.5 * (wlo[1] + whi[1]) * ey
    wsize = (int(round(900 * Ww / max(Ww, Hw))), int(round(900 * Hw / max(Ww, Hw))))
    wview = look(base_view, ex, ey, ez, wcentre, Hw, st)

    res = []

    def whole(k: str) -> None:
        load(k)
        ins = rpi.Inset(f"pose_{t}_whole_{k}", wsize)
        ins.anchor("ligand", rpi.centroid("cur and not polymer"))
        top = []
        if k == "S1":
            for n_, p in enumerate(corners):
                ins.anchor(f"zoombox0:{n_}", p)
        else:
            a0, a1 = P["S1"].mean(0), P[k].mean(0)
            ins.arrow(a0, a1, label=f"{np.linalg.norm(a1 - a0):.0f} Å")
            ins.anchor("first", a0)
            top.append(("m0 and not polymer", "sticks", "ghost_solid"))
        top.append(("cur and not polymer", "sticks", "el:gold"))
        cmd.set_bond("stick_radius", WHOLE_LIG_R, "(cur or m0) and not polymer")
        png = rpi.render(ins.stem, wview, wsize, under=[("cur and polymer", "cartoon", "sage")], top=top)
        ins.notes = {"mark": k, "cif": cif[k], "view": [float(v) for v in wview], "render_size": list(wsize),
                     "metrics": metrics.get(k), "frame": core}
        ins.finish(wview, png, box=(0, 0, *wsize))
        res.append({"key": k, "stem": ins.stem, "kind": "whole"})

    def close(k: str) -> None:
        load(k)
        ins = rpi.Inset(f"pose_{t}_{k}", isize)
        ins.anchor("ligand", rpi.centroid("cur and not polymer"))
        for name, r in cfg["residues"].items():
            ins.anchor(f"lab:{name}", rpi.centroid(f"cur and chain A and resi {r} and not name N+C+O+CA"))
        ghost = []
        mk = metrics.get(k)
        note = {}
        if k != "S1":
            ghost.append(("m0 and not polymer", "sticks", "ghost_lig"))
            d = np.linalg.norm(P[k] - P["S1"], axis=1)
            j = int(d.argmax())
            note = {"farthest_atom": names[j], "farthest_A": round(float(d[j]), 2)}
            if d[j] >= MIN_ARROW_A:
                a0, a1 = P["S1"][j], P[k][j]
                A0, A1, Pm = (st.project(p, iview, *isize)[0] for p in (a0, a1, 0.5 * (P["S1"].mean(0) + P[k].mean(0))))
                dx, dy = A1 - A0
                # the bow away from the middle of the two poses (matplotlib's arc3: control point at mid + rad * (-dy, dx))
                side = float(np.sign(np.array([-dy, dx]) @ (Pm - 0.5 * (A0 + A1)))) or 1.0
                rad = -side * float(np.clip(np.tan(np.radians(mk["rotation_degrees"]) / 4.0), 0.2, 0.55))
                ins.arrow(a0, a1, rad=rad, kind="swing", label=f"{mk['rotation_degrees']:.0f}°")
        top = [(f"cur and ({res_sel}) and not name N+C+O", "sticks", "sage"), ("cur and not polymer", "sticks", "el:gold")]
        cmd.set_bond("stick_radius", LIG_R, "(cur or m0) and not polymer")
        under = []
        if ribbon:  # the pocket's ribbon, pale, behind everything
            pocket = "cur and polymer and (byres (cur and polymer within 9 of (m0 and not polymer)))"
            under.append((pocket, "cartoon", "sage"))
        png = rpi.render(ins.stem, iview, isize, under=under, ghost=ghost, top=top, under_alpha=0.35, ghost_alpha=0.9)
        ins.notes = {"mark": k, "cif": cif[k], "view": [float(v) for v in iview], "render_size": list(isize),
                     "field_A": [round(float(Wf), 2), round(float(Hf), 2)], "frame": core, "metrics": mk, **note}
        ins.finish(iview, png, box=(0, 0, *isize))
        res.append({"key": k, "stem": ins.stem, "kind": "close"})

    whole("S1")
    for k in cfg["site"]:
        close(k)
    for k in cfg["far"]:
        whole(k)
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("targets", nargs="*", default=list(CFG))
    ap.add_argument("--no-ribbon", action="store_true", help="close-ups without the pale ribbon of the pocket")
    ap.add_argument("--look", choices=("flat", "perfect"), default="flat")
    a = ap.parse_args()
    global LOOK
    LOOK = a.look
    out = OUT_PERFECT if LOOK == "perfect" else OUT
    out.mkdir(parents=True, exist_ok=True)
    rpi, st, cmd = session(out)
    index = {}
    for t in a.targets:
        index[t] = render_target(t, rpi, st, cmd, ribbon=not a.no_ribbon)
        print(t, [r["stem"] for r in index[t]], flush=True)
    old = json.loads((out / "index.json").read_text()) if (out / "index.json").exists() else {}
    (out / "index.json").write_text(json.dumps({**old, **index}, indent=1))


if __name__ == "__main__":
    main()

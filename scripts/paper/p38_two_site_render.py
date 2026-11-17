#!/usr/bin/env python
"""PyMOL renders for the p38alpha two-site figure (17 Nov 2026), in the style of the MAP2K1-FZC row.

State 1 of the cell with SB203580 and 4-FPP (``p38_sb2_gg5``) has SB203580 in the ATP site and 4-FPP in the lipid pocket.
Its states 2 (the ligands have swapped sites) and 3 (4-FPP has slid 11 Å out of the lipid pocket, via the saddle
T1-3-0) are superposed on it over the C-terminal lobe core. Three renders are written beside the paper insets:

``p38ts_whole``  the whole kinase of state 1, pockets in gold and both ligands as spheres, the two close-up frames dashed
                 (anchors ``zoombox0:*`` the ATP site, ``zoombox1:*`` the lipid pocket)
``p38ts_atp``    ATP-site close-up in the camera of the whole view: SB203580 (state 1, slate) and 4-FPP (state 2, gold)
``p38ts_lipid``  lipid-pocket close-up: 4-FPP in state 1 (gold) with the positions of the saddle and of state 3 in grey
                 and the arrow of its slide; SB203580 of state 2 (slate)

    PYTHONPATH=src:. pixi run python -m scripts.paper.p38_two_site_render
"""
from __future__ import annotations

import json

import numpy as np

from scripts.paper.landscape_states import OUT as LS
from scripts.progress_report import inset_style as st
from scripts.progress_report import render_paper_insets as rpi

CORE = "name CA and resi 110-300"
KEYS = {"S1": "m0", "S2": "m1", "T1-3-0": "m2", "S3": "m3"}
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

    for o in KEYS.values():
        (cmd.enable if o in objs else cmd.disable)(o)


def main() -> None:
    import pymol
    from pymol import cmd

    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    marks = {m["key"]: m for m in json.loads((LS / "p38_sb2_gg5_structures.json").read_text())["marks"]}
    rpi.reset()
    cmd.set_color("clash", [0.80, 0.16, 0.16])
    for k, o in KEYS.items():
        rpi.load(marks[k]["cif"], o)
        if k != "S1":
            rpi.fit(f"{o} and ({CORE})", f"m0 and ({CORE})")
    for o in KEYS.values():
        cmd.disable(o)
    cmd.enable("m0")
    sb0, fp0 = rpi.centroid(f"m0 and ({LIG['sb']})"), rpi.centroid(f"m0 and ({LIG['fp']})")
    fp = {k: rpi.centroid(f"{o} and ({LIG['fp']})") for k, o in KEYS.items()}
    slide = float(np.linalg.norm(fp["S3"] - fp["S1"]))
    pocket_atp = "m0 and polymer and (byres (polymer within 5 of (m0 and " + LIG["sb"] + ")))"
    pocket_lip = "m0 and polymer and (byres (polymer within 5 of (m0 and " + LIG["fp"] + ")))"
    # the whole view looks along the direction that is most nearly normal to the planes of the five ligand poses drawn in
    # the close-ups (so that each ligand is seen face-on), with the two pockets side by side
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
    cmd.orient("m0 and polymer", state=1) if False else None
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

    zooms = {
        "atp": dict(focus=f"(m0 and ({LIG['sb']})) or (m1 and ({LIG['fp']}))", buffer=3.0, size=(700, 560)),
        "lipid": dict(focus=f"(m0 and ({LIG['fp']})) or (m3 and ({LIG['fp']})) or (m1 and ({LIG['sb']}))", buffer=2.5, size=(700, 700)),
    }
    cams = {k: frame(vw, z["size"], z["focus"], z["buffer"]) for k, z in zooms.items()}
    whole = rpi.Inset("p38ts_whole", size)
    for i, k in enumerate(("atp", "lipid")):
        for n_, c in enumerate(cams[k][1]):
            whole.anchor(f"zoombox{i}:{n_}", c)
    whole.anchor("sb", sb0)
    whole.anchor("fp", fp0)
    whole.anchor("lab:SB203580", sb0)
    whole.anchor("lab:4-FPP", fp0)
    cmd.set_view(vw)
    # 17 Nov 2026 (the user: "the two ligands in the protein ... by their normal viz not this space filling one"): heavy
    # sticks in element colours over the ribbon, so that they still show at the size of the whole kinase
    cmd.set_bond("stick_radius", 0.55, "m0 and not polymer")
    wpng = rpi.render("p38ts_whole", vw, size, under=[("m0 and polymer", "cartoon", "sage"), (pocket_atp, "cartoon", "gold"),
                                                      (pocket_lip, "cartoon", "gold")],
                      top=[(f"m0 and ({LIG['sb']})", "sticks", "el:slate"), (f"m0 and ({LIG['fp']})", "sticks", "el:gold")])
    cmd.set_bond("stick_radius", 0.22, "m0 and not polymer")
    whole.notes = {"mark": "S1", "cif": marks["S1"]["cif"], "slide_A": round(slide, 2)}
    whole.finish(vw, wpng)

    # ATP site: SB203580 of state 1 over 4-FPP of state 2, residues lining the pocket as sticks
    za = zooms["atp"]
    vz = cams["atp"][0]
    ins = rpi.Inset("p38ts_atp", za["size"])
    for k, sel in LABELS_ATP.items():
        ins.anchor(f"lab:{k}", rpi.centroid(f"m0 and ({sel})"))
    ins.anchor("sb", sb0)
    ins.anchor("fp2", fp["S2"])
    show_only("m0", "m1")
    lin = "(m0 and polymer and (byres (polymer within 4.2 of (m0 and %s)))) or (m1 and polymer and (byres (polymer within 4.2 of (m1 and %s))))" % (LIG["sb"], LIG["fp"])
    cmd.set_view(vz)
    # the pocket itself (17 Nov 2026, the user: "It's hard to see what is the pocket around these ligands"): the walls
    # within 8 A of the ligand as a flat pale surface behind everything, and the ribbon of those residues over it
    wall_atp = rpi.pocket_surface("wall_atp", "m0", f"m0 and ({LIG['sb']})", radius=8.0)
    cmd.disable(wall_atp)
    near_atp = f"m0 and polymer and (byres (polymer within 8 of (m0 and {LIG['sb']})))"
    png = rpi.render("p38ts_atp", vz, za["size"], halo=[wall_atp], halo_alpha=0.55, under=[(near_atp, "cartoon", "sage")], under_alpha=0.55,
                     top=[(f"m0 and polymer and (byres (polymer within 4.2 of (m0 and {LIG['sb']}))) and not name N+C+O", "sticks", "sage"),
                          (f"m0 and ({LIG['sb']})", "sticks", "el:slate"), (f"m1 and ({LIG['fp']})", "sticks", "el:gold")])
    ins.notes = {"mark": "S1", "cif": marks["S1"]["cif"], "other": marks["S2"]["cif"]}
    ins.finish(vz, png, box=(0, 0, *za["size"]))

    # lipid pocket: 4-FPP of state 1, its positions at the saddle and in state 3 in grey, the slide as an arrow
    zl = zooms["lipid"]
    vz = cams["lipid"][0]
    ins = rpi.Inset("p38ts_lipid", zl["size"])
    for k, sel in LABELS_LIP.items():
        ins.anchor(f"lab:{k}", rpi.centroid(f"m0 and ({sel})"))
    ins.anchor("fp1", fp["S1"])
    ins.anchor("fp3", fp["S3"])
    ins.anchor("fpT", fp["T1-3-0"])
    ins.anchor("sb3", rpi.centroid(f"m1 and ({LIG['sb']})"))
    ins.arrow(fp["S1"], fp["S3"], scale=1.0, label="")
    show_only("m0", "m1", "m2", "m3")
    cmd.set_view(vz)
    wall_lip = rpi.pocket_surface("wall_lip", "m0", f"m0 and ({LIG['fp']})", radius=8.0)
    cmd.disable(wall_lip)
    near_lip = f"m0 and polymer and (byres (polymer within 8 of (m0 and {LIG['fp']})))"
    png = rpi.render("p38ts_lipid", vz, zl["size"], halo=[wall_lip], halo_alpha=0.55, under=[(near_lip, "cartoon", "sage")], under_alpha=0.55,
                     ghost=[(f"m2 and ({LIG['fp']})", "sticks", "ghost"), (f"m3 and ({LIG['fp']})", "sticks", "ghost")],
                     top=[(f"m0 and polymer and (byres (polymer within 4.5 of ((m0 or m3) and {LIG['fp']}))) and not name N+C+O", "sticks", "sage"),
                          (f"m0 and ({LIG['fp']})", "sticks", "el:gold"), (f"m1 and ({LIG['sb']})", "sticks", "el:slate")])
    ins.notes = {"mark": "S1", "cif": marks["S1"]["cif"], "slide_A": round(slide, 2)}
    ins.finish(vz, png, box=(0, 0, *zl["size"]))
    print(f"4-FPP slides {slide:.1f} A (state 1 -> 3); saddle {np.linalg.norm(fp['T1-3-0'] - fp['S1']):.1f} A", flush=True)


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Structure insets along a case study's path (states and transition states, in path order), in the style of the
paper's target pages (``render_paper_insets``): a sage cartoon over a pale surface, ligands in slate, the parts that
move in gold over a grey ghost of the previous structure on the path, brown arrows for the displacement of each moving
group from the previous structure (lengthened by ``scale`` when it is small, which the caption states), and red dashes
between heavy atoms of different residues closer than CLASH_A (the model's own clashes, drawn as generated).

Every structure of a target is superposed on the first one over the target's core, and all insets of a target share
one view and one crop, so they can be compared directly.

    python -m scripts.paper.render_path_insets --targets mek1 chignolin

Reads ``outputs/analysis/landscape_states/{target}_structures.json`` and ``{target}_route.json`` (``case_figures``) and
writes ``outputs/analysis/paper_insets/path_{target}_{mark}.png`` / ``.json``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper.landscape_states import OUT as LS
from scripts.progress_report import inset_style as st
from scripts.progress_report import render_paper_insets as rpi

CLASH_A = 2.2
STD = "ALA+ARG+ASN+ASP+CYS+GLN+GLU+GLY+HIS+ILE+LEU+LYS+MET+PHE+PRO+SER+THR+TRP+TYR+VAL"
#: Per target: core (superposition, model numbering), the moving groups (gold, each with an arrow), extra sticks, and the
#: view: "whole" (the whole molecule), "pocket" (the ligand and the residues within 8 A), "region:SEL".
CFG = {
    "chignolin": dict(core="name CA", view="whole", moving={"Tyr2": "resi 2", "Trp9": "resi 9"},
                      sticks="resi 2+9", labels={"Tyr2": "resi 2", "Trp9": "resi 9"}, min_arrow=0.8),
    "mek1": dict(core="polymer and name CA and (byres (polymer within 12 of (not polymer)))", view="pocket",
                 moving={"ring": "not polymer and name C19+C20+C21+C22+C23+C25+N24"}, sticks="",
                 labels={"FZC": "not polymer"}, min_arrow=0.5),
    "kinase": dict(core="name CA and resi 186-215+241-320+354-440", view="whole",
                   moving={"αC": "resi 221-240", "A-loop": "resi 338-353", "pre-αC loop": "resi 216-219",
                           "Gly-rich loop": "resi 190-197"}, sticks="", labels={}, min_arrow=0.6),
    "cryptic": dict(core="name CA and resi 211-403", view="whole",
                    moving={"domain I": "resi 1-210", "effector region": "resi 40-62"}, sticks="",
                    labels={"I": "resi 1-210", "II": "resi 211-310", "III": "resi 311-403"}, min_arrow=1.0),
    "p38_apo": dict(core="name CA and resi 110-300", view="region:resi 25-40+50-56+100-112",
                    moving={"Tyr35": "resi 32 and not name N+C+O"}, sticks="resi 32+50+106",
                    labels={"Tyr35": "resi 32", "Lys53": "resi 50", "Met109": "resi 106"}, min_arrow=0.5),
    "1a9u": dict(core="polymer and name CA and (byres (polymer within 12 of (not polymer)))", view="pocket",
                 moving={"SB203580": "not polymer"}, sticks="", labels={"SB203580": "not polymer"}, min_arrow=0.5),
    "p38_gg5": dict(core="name CA and resi 110-300", view="whole", moving={"4-FPP": "not polymer"}, sticks="",
                    labels={"4-FPP": "not polymer"}, min_arrow=1.0, ligand_rep="spheres"),
    "p38_sb2_gg5": dict(core="name CA and resi 110-300", view="whole",
                        moving={"SB203580": "not polymer and resn SB2", "4-FPP": "not polymer and resn GG5"}, sticks="",
                        labels={"SB203580": "not polymer and resn SB2", "4-FPP": "not polymer and resn GG5"},
                        min_arrow=1.0, ligand_rep="spheres", colors={"SB203580": "el:slate"}),
}
for _t in ("rnp_8a3a_kyr", "rnp_8c3u_t9c", "rnp_8cjg_uv3"):
    CFG[_t] = dict(core="polymer and name CA and (byres (polymer within 12 of (not polymer)))", view="pocket",
                   moving={"ligand": "not polymer"}, sticks="", labels={"ligand": "not polymer"}, min_arrow=0.5,
                   by_atom=("ligand",))
#: Chignolin: the two hydrogen-bond distances that serve as its CVs, drawn as dashed lines in every inset instead of
#: displacement arrows (the hairpin's change is in these distances, not in a rigid shift of a group)
CFG["chignolin"]["cv_lines"] = {"Asp3 N-Gly7 O": ("resi 3 and name N", "resi 7 and name O"),
                                "Asp3 N-Thr8 O": ("resi 3 and name N", "resi 8 and name O")}
CFG["chignolin"]["min_arrow"] = 1e9
CFG["chignolin"]["xtal_in_first"] = True  # 1UAO (slate) drawn into the state-1 inset
#: Experimental structures overlaid on state 1 (``render_crystal``): PDB id, chain, colour. Chignolin's 1UAO is an NMR
#: ensemble (model 1 drawn); Src's 2SRC is the inactive crystal the model's basin reproduces and 1Y57 the active-like one.
XTAL = {"chignolin": [("1UAO", "A", "slate")], "kinase": [("2SRC", "A", "slate"), ("1Y57", "A", "xtal2")]}  # xtal2: dark ink
XTAL_DIR = LS / "structures" / "experimental"
#: Groups whose arrow follows the atom that moves most (rotations of a ring or a side chain), not the centroid.
for _t, _g in {"chignolin": ("Tyr2", "Trp9"), "p38_apo": ("Tyr35",), "1a9u": ("SB203580",)}.items():
    CFG[_t]["by_atom"] = _g
#: MAP2K1: the amine's hydrogen-bond partners in both poses (Ser194, Asn195 / Ser150, Asp152; model numbering).
CFG["mek1"]["sticks"] = "resi 115+117+159+160"
#: MAP2K1: the 3-aminocyclohexyl ring turns about its ether bond (a curved arrow with the angle), and its amine is carried
#: across the site towards Ser150/Asp152 (a straight arrow)
CFG["mek1"]["rotate"] = {"ring": "not polymer and name C19+C20+C21+C22+C23+C25"}
CFG["mek1"]["moving"] = {"amine": "not polymer and name N24"}
CFG["mek1"]["by_atom"] = ()
CFG["mek1"]["view"] = "region:(not polymer) or resi 115+117+159+160"
CFG["mek1"]["labels"].update({"Ser150": "resi 115", "Asp152": "resi 117", "Ser194": "resi 159", "Asn195": "resi 160"})


#: Runs N' Poses: the SuCOS reference bundle (training ligands with the residue frame they were aligned in).
TRAIN_FIT_MAX = 2.0  # A, C-alpha frame fit above which the training ligand is not overlaid
SUCOS_BUNDLE = Path(__file__).resolve().parents[2] / "cache/sucos_refs/{t}/boltz2.json"


def training_ligand(t: str, obj: str) -> dict | None:
    """The training ligand of the Runs N' Poses bundle that scores highest against the crystal pose (exact SuCOS,
    pocket-coverage weighted; ties by shape SuCOS), placed on ``obj``: its reference frame (C-alpha positions of the
    query residues it covers, ``frame_pairs``) superposed on the same residues of ``obj`` (Kabsch). Loaded as object
    ``train``; returns the id, its scores and the fit RMSD."""
    path = Path(str(SUCOS_BUNDLE).format(t=t))
    if not path.is_file():
        return None
    refs = json.loads(path.read_text())["references"]
    r = max(refs, key=lambda r: (r["rnp_scores"].get("sucos_shape_pocket_qcov", 0.0), r["rnp_scores"].get("sucos_shape", 0.0)))
    P, Q = [], []
    for (chain, resi), xyz in r["frame_pairs"]:
        m = rpi.cmd.get_model(f"{obj} and polymer and chain {chain} and resi {resi} and name CA")
        if m.atom:
            P.append(xyz)
            Q.append(m.atom[0].coord)
    if len(P) < 3:
        return None
    P, Q = np.array(P, float), np.array(Q, float)
    pc, qc = P.mean(0), Q.mean(0)
    U, _S, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(U @ Vt))
    R = U @ np.diag([1.0, 1.0, d]) @ Vt
    fit = float(np.sqrt((((P - pc) @ R + qc - Q) ** 2).sum(1).mean()))
    if fit > TRAIN_FIT_MAX:  # the training complex's frame does not superpose: no overlay
        print(f"  {t} training ligand {r['id']}: frame fit {fit:.2f} A > {TRAIN_FIT_MAX}, not drawn")
        return None
    X = (np.array(r["ligand_xyz"], float) - pc) @ R + qc
    pdb = LS / "structures" / f"{t}_training_ligand.pdb"
    with open(pdb, "w") as fh:
        for i, (x, el) in enumerate(zip(X, r["ligand_elements"]), 1):
            fh.write(f"HETATM{i:5d} {el + str(i):<4s} TRN T   1    {x[0]:8.3f}{x[1]:8.3f}{x[2]:8.3f}  1.00  0.00"
                     f"          {el:>2s}\n")
        fh.write("END\n")
    rpi.cmd.load(str(pdb), "train")
    return {"id": r["id"], "scores": r["rnp_scores"], "fit_rmsd_A": round(fit, 2), "n_frame": len(P)}


def clashes(obj: str, region: str) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Heavy-atom pairs of different, non-adjacent residues closer than CLASH_A within ``region`` of ``obj``."""
    m = rpi.cmd.get_model(f"{obj} and ({region}) and not hydro")
    X = np.array([a.coord for a in m.atom])
    if len(X) < 2:
        return []
    from scipy.spatial import cKDTree

    out = []
    for i, j in cKDTree(X).query_pairs(CLASH_A):
        a, b = m.atom[i], m.atom[j]
        same = (a.chain, a.resi) == (b.chain, b.resi)
        adjacent = a.chain == b.chain and a.resi.isdigit() and b.resi.isdigit() and abs(int(a.resi) - int(b.resi)) == 1 \
            and {a.name, b.name} & {"C", "N"}
        if not same and not adjacent:
            out.append((X[i], X[j], float(np.linalg.norm(X[i] - X[j]))))
    return out


def render_target(t: str) -> list[dict]:
    route = json.loads((LS / f"{t}_route.json").read_text())
    marks = {m["key"]: m for m in json.loads((LS / f"{t}_structures.json").read_text())["marks"]}
    cfg = CFG[t]
    rpi.reset()
    if "max_threads" in cfg:
        rpi.cmd.set("max_threads", int(cfg["max_threads"]))
    rpi.cmd.set_color("clash", [0.80, 0.16, 0.16])
    rpi.cmd.set_color("cvline", [0.18, 0.44, 0.62])
    keys = [k for k in route["order"] if marks.get(k, {}).get("cif")]
    obj = {k: f"m{j}" for j, k in enumerate(keys)}
    for j, k in enumerate(keys):
        rpi.load(marks[k]["cif"], f"m{j}")
        if j:
            rpi.fit(f"m{j} and ({cfg['core']})", f"m0 and ({cfg['core']})")
    # the training ligand first (loading an object resets the camera), then the view
    train = training_ligand(t, "m0") if t.startswith("rnp_") else None
    # the experimental structure superposed on state 1, drawn into its inset when ``xtal_in_first`` is set
    xtal_objs = []
    if cfg.get("xtal_in_first"):
        rpi.cmd.set_color("xtal2", [0.15, 0.20, 0.165])
        for pdb, chain, col in XTAL.get(t, []):
            rpi.cmd.load(str(XTAL_DIR / f"{pdb}.cif"), pdb)
            if rpi.cmd.count_states(pdb) > 1:
                rpi.cmd.create(f"{pdb}_1", pdb, 1, 1)
                rpi.cmd.delete(pdb)
                rpi.cmd.set_name(f"{pdb}_1", pdb)
            rpi.cmd.remove(f"{pdb} and (not polymer or not chain {chain} or hydro)")
            rpi.cmd.remove(f"{pdb} and not alt ''+A")
            rpi.cmd.alter(pdb, "alt=''")
            r = rpi.cmd.align(f"{pdb} and name CA", f"m0 and name CA and ({cfg['core']})", cycles=5)
            xtal_objs.append((pdb, col, round(float(r[0]), 2)))
            print(f"  {t} {pdb} on state 1: C-alpha fit {r[0]:.2f} A over {r[1]} atoms", flush=True)
    if train:
        rpi.cmd.set_color("trainc", [0.50, 0.58, 0.72])
        print(f"  {t} training ligand {train['id']}: frame fit {train['fit_rmsd_A']} A over {train['n_frame']} C-alpha")
    if cfg["view"] == "whole":
        rpi.cmd.orient("m0 and polymer")
        region = "all"
    elif cfg["view"] == "pocket":
        rpi.cmd.orient("m0 and not polymer")
        region = "(not polymer) or (byres (polymer within 8 of (not polymer)))"
        # every structure's ligand (they may sit far apart) and the training ligand
        ligs = " or ".join(f"(m{j} and not polymer)" for j in range(len(keys))) + (" or train" if train else "")
        rpi.cmd.zoom(ligs, 5.0)
    else:
        region = cfg["view"].split(":", 1)[1]
        rpi.cmd.orient(f"m0 and ({region})")
        rpi.cmd.zoom(f"(m0 or m{len(keys) - 1}) and ({region})", 2.0)
    view = rpi.cmd.get_view()
    size = tuple(cfg.get("inset_size", (900, 760)))
    done = []
    for j, k in enumerate(keys):
        o = obj[k]
        pk = route.get("prev", {}).get(k)
        prev = obj.get(pk) if pk else None
        for i in range(len(keys)):
            (rpi.cmd.enable if f"m{i}" in (o, prev) else rpi.cmd.disable)(f"m{i}")
        for pdb, _col, _r in xtal_objs:
            (rpi.cmd.enable if j == 0 else rpi.cmd.disable)(pdb)
        ins = rpi.Inset(f"path_{t}_{k}", size)
        for name, sel in cfg.get("rotate", {}).items():
            # a rigid rotation of a group (the MAP2K1 ring about its ether bond): a curved arrow around its centroid
            # from the previous position of its most displaced atom to the current one, labelled with the angle of
            # the best-fit (Kabsch) rotation between the two positions of the group
            if prev is None:
                continue
            m0 = {(a.resi, a.name): np.array(a.coord) for a in rpi.cmd.get_model(f"{prev} and ({sel})").atom}
            pairs = [(m0[(a.resi, a.name)], np.array(a.coord)) for a in rpi.cmd.get_model(f"{o} and ({sel})").atom
                     if (a.resi, a.name) in m0]
            if len(pairs) < 3:
                continue
            P0, P1 = np.array([p for p, _q in pairs]), np.array([q for _p, q in pairs])
            H = (P0 - P0.mean(0)).T @ (P1 - P1.mean(0))
            U, _S, Vt = np.linalg.svd(H)
            Rm = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
            ang = float(np.degrees(np.arccos(np.clip((np.trace(Rm) - 1) / 2, -1, 1))))
            if ang >= cfg.get("min_angle", 15.0):
                a0, a1 = max(pairs, key=lambda pq: np.linalg.norm(pq[1] - pq[0]))
                ins.arc(P1.mean(0), a0, a1, label=f"{ang:.0f}°")
        for name, sel in cfg["moving"].items():
            a1 = rpi.centroid(f"{o} and ({sel})")
            if prev is not None:
                a0 = rpi.centroid(f"{prev} and ({sel})")
                if name in cfg.get("by_atom", ()):
                    # a rotation barely moves the centroid: the arrow follows the atom of the group that moves most
                    m0 = rpi.cmd.get_model(f"{prev} and ({sel})")
                    m1 = rpi.cmd.get_model(f"{o} and ({sel})")
                    c0 = {(a.resi, a.name): np.array(a.coord) for a in m0.atom}
                    pairs = [(c0[(a.resi, a.name)], np.array(a.coord)) for a in m1.atom if (a.resi, a.name) in c0]
                    if pairs:
                        a0, a1 = max(pairs, key=lambda pq: np.linalg.norm(pq[1] - pq[0]))
                d = float(np.linalg.norm(a1 - a0))
                if d >= cfg["min_arrow"]:
                    scale = 1.0 if d >= 2.5 else round(2.5 / d)
                    ins.arrow(a0, a1, scale=scale, label=f"×{scale}" if scale > 1 else "")
            ins.anchor(name, a1)
        for name, sel in cfg["labels"].items():
            ins.anchor(f"lab:{name}", rpi.centroid(f"{o} and ({sel})"))
        cl = clashes(o, region if cfg["view"] != "whole" else "all")
        dist_objs = []
        for n, (p, q, dd) in enumerate(cl[:12]):
            nm = f"clash_{j}_{n}"
            rpi.cmd.pseudoatom(f"{nm}_a", pos=list(map(float, p)))
            rpi.cmd.pseudoatom(f"{nm}_b", pos=list(map(float, q)))
            rpi.cmd.distance(nm, f"{nm}_a", f"{nm}_b")
            rpi.cmd.hide("labels", nm)
            dist_objs.append(nm)
            ins.line(p, q)
        ins.notes = {"mark": k, "cif": marks[k]["cif"], "method": marks[k].get("method"), "ident": marks[k].get("ident"),
                     "clashes_A": [round(c[2], 2) for c in cl], "training_ligand": train}
        cv_objs = []
        for n, (name, (sa, sb)) in enumerate(cfg.get("cv_lines", {}).items()):
            nm = f"cv_{j}_{n}"
            rpi.cmd.distance(nm, f"{o} and ({sa})", f"{o} and ({sb})")
            rpi.cmd.hide("labels", nm)
            cv_objs.append(nm)
            pa, pb = rpi.xyz(f"{o} and ({sa})")[0], rpi.xyz(f"{o} and ({sb})")[0]
            ins.line(pa, pb)
            ins.notes.setdefault("cv_lines_A", {})[name] = round(float(np.linalg.norm(pa - pb)), 2)
        moving = " or ".join(f"({s})" for s in [*cfg["moving"].values(), *cfg.get("rotate", {}).values()])
        top = []
        if cfg["view"] == "whole":
            top.append((f"{o} and polymer", "cartoon", "sage"))
        else:
            top.append((f"{o} and polymer and ({region})", "cartoon", "sage"))
        if cfg.get("sticks"):
            top.append((f"{o} and ({cfg['sticks']}) and not name N+C+O", "sticks", "sage"))
        top.append((f"{o} and polymer and ({moving})", "cartoon", "gold"))
        lig_rep = "surface" if cfg.get("ligand_surface") else "sticks"
        top.append((f"{o} and not polymer", lig_rep, "el:slate" if lig_rep == "sticks" else "slate"))
        for name, sel in cfg["moving"].items():  # ligands that move: gold (or their own colour), spheres in a whole view
            top.append((f"{o} and not polymer and ({sel})", cfg.get("ligand_rep", "sticks"),
                        cfg.get("colors", {}).get(name, "el:gold")))
        ghost = [("train", "sticks", "trainc")] if train else []  # the training ligand SuCOS compares with
        if prev is not None:
            # the previous structure on the path in grey: the whole chain in a whole-molecule view, the moving parts
            # and the ligand in a close-up
            if cfg["view"] == "whole":
                ghost.append((f"{prev} and polymer", "cartoon", "ghost"))
            else:
                ghost.append((f"{prev} and polymer and ({moving})", "cartoon", "ghost"))
            ghost.append((f"{prev} and not polymer", "sticks", "ghost"))
            if cfg.get("sticks"):
                ghost.append((f"{prev} and ({cfg['sticks']}) and not name N+C+O", "sticks", "ghost"))
        rpi.cmd.create(f"srf_{o}", f"{o} and polymer")
        if j == 0:
            for pdb, col, _r in xtal_objs:
                top.append((f"{pdb} and polymer", "cartoon", col))
                if cfg.get("sticks"):
                    top.append((f"{pdb} and ({cfg['sticks']}) and not name N+C+O", "sticks", col))
            if xtal_objs:
                ins.notes["experimental_overlay"] = {pdb: {"colour": col, "ca_fit_rmsd_A": r} for pdb, col, r in xtal_objs}
        top += [(nm, "dashes", "clash") for nm in dist_objs]
        top += [(nm, "dashes", "cvline") for nm in cv_objs]
        png = rpi.render(ins.stem, view, size, halo=[f"srf_{o}"] if cfg["view"] == "whole" else [], top=top, ghost=ghost)
        rpi.cmd.delete(f"srf_{o}")
        for nm in dist_objs:
            rpi.cmd.delete(f"{nm}*")
        for nm in cv_objs:
            rpi.cmd.delete(f"{nm}*")
        done.append((ins, png))
    boxes = [st.crop_box(png, pad=24) for _ins, png in done]
    union = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    out = []
    for ins, png in done:
        ins.finish(view, png, box=union)
        out.append({"key": ins.notes["mark"], "stem": ins.stem, "prev": route.get("prev", {}).get(ins.notes["mark"])})
    return out


def offset_resi(sel: str, off: int) -> str:
    """``resi a-b+c-d`` selections shifted by ``off`` (model numbering to the crystal's)."""
    import re

    def shift(m):
        return "resi " + "+".join("-".join(str(int(v) + off) for v in part.split("-")) for part in m.group(1).split("+"))
    return re.sub(r"resi ([0-9+\-]+)", shift, sel)


def render_crystal(t: str) -> dict:
    """State 1 of ``t`` with the experimental structures of ``XTAL[t]`` superposed on its core: the model in sage with
    its moving groups gold, each crystal in its own colour (whole chain for a peptide, the moving regions for a kinase).
    Writes ``xtal_{t}.png`` / ``.json`` beside the path insets; the notes hold the C-alpha fit of each crystal."""
    from scripts.progress_report.experiment_figure import OFFSET

    route = json.loads((LS / f"{t}_route.json").read_text())
    marks = {m["key"]: m for m in json.loads((LS / f"{t}_structures.json").read_text())["marks"]}
    cfg = CFG[t]
    k = route["order"][0]
    rpi.reset()
    rpi.cmd.set_color("xtal2", [0.15, 0.20, 0.165])  # a dark ink: no method of the paper uses it
    rpi.load(marks[k]["cif"], "m0")
    off = OFFSET.get(t, 0)
    info = {}
    for pdb, chain, col in XTAL[t]:
        rpi.cmd.load(str(XTAL_DIR / f"{pdb}.cif"), pdb)
        if rpi.cmd.count_states(pdb) > 1:  # an NMR ensemble: its first model
            rpi.cmd.create(f"{pdb}_1", pdb, 1, 1)
            rpi.cmd.delete(pdb)
            rpi.cmd.set_name(f"{pdb}_1", pdb)
        rpi.cmd.remove(f"{pdb} and (not polymer or not chain {chain} or hydro)")
        rpi.cmd.remove(f"{pdb} and not alt ''+A")
        rpi.cmd.alter(pdb, "alt=''")
        r = rpi.cmd.align(f"{pdb} and name CA", f"m0 and name CA and ({cfg['core']})", cycles=5)
        info[pdb] = {"chain": chain, "colour": col, "ca_fit_rmsd_A": round(float(r[0]), 2), "n_ca_fit": int(r[1]),
                     "n_residues_aligned": int(r[6])}
        print(f"  {t} {pdb}: C-alpha fit {r[0]:.2f} A over {r[1]} atoms ({r[6]} residues aligned)", flush=True)
    rpi.cmd.orient("m0 and polymer")
    view = rpi.cmd.get_view()
    size = tuple(cfg.get("inset_size", (900, 760)))
    moving = " or ".join(f"({s})" for s in [*cfg["moving"].values(), *cfg.get("rotate", {}).values()])
    top = [("m0 and polymer", "cartoon", "sage")]
    if cfg.get("sticks"):
        top.append((f"m0 and ({cfg['sticks']}) and not name N+C+O", "sticks", "sage"))
    top.append((f"m0 and polymer and ({moving})", "cartoon", "gold"))
    if cfg.get("sticks"):
        top.append((f"m0 and ({cfg['sticks']}) and polymer and ({moving}) and not name N+C+O", "sticks", "gold"))
    for pdb, chain, col in XTAL[t]:
        region = f"{pdb} and polymer" if cfg["view"] == "whole" and t != "kinase" else \
            f"{pdb} and polymer and ({offset_resi(moving, off)})"
        top.append((region, "cartoon", col))
        if cfg.get("sticks"):
            top.append((f"{pdb} and ({offset_resi(cfg['sticks'], off)}) and not name N+C+O", "sticks", col))
    ins = rpi.Inset(f"xtal_{t}", size)
    for name, sel in cfg["labels"].items():
        ins.anchor(f"lab:{name}", rpi.centroid(f"m0 and ({sel})"))
    rpi.cmd.create("srf_m0", "m0 and polymer")
    png = rpi.render(ins.stem, view, size, halo=["srf_m0"], top=top)
    rpi.cmd.delete("srf_m0")
    ins.notes = {"mark": k, "cif": marks[k]["cif"], "crystals": info}
    ins.finish(view, png)
    return info


def main() -> None:
    import pymol
    from pymol import cmd

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="+", required=True)
    ap.add_argument("--crystal", action="store_true", help="render the state-1 overlays with the experimental structures (XTAL) instead of the path insets")
    a = ap.parse_args()
    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd = cmd
    for t in a.targets:
        if a.crystal:
            render_crystal(t)
            continue
        res = render_target(t)
        (LS / f"{t}_insets.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Renders of each case study's path between its states in the paper's inset style: the saddle where it is clear
(``landscape_saddles.consensus``: only MAP2K1-FZC basin 1 to 2), otherwise the intermediate that orders the events.

The structures are the representatives ``saddle_structures.py`` wrote along the lowest -ln p path (the draw nearest
the descriptor medians at each point), so a basin and its saddle are chosen the same way. Every frame of a case is
superposed on the case's rigid core and seen from one view, with the first frame as a grey ghost behind the others:
* chignolin: residues 1-4 (Ca); the cross-strand (Asp3 N-Thr8 O) and turn (Asp3 O-Gly7 N) hydrogen bonds dashed
  where under 3.5 A, Tyr2 and Trp9 as sticks, residues whose Ca moved more than 2 A from the first frame in gold;
* MAP2K1-FZC: the pocket (residues within 6 A of FZC in the first frame); FZC and the amine's four partners as sticks,
  the amine's hydrogen bonds (N24 to a partner under 3.5 A) dashed;
* EF-Tu: domains II-III (Ca); domain I, which swings, in gold;
* p38alpha without ligand: the N-lobe (model 40-100, Ca); Tyr35 (model 32) in gold over a grey copy of the closed
  rotamer, the catalytic Lys53 (model 50) in slate.
Writes ``outputs/analysis/landscape_saddles/renders/{target}_{k}.png`` and ``renders.json`` (frame labels, sources).

    PYTHONPATH=src:. python -m scripts.paper.render_saddles
"""
from __future__ import annotations

import json

import numpy as np

from scripts.paper.landscape_saddles import OUT as MECH
from scripts.progress_report import inset_style as st
from scripts.progress_report import render_paper_insets as rpi

OUT = MECH / "renders"
SIZE = (700, 640)
HB = 3.5
#: The frames of each case: (step from, step to, which point: 'start', 'end', 'saddle' or a path position s, label)
FRAMES = {
    "chignolin": [("b1", "frayed", "start", "folded"), ("b1", "frayed", 0.125, "turn H-bond broken"),
                  ("b1", "frayed", "end", "frayed minimum")],
    "mek1": [("b1", "b2", "start", "basin 1"), ("b1", "b2", "saddle", "‡"), ("b1", "b2", "end", "basin 2")],
    "cryptic": [("b1", "half", "start", "compact"), ("b1", "half", 0.375, "switch-I hairpin formed"),
                ("b1", "half", "end", "half-open"), ("half", "open", "end", "open")],
    # the gate's saddle holds a mixture of the two rotamers, not an intermediate, so only the two states are drawn
    "p38_apo": [("b1", "b2", "start", "closed (g+)"), ("b1", "b2", "end", "open (g−)")],
}
MEK_PARTNERS = {"Ser194": (159, "O"), "Asn195": (160, "OD1"), "Ser150": (115, "OG"), "Asp152": (117, "OD1+OD2")}


def point(doc: dict, a: str, b: str, which) -> dict:
    step = next(s for s in doc["steps"] if s["from"] == a and s["to"] == b)
    pts = step["points"]
    if which == "start":
        return pts[0]
    if which == "end":
        return pts[-1]
    if which == "saddle":
        return next(p for p in pts if p.get("saddle"))
    return min(pts, key=lambda p: abs(p["s"] - which))


def frames(t: str) -> list[dict]:
    doc = json.loads((MECH / f"{t}_mechanism.json").read_text())
    out = []
    for a, b, which, label in FRAMES[t]:
        p = point(doc, a, b, which)
        out.append({"label": label, "cif": p["rep"]["cif"], "s": p["s"], "f": p["f"], "step": f"{a}->{b}",
                    "ident": {k: v for k, v in p["rep"].items() if k != "cif"}})
    return out


def draw(t: str, F: list[dict]) -> None:
    cmd = rpi.cmd
    rpi.reset()
    objs = [f"o{k}" for k in range(len(F))]
    for o, f in zip(objs, F):
        rpi.load(f["cif"], o)
    if t == "chignolin":
        core = "resi 1-4 and name CA"
    elif t == "mek1":
        core = f"polymer and {rpi.pocket_resi('o0')} and name CA"
    elif t == "p38_apo":
        core = "resi 40-100 and name CA"  # the N-lobe without the glycine-rich loop (model = UniProt - 3)
    else:
        core = "resi 211-403 and name CA"
    for o in objs[1:]:
        rpi.fit(f"{o} and {core}", f"o0 and {core}")
    if t == "chignolin":
        cmd.orient("o0")
        rpi.in_plane(rpi.centroid("o0 and resi 1-3 and name CA"), rpi.centroid("o0 and resi 8-10 and name CA"))
        cmd.zoom(" or ".join(objs), 3)
    elif t == "mek1":
        cmd.orient("o0 and not polymer")
        rpi.in_plane(rpi.centroid("o0 and not polymer and name N24"), rpi.centroid(f"{objs[-1]} and not polymer and name N24"))
        part = "+".join(str(r) for r, _a in MEK_PARTNERS.values())
        cmd.zoom(f"(o0 or {objs[-1]}) and (not polymer or resi {part})", 3)
    elif t == "p38_apo":
        cmd.orient("o0 and resi 25-52")
        rpi.in_plane(rpi.centroid("o0 and resi 32 and name OH"), rpi.centroid(f"{objs[-1]} and resi 32 and name OH"))
        cmd.zoom(f"(o0 or {objs[-1]}) and resi 28-36+50", 5)
    else:
        cmd.orient("o0 and polymer")
        cmd.zoom(" or ".join(objs), 2)
    view = cmd.get_view()
    cmd.set("cartoon_transparency", 0.0)
    cmd.set("stick_radius", 0.28)
    cmd.set("dash_gap", 0.3)
    cmd.set("dash_radius", 0.09)
    OUT.mkdir(parents=True, exist_ok=True)
    for k, (o, f) in enumerate(zip(objs, F)):
        for other in objs:
            cmd.disable(other)
        cmd.enable(o)
        if k:
            cmd.enable("o0")
        halo, ghost, top, extra = [], [], [], []
        if t == "chignolin":
            cmd.create(f"srf{k}", o)
            halo = [f"srf{k}"]
            moved = [r for r in range(1, 11) if np.linalg.norm(rpi.centroid(f"{o} and resi {r} and name CA")
                                                                - rpi.centroid(f"o0 and resi {r} and name CA")) > 2.0]
            top = [(o, "cartoon", "sage")] + ([(f"{o} and resi " + "+".join(map(str, moved)), "cartoon", "gold")]
                                                if moved and k else [])
            top += [(f"{o} and resi 2+9 and not name N+C+O", "sticks", "slate")]
            for name, (r1, a1), (r2, a2) in (("cross", (3, "N"), (8, "O")), ("turn", (3, "O"), (7, "N"))):
                s1, s2 = f"{o} and resi {r1} and name {a1}", f"{o} and resi {r2} and name {a2}"
                if np.linalg.norm(rpi.centroid(s1) - rpi.centroid(s2)) < HB:
                    extra.append(rpi.hbond(f"hb_{name}{k}", s1, s2))
                    top += [(f"{o} and resi {r1}+{r2} and name N+O", "sticks", "sage")]
            if k:
                ghost = [("o0", "cartoon", "ghost")]
        elif t == "mek1":
            cmd.create(f"srf{k}", f"{o} and not polymer")
            halo = [f"srf{k}"]
            part = "+".join(str(r) for r, _a in MEK_PARTNERS.values())
            top = [(f"{o} and polymer and {rpi.pocket_resi('o0')}", "cartoon", "sage"),
                   (f"{o} and resi {part} and not name N+C+O", "sticks", "sage"),
                   (f"{o} and resi 159 and name C+O", "sticks", "sage"),
                   (f"{o} and not polymer", "sticks", "slate"),
                   (f"{o} and not polymer and name C19+C20+C21+C22+C23+C25+N24", "sticks", "gold")]
            n24 = f"{o} and not polymer and name N24"
            for name, (r, atoms) in MEK_PARTNERS.items():
                sel = f"{o} and resi {r} and name {atoms}"
                dmin = min(np.linalg.norm(rpi.centroid(n24) - np.array(a.coord)) for a in cmd.get_model(sel).atom)
                if dmin < HB:
                    best = min(cmd.get_model(sel).atom, key=lambda a: np.linalg.norm(rpi.centroid(n24) - np.array(a.coord)))
                    extra.append(rpi.hbond(f"hb_{name}{k}", n24, f"{o} and resi {r} and name {best.name}"))
            if k:
                ghost = [("o0 and not polymer", "sticks", "ghost")]
        elif t == "p38_apo":
            cmd.create(f"srf{k}", f"{o} and resi 15-115")
            halo = [f"srf{k}"]
            top = [(f"{o} and resi 15-115", "cartoon", "sage"), (f"{o} and resi 50 and not name N+C+O", "sticks", "slate"),
                   (f"{o} and resi 32 and not name N+C+O", "sticks", "gold")]
            if k:
                ghost = [("o0 and resi 32 and not name N+C+O", "sticks", "ghost")]
        else:
            cmd.create(f"srf{k}", f"{o} and polymer")
            halo = [f"srf{k}"]
            top = [(f"{o} and polymer", "cartoon", "sage"), (f"{o} and resi 1-210", "cartoon", "gold")]
            if k:
                ghost = [("o0 and polymer", "cartoon", "ghost")]
        png = rpi.render(f"saddle_{t}_{k}", view, SIZE, halo=halo, ghost=ghost, top=top, extra=extra)
        from PIL import Image

        Image.open(png).crop(st.crop_box(png, pad=6)).save(OUT / f"{t}_{k}.png")
        for e in extra:
            cmd.delete(e)
        print(f"{t} frame {k} ({f['label']}): {f['step']} s={f['s']:.2f} -ln p {f['f']:.2f}", flush=True)


def main() -> None:
    import pymol
    from pymol import cmd as _cmd

    pymol.finish_launching(["pymol", "-cq"])
    rpi.cmd = _cmd
    meta = {}
    for t in FRAMES:
        F = frames(t)
        draw(t, F)
        meta[t] = F
    (OUT / "renders.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

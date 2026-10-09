#!/usr/bin/env python
"""Render the ConforNet reference pairs and every basin against its nearest reference (PyMOL, ray-traced).

Reads ``outputs/analysis/confornet_accuracy/accuracy.json`` and writes, per target, into
``outputs/analysis/confornet_accuracy/images``:

``{t}_refs.png``      the two references superposed on Cα: state 1 (inward-facing) blue, state 2 (outward-facing)
                      red.
``{t}_b{k}.png``      the representative structure of basin k (coloured) superposed on Cα onto the reference it is
                      nearer to (grey, transparent), in the view of the references; residues whose Cα lies more than
                      ``DEV_A`` from the aligned reference Cα are dark grey.

All panels of a target share one view: the first reference's principal axes, turned so the bundle axis is vertical.

    pixi run python -m scripts.progress_report.render_confornet
"""
from __future__ import annotations

import json
from pathlib import Path

_REPO = Path(__file__).resolve().parents[2]
ACC = _REPO / "outputs/analysis/confornet_accuracy/accuracy.json"
IMG = _REPO / "outputs/analysis/confornet_accuracy/images"
REF_DIR = Path("/scratch/mh7373/tps-cofolding/third_party/confornets/assets/membrane/test_cases/{t}/reference/{p}_A.pdb")
STATE_COL = {1: "#3b6fb6", 2: "#d1495b"}
BASIN_COL = ["#2a9d8f", "#7b4fa0", "#8a9a1b", "#5d6d7e"]
#: Residues of a basin structure further than this from their aligned reference Cα are drawn dark.
DEV_A = 3.0


def rgb(hexcol: str) -> list[float]:
    return [int(hexcol[i:i + 2], 16) / 255 for i in (1, 3, 5)]


def main() -> None:
    import pymol
    from pymol import cmd

    pymol.finish_launching(["pymol", "-cq"])
    IMG.mkdir(parents=True, exist_ok=True)
    acc = json.loads(ACC.read_text())["targets"]
    for t, T in acc.items():
        cmd.reinitialize()
        cmd.bg_color("white")
        for k, v in (("ray_opaque_background", 1), ("antialias", 2), ("ray_shadows", 0), ("specular", 0.2),
                     ("cartoon_fancy_helices", 1), ("cartoon_transparency", 0.0)):
            cmd.set(k, v)
        for s, p in zip((1, 2), T["refs"]["pdb"]):
            cmd.load(str(REF_DIR).format(t=t, p=p), f"ref{s}")
            cmd.set_color(f"state{s}", rgb(STATE_COL[s]))
        cmd.super("ref2 and name CA", "ref1 and name CA", cycles=5)
        cmd.orient("ref1 and name CA")
        cmd.turn("z", 90)
        cmd.zoom("ref1 or ref2", 3, complete=1)
        view = cmd.get_view()
        cmd.hide("everything")
        for s in (1, 2):
            cmd.show("cartoon", f"ref{s} and polymer")
            cmd.color(f"state{s}", f"ref{s}")
        cmd.set_view(view)
        cmd.png(str(IMG / f"{t}_refs.png"), width=600, height=720, dpi=150, ray=1)
        print(f"{t}: refs", flush=True)
        for b in T["basins"]:
            k = b["k"]
            near = 1 if b["rep_cv"][0] <= b["rep_cv"][1] else 2
            name = f"b{k}"
            cmd.load(b["rep_cif"], name)
            cmd.super(f"{name} and name CA and polymer", f"ref{near} and name CA", cycles=5, object="aln")
            xyz = {(a.model, a.index): (a.resi, a.coord) for o in (name, f"ref{near}")
                   for a in cmd.get_model(f"{o} and name CA").atom}
            far = []
            for p, q in cmd.get_raw_alignment("aln"):
                (pm, pi), (qm, qi) = (p, q) if p[0] == name else (q, p)
                if (pm, pi) in xyz and (qm, qi) in xyz:
                    d = sum((u - v) ** 2 for u, v in zip(xyz[(pm, pi)][1], xyz[(qm, qi)][1])) ** 0.5
                    if d > DEV_A:
                        far.append(xyz[(pm, pi)][0])
            cmd.delete("aln")
            cmd.hide("everything")
            cmd.show("cartoon", f"ref{near} and polymer")
            cmd.color("grey60", f"ref{near}")
            cmd.set("cartoon_transparency", 0.72, f"ref{near}")
            cmd.show("cartoon", f"{name} and polymer")
            col = BASIN_COL[(k - 1) % 4]
            cmd.set_color(f"bc{k}", rgb(col))
            cmd.color(f"bc{k}", name)
            if far:
                cmd.color("grey20", f"{name} and resi {'+'.join(far)}")
            cmd.set_view(view)
            cmd.png(str(IMG / f"{t}_b{k}.png"), width=600, height=720, dpi=150, ray=1)
            cmd.set("cartoon_transparency", 0.0, f"ref{near}")
            cmd.delete(name)
            print(f"{t}: basin {k} on state {near}, {len(far)} residues beyond {DEV_A} Å", flush=True)


if __name__ == "__main__":
    main()

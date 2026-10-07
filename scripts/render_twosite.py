#!/usr/bin/env python
"""PyMOL images for the two-site study: where 4-FPP sits alone and with the ATP site blocked, against the crystal (2P5A).

    pixi run python scripts/render_twosite.py --alone <structures dir> --blocked <structures dir> --out outputs/analysis/twosite/images
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--alone", type=Path, required=True, help="structures dir of the ligand-alone cell")
    ap.add_argument("--blocked", type=Path, required=True, help="structures dir of the blocker cell")
    ap.add_argument("--crystal", type=Path, default=Path("cache/twosite/2P5A.cif"))
    ap.add_argument("--ligand", default="GG5")
    ap.add_argument("--blocker", default="SB2")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import pymol
    from PIL import Image
    from pymol import cmd

    pymol.finish_launching(["pymol", "-cq"])
    cmd.reinitialize()
    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("antialias", 2)
    cmd.set("ray_shadows", 0)
    args.out.mkdir(parents=True, exist_ok=True)
    cmd.load(str(sorted(args.alone.glob("r000_w*.cif"))[0]), "alone")
    cmd.load(str(sorted(args.blocked.glob("r000_w*.cif"))[0]), "blocked")
    cmd.load(str(args.crystal), "xtal")
    cmd.remove("xtal and (solvent or elem H)")
    cmd.super("blocked and name CA", "alone and name CA")
    cmd.super("xtal and name CA", "alone and name CA")
    L, B = args.ligand, args.blocker
    for name, rgb in (("c_alone", (0.16, 0.47, 0.84)), ("c_blocked", (0.92, 0.41, 0.20)), ("c_xtal", (0.10, 0.10, 0.10))):
        cmd.set_color(name, list(rgb))

    def save(tag: str) -> None:
        png = args.out / f"{tag}.png"
        cmd.png(str(png), width=900, height=680, dpi=150, ray=1)
        Image.open(png).convert("RGB").save(args.out / f"{tag}.jpg", quality=85)
        print("wrote", args.out / f"{tag}.jpg")

    # 1. overview: one protein, the ligand in both runs
    cmd.hide("everything")
    cmd.show("cartoon", "alone and polymer")
    cmd.color("grey80", "alone and polymer")
    cmd.show("spheres", f"alone and resn {L}")
    cmd.color("c_alone", f"alone and resn {L}")
    cmd.show("spheres", f"blocked and resn {L}")
    cmd.color("c_blocked", f"blocked and resn {L}")
    cmd.show("sticks", f"blocked and resn {B}")
    cmd.color("grey40", f"blocked and resn {B} and elem C")
    cmd.orient("alone and polymer")
    save("overview")

    # 2. each site: model pose against the crystal copy at that site
    for tag, obj, col in (("site1_atp", "alone", "c_alone"), ("site2_lipid", "blocked", "c_blocked")):
        cmd.hide("everything")
        sel = f"{obj} and resn {L}"
        cmd.show("cartoon", f"{obj} and polymer")
        cmd.set("cartoon_transparency", 0.6)
        cmd.color("grey80", f"{obj} and polymer")
        pocket = f"byres ({obj} and polymer within 4.5 of ({sel}))"
        cmd.show("sticks", f"({pocket}) and not name N+C+O")
        cmd.color("grey70", f"({pocket}) and elem C")
        cmd.show("sticks", sel)
        cmd.color(col, f"{sel} and elem C")
        cmd.show("sticks", f"xtal and resn {L} within 6 of ({sel})")
        cmd.color("c_xtal", f"xtal and resn {L} and elem C")
        cmd.set("stick_radius", 0.12, f"xtal and resn {L}")
        cmd.util.cnc(f"{sel} or (xtal and resn {L}) or ({pocket})")
        cmd.orient(sel)
        cmd.zoom(sel, 8)
        save(tag)
        cmd.set("cartoon_transparency", 0.0)


if __name__ == "__main__":
    main()

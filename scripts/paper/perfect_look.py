#!/usr/bin/env python
"""The look of ``perfect_viz`` on the paper's own structure renders (22 Nov 2026).

``perfect_viz/render_tps_ubiquitin.py`` draws the ubiquitin ribbons of the TPS schematic with soft shading, a thin ink
outline, smooth loops and a deeper green / gold / blue. The user: "Can you see how you can use this to improve ALL of
our protein structure viz?" Every structure panel of the paper is rendered through one style module
(``scripts/progress_report/inset_style.setup``, called by ``render_paper_insets.reset``), which sets a flat look
(``ambient 1``, ``direct 0``, no specular light). ``apply`` sets the lighting, the ribbon geometry and the palette of
``perfect_viz`` in its place, under the colour names the renderers already use, and ``install`` makes every reset do
so. Nothing else of a render changes: the same camera, layers, crop and annotations.

The demonstration draws two panels of the paper in both looks with one camera each:

* EF-Tu without nucleotide: the open state in colour over the grey domain I of the compact state;
* 8CJG, state 2: the pose over the grey pose of state 1 (the camera of Figure 14's panel).

    PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -P scripts/paper/perfect_look.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
OUT = REPO / "outputs/analysis/perfect_look_20261122"
#: lighting and ribbon geometry of perfect_viz; ``reflect`` and ``light_count`` are PyMOL's defaults, which that script
#: leaves alone and ``inset_style.setup`` switches off for its flat look
SETTINGS = {"ambient": 0.55, "direct": 0.45, "specular": 0.12, "reflect": 0.45, "light_count": 2, "ray_trace_gain": 0.08,
            "cartoon_fancy_helices": 1, "cartoon_smooth_loops": 1, "cartoon_discrete_colors": 1,
            "cartoon_loop_radius": 0.23, "cartoon_oval_length": 1.1, "cartoon_rect_length": 1.5}
#: the palette of perfect_viz under the colour names of the renderers
PALETTE = {"sage": "#779e7c", "gold": "#ddb53b", "slate": "#426595", "ghost": "#d5dcd7", "ghost_solid": "#c3ccc6"}


def apply(cmd) -> None:
    for k, v in SETTINGS.items():
        cmd.set(k, v)
    for name, col in PALETTE.items():
        cmd.set_color(name, [int(col[i:i + 2], 16) / 255 for i in (1, 3, 5)])


def install(st) -> None:
    """Every ``inset_style.setup`` (so every ``render_paper_insets.reset``) is followed by ``apply``."""
    if getattr(st.setup, "_perfect", False):
        return
    flat = st.setup

    def setup(cmd) -> None:
        flat(cmd)
        apply(cmd)

    setup._perfect = True
    setup._flat = flat
    st.setup = setup


def uninstall(st) -> None:
    if getattr(st.setup, "_perfect", False):
        st.setup = st.setup._flat


def eftu(rpi, cmd, stem: str) -> Path:
    ls = REPO / "outputs/analysis/landscape_states/structures"
    core, dom1, switch = "name CA and resi 211-403", "resi 1-210", "resi 45-61"
    rpi.reset()
    rpi.load(str(ls / "cryptic_S1.cif"), "m0")
    rpi.load(str(ls / "cryptic_S3.cif"), "cur")
    rpi.fit(f"cur and ({core})", f"m0 and ({core})")
    cmd.orient("m0 and polymer")
    rpi.in_plane(rpi.centroid(f"m0 and name CA and {dom1}"), rpi.centroid(f"cur and name CA and {dom1}"))
    cmd.zoom("(m0 or cur) and polymer", 2.0)
    view = cmd.get_view()
    size = (1000, 820)
    return rpi.render(stem, view, size, ghost=[(f"m0 and polymer and ({dom1})", "cartoon", "ghost")],
                      top=[("cur and polymer", "cartoon", "sage"), (f"cur and polymer and ({dom1})", "cartoon", "gold"),
                           (f"cur and polymer and ({switch})", "cartoon", "slate")])


def pose(rpi, cmd, stem: str) -> Path:
    doc = json.loads((REPO / "outputs/analysis/rnp_poses_20261122/pose_rnp_8cjg_uv3_S2.json").read_text())["notes"]
    base = REPO / "outputs/analysis/string_drag_20261113/figure_preview/fig_fonts_20261118/rnp_base/structures"
    rpi.reset()
    rpi.load(str(base / "rnp_8cjg_uv3_S1.cif"), "m0")
    rpi.load(doc["cif"], "cur")
    rpi.fit(f"cur and ({doc['frame']})", f"m0 and ({doc['frame']})")
    cmd.set_bond("stick_radius", 0.36, "(cur or m0) and not polymer")
    pocket = "cur and polymer and (byres (cur and polymer within 9 of (m0 and not polymer)))"
    return rpi.render(stem, doc["view"], tuple(doc["render_size"]), under=[(pocket, "cartoon", "sage")],
                      ghost=[("m0 and not polymer", "sticks", "ghost")],
                      top=[("cur and chain A and resi 224+531 and not name N+C+O", "sticks", "sage"), ("cur and not polymer", "sticks", "el:gold")],
                      under_alpha=0.35, ghost_alpha=0.9)


def main() -> None:
    import pymol
    from pymol import cmd
    from PIL import Image

    from scripts.progress_report import inset_style as st
    from scripts.progress_report import render_paper_insets as rpi

    OUT.mkdir(parents=True, exist_ok=True)
    pymol.finish_launching(["pymol", "-qc"])
    rpi.cmd, rpi.OUT, rpi.TMP = cmd, OUT, OUT / "layers"
    rpi.TMP.mkdir(exist_ok=True)
    done = {}
    for look in ("current", "perfect"):
        (install if look == "perfect" else uninstall)(st)
        for name, scene in (("eftu", eftu), ("pose", pose)):
            done[(look, name)] = scene(rpi, cmd, f"{name}_{look}")
            print(look, name, done[(look, name)], flush=True)
    uninstall(st)
    # one sheet: the paper's look over the perfect_viz look, each pair at one size
    rows = []
    for look in ("current", "perfect"):
        ims = []
        for name in ("eftu", "pose"):
            im = Image.open(done[(look, name)]).convert("RGBA")
            bg = Image.new("RGBA", im.size, "white")
            bg.alpha_composite(im)
            h = 620
            ims.append(bg.convert("RGB").resize((int(im.width * h / im.height), h)))
        row = Image.new("RGB", (sum(i.width for i in ims) + 30, ims[0].height), "white")
        x = 0
        for i in ims:
            row.paste(i, (x, 0))
            x += i.width + 30
        rows.append(row)
    sheet = Image.new("RGB", (rows[0].width, sum(r.height for r in rows) + 20), "white")
    sheet.paste(rows[0], (0, 0))
    sheet.paste(rows[1], (0, rows[0].height + 20))
    sheet.save(OUT / "current_over_perfect.png")
    print("wrote", OUT / "current_over_perfect.png")


if __name__ == "__main__":
    main()

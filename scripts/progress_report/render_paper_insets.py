#!/usr/bin/env python
"""Structure insets for the target-by-target figures of the paper, with the anchors their arrows point at.

Every inset is a flat illustration (``inset_style``): a sage cartoon with an ink outline over a pale translucent
surface, ligands in slate (a second ligand in gold), and whatever changed between basins in gold, drawn over a
grey ghost of basin 1 superposed on the part of the protein that does not move. For each inset this writes a
cropped transparent PNG and a JSON with the pixel positions the figure needs:

``anchors``  named points (a ligand, a ring, a domain centroid, a residue) for labels and pointers
``arrows``   from-to pairs in pixels, each a conformational change between basin 1 and this basin; where the
             motion is small its length is scaled (``scale`` is recorded, and the caption says so)
``marks``    dashed circles (an empty pocket)

    pixi run python -m scripts.progress_report.render_paper_insets [--targets mek1 cryptic ...]

Reads ``outputs/analysis/basin_structures/selection.json`` (basin representatives) and writes
``outputs/analysis/paper_insets/{inset}.png`` and ``.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report import inset_style as st  # noqa: E402

SEL = _REPO / "outputs/analysis/basin_structures/selection.json"
OUT = _REPO / "outputs/analysis/paper_insets"
TMP = OUT / "layers"
cmd = None  # pymol.cmd, set in main()
#: fes2d.load weights for the structures placed on the maps (--estimator / --normalization), set in main()
LOAD_KW: dict = {}


# ------------------------------------------------------------------------------------------ helpers
def load(cif: str, name: str) -> None:
    cmd.load(cif, name)
    cmd.remove(f"{name} and hydro")


def xyz(sel: str) -> np.ndarray:
    c = cmd.get_coords(sel)
    if c is None:
        raise ValueError(f"empty selection: {sel}")
    return np.asarray(c, dtype=float)


def centroid(sel: str) -> np.ndarray:
    return xyz(sel).mean(0)


def fit(mobile: str, target: str) -> float:
    """Superpose ``mobile`` (its object moves) on ``target`` by Cα, no outlier rejection."""
    return cmd.align(f"{mobile} and name CA", f"{target} and name CA", cycles=0)[0]


def pocket_resi(obj: str, cutoff: float = 6.0) -> str:
    """``resi a+b+...`` of the residues of ``obj`` within ``cutoff`` of its ligand(s)."""
    res = sorted({int(a.resi) for a in cmd.get_model(f"byres ({obj} and polymer within {cutoff} of ({obj} and not polymer))").atom})
    return "resi " + "+".join(map(str, res))


def in_plane(a: np.ndarray, b: np.ndarray, horizontal: bool = True) -> None:
    """Turn the camera so the vector a->b lies in the screen plane (and, optionally, runs left to right)."""
    m, _cam, _o = st.view_matrices(cmd.get_view())
    d = (np.asarray(b) - np.asarray(a)) @ m  # camera frame
    ang_y = np.degrees(np.arctan2(d[2], d[0]))
    cmd.turn("y", ang_y)
    if horizontal:
        m, _cam, _o = st.view_matrices(cmd.get_view())
        d = (np.asarray(b) - np.asarray(a)) @ m
        cmd.turn("z", -np.degrees(np.arctan2(d[1], d[0])))


def show_set(items: list[tuple[str, str, str]]) -> None:
    cmd.hide("everything")
    for sel, rep, col in items:
        cmd.show(rep, sel)
        if rep == "dashes":
            cmd.set("dash_color", col, sel)
        elif col.startswith("el:"):
            color_ligand(sel, col[3:])
        else:
            cmd.color(col, sel)


def hbond(name: str, a: str, b: str) -> str:
    """A distance object drawn as dashes, no label."""
    cmd.distance(name, a, b)
    cmd.hide("labels", name)
    cmd.set("dash_gap", 0.3, name)
    cmd.set("dash_radius", 0.07, name)
    return name


def render(stem: str, view, size: tuple[int, int], halo: list[str] = (), under: list[tuple] = (),
           ghost: list[tuple] = (), top: list[tuple] = (), extra: list[str] = (), halo_alpha: float = 0.85,
           under_alpha: float = 1.0, ghost_alpha: float = 0.75, halo_color: str = "halo",
           halo_ink: str = "halo_ink", section: list[str] = (), section_view=None,
           section_light: dict | None = None, section_alpha: float = 1.0, section_over: bool = False,
           section_ink: str | None = "outline_ink") -> Path:
    """Flat layers stacked bottom to top into ``{stem}_full.png``: halo surfaces (objects), a slab cross-section of
    surface objects (``section``, drawn with ``section_view``, whose two clipping planes cut the protein just in
    front of and behind the ligand), context reps under everything that matters (so a pocket's cartoon never
    hides its ligand), a grey ghost of basin 1, and the top reps. Items are (selection, representation, colour);
    representation ``dashes`` draws a distance object."""
    W, H = size
    TMP.mkdir(parents=True, exist_ok=True)
    layers = []
    top = list(top) + [(o, "dashes", "gold_dark") for o in extra]
    sec = ("section", [(o, "surface", "pocket") for o in section], section_ink, section_alpha,
           section_view if section_view is not None else view)
    order = [("halo", [(o, "surface", halo_color) for o in halo], halo_ink, halo_alpha, view)]
    order += [("under", list(under), "outline_ink", under_alpha, view), sec] if section_over else \
             [sec, ("under", list(under), "outline_ink", under_alpha, view)]
    order += [("ghost", list(ghost), "ghost_ink", ghost_alpha, view), ("top", top, "outline_ink", 1.0, view)]
    for tag, items, ink, alpha, v in order:
        if not items:
            continue
        show_set(items)
        saved = {}
        if tag == "section" and section_light:
            for k, val in section_light.items():
                saved[k] = cmd.get(k)
                cmd.set(k, val)
        if ink is None:
            cmd.set("ray_trace_mode", 0)
        else:
            cmd.set("ray_trace_color", ink)
        cmd.set_view(v)
        png = TMP / f"{stem}_{tag}.png"
        cmd.png(str(png), width=W, height=H, ray=1)
        cmd.set("ray_trace_mode", 1)
        for k, val in saved.items():
            cmd.set(k, val)
        layers.append((png, alpha))
    out = OUT / f"{stem}_full.png"
    st.stack(layers, out)
    return out


#: Model residue number + offset = UniProt number (checked on the pocket residues: MEK1 Glu109/Met111 are the
#: hinge Glu144/Met146; p38α Lys50/Met106/Tyr32 are Lys53/Met109/Tyr35).
#: How a pocket close-up is drawn: "ribbon" (side view, mouth up: the surrounding ribbon over an opaque flat
#: surface silhouette, the ligand in front), "open" (the residues in front of the ligand removed, so the camera looks into
#: the softly shaded cavity), "glass" (translucent pocket surface over the side chains), "groove" (opaque surface
#: seen from the pocket's mouth), "cut" (near wall clipped) or "section" (flat slab cross-section).
POCKET_STYLE = "ribbon"
UNIPROT_OFFSET = {"mek1": 35, "1a9u": 3, "p38": 3}
ELEMENT_COL = {"N": "#33478f", "O": "#c0604d", "S": "#c9a227", "Cl": "#5f9a5c", "F": "#7fb46b"}


def color_ligand(sel: str, carbon: str) -> None:
    """Ligand sticks: carbons in ``carbon``, heteroatoms in muted element colours."""
    cmd.color(carbon, sel)
    for el, col in ELEMENT_COL.items():
        cmd.set_color(f"el_{el}", st.rgb(col))
        cmd.color(f"el_{el}", f"({sel}) and elem {el}")


def lining(obj: str, lig_sel: str, cutoff: float = 4.0) -> list[tuple[int, str, float]]:
    """(resi, resn, min distance) of the residues of ``obj`` with an atom within ``cutoff`` of the ligand, nearest first."""
    lig = xyz(lig_sel)
    out = []
    for resi in sorted({int(a.resi) for a in cmd.get_model(f"byres ({obj} and polymer within {cutoff} of ({lig_sel}))").atom}):
        r = xyz(f"{obj} and polymer and resi {resi}")
        d = float(np.min(np.linalg.norm(r[:, None, :] - lig[None, :, :], axis=2)))
        out.append((resi, cmd.get_model(f"{obj} and resi {resi} and name CA").atom[0].resn, d))
    return sorted(out, key=lambda x: x[2])


def three(resn: str) -> str:
    return resn[0] + resn[1:].lower()


def cutaway(view, center: np.ndarray, front: float = 1.0, depth: float = 28.0) -> list:
    """The same view with its front clipping plane ``front`` Å in front of ``center``: the near wall of a pocket
    is cut away so the viewer looks into it (the cut faces render in ``ray_interior_color``)."""
    v = list(view)
    m, cam, origin = st.view_matrices(v)
    d = -((np.asarray(center) - origin) @ m + cam)[2]
    v[15], v[16] = d - front, d + depth
    return v


def pocket_surface(name: str, obj: str, lig_sel: str, radius: float = 9.0) -> str:
    """A surface object of the residues of ``obj`` near the ligand: the pocket walls."""
    cmd.create(name, f"byres ({obj} and polymer within {radius} of ({lig_sel}))")
    return name


def look_into(site: np.ndarray, body: np.ndarray, flat: tuple[np.ndarray, np.ndarray] | None = None) -> None:
    """Turn the camera so it looks from outside the protein into the pocket at ``site`` (``body`` = protein
    centroid), then spin about the view axis so ``flat`` (a vector a->b) runs left to right."""
    m, _c, _o = st.view_matrices(cmd.get_view())
    v = (np.asarray(site) - np.asarray(body)) @ m
    cmd.turn("y", -np.degrees(np.arctan2(v[0], v[2])))
    m, _c, _o = st.view_matrices(cmd.get_view())
    v = (np.asarray(site) - np.asarray(body)) @ m
    cmd.turn("x", np.degrees(np.arctan2(v[1], v[2])))
    if flat is not None:
        m, _c, _o = st.view_matrices(cmd.get_view())
        d = (np.asarray(flat[1]) - np.asarray(flat[0])) @ m
        cmd.turn("z", -np.degrees(np.arctan2(d[1], d[0])))


def best_view(keep: np.ndarray, body: np.ndarray, flat=None) -> None:
    """From the current view, the small turn (about y, then x) that shows ``keep`` (ligand atoms) widest and
    nearest the viewer relative to the protein centre ``body``."""
    v0 = cmd.get_view()
    best = (-1e9, v0)
    for ay in range(-90, 91, 15):
        for ax in range(-60, 61, 15):
            cmd.set_view(v0)
            cmd.turn("y", ay)
            cmd.turn("x", ax)
            m, c, o = st.view_matrices(cmd.get_view())
            k = (keep - o) @ m + c
            b = (np.asarray(body) - o) @ m + c
            score = np.ptp(k[:, 0]) * max(np.ptp(k[:, 1]), 1.0) + 4.0 * (k[:, 2].mean() - b[2])
            if score > best[0]:
                best = (score, cmd.get_view())
    cmd.set_view(best[1])


def mouth_up(site: np.ndarray, body: np.ndarray, keep: np.ndarray) -> None:
    """Side view of a pocket: the vector from the protein's centre to the pocket points up the screen, in the
    screen plane, and the camera spins about that vector to spread the ligand (``keep``) widest left to right."""
    def cam(p):
        m, c, o = st.view_matrices(cmd.get_view())
        return (np.asarray(p) - o) @ m + c
    v = cam(site) - cam(body)
    cmd.turn("z", np.degrees(np.arctan2(v[0], v[1])))  # xy projection of v to +y
    v = cam(site) - cam(body)
    cmd.turn("x", -np.degrees(np.arctan2(v[2], v[1])))  # v into the screen plane
    best, start = (-1.0, 0), 0
    for ang in range(0, 360, 10):
        cmd.turn("y", 10 if ang else 0)
        k = cam(keep)
        if np.ptp(k[:, 0]) > best[0]:
            best = (np.ptp(k[:, 0]), ang)
    cmd.turn("y", 10)
    cmd.turn("y", best[1])


def pocket_inset(ins: "Inset", obj: str, lig_sel: str, *, keep: np.ndarray, offset: int, flat=None,
                 ghost: list[tuple] = (), top: list[tuple] = (), extra: list[str] = (), label_also: list[int] = (),
                 n_labels: int = 6, zoom: float = 7.0, highlight: dict[int, str] | None = None,
                 lining_sel: str | None = None, slab_margin: float = 1.0, style: str | None = None,
                 orient=None, zoom_sel: str | None = None, frame_radius: float = 10.0) -> None:
    """A pocket in slab section. The camera looks in from the pocket's mouth; the protein's surface is cut by two
    planes ``slab_margin`` Å in front of the nearest and behind the farthest of ``keep`` (the ligand atoms), so
    the cut faces (``cut_face``) outline the cavity around the ligand in cross-section, over a faint silhouette
    of the whole protein. Lining side chains, ghost and ligand are drawn unclipped on top; lining residues are
    labelled in UniProt numbering (model + ``offset``)."""
    body = centroid(f"{obj} and polymer and name CA")
    site = np.asarray(keep).mean(0)
    cmd.orient(lig_sel)
    style = style or POCKET_STYLE
    if orient is not None:
        orient()
    elif style == "ribbon":
        cmd.orient(f"{obj} and polymer")
        best_view(np.asarray(keep), body)
        zoom = zoom + 1.5
    else:
        look_into(site, body, flat)
    cmd.zoom(zoom_sel or lig_sel, zoom)
    view = list(cmd.get_view())
    m, cam, origin = st.view_matrices(view)
    dist = -(((np.asarray(keep) - origin) @ m) + cam)[:, 2]
    open_view = list(view)
    open_view[15], open_view[16] = float(dist.min() - 60.0), float(dist.max() + 60.0)
    slab = list(view)
    slab[15], slab[16] = float(dist.min() - slab_margin), float(dist.max() + slab_margin)
    srf = f"sil_{ins.stem}"
    cmd.create(srf, f"{obj} and polymer")
    pkt = pocket_surface(f"pkt_{ins.stem}", obj, lining_sel or lig_sel, radius=14.0)
    lin = lining(obj, lining_sel or lig_sel, 4.2)
    lin_resi = [r for r, _n, _d in lin]
    hl = highlight or {}
    shown_resi = list(dict.fromkeys([r for r, _n, _d in lin[:n_labels]] + list(label_also)))
    under = [(f"{obj} and resi {'+'.join(map(str, shown_resi))} and not name N+C+O", "sticks", "sage")]
    under += [(f"{obj} and resi {r} and not name N+C+O", "sticks", col) for r, col in hl.items()]
    soft = {"ambient": 0.68, "direct": 0.38, "specular": 0.0, "reflect": 0.0, "ambient_occlusion_mode": 1,
            "ambient_occlusion_scale": 12.0, "ambient_occlusion_smooth": 10, "surface_quality": 2}
    if style == "ribbon":  # flat ribbon of the surroundings over the softly shaded opaque surface; ligand in front
        frame = f"byres ({obj} and polymer within {frame_radius} of ({lining_sel or lig_sel}))"
        cmd.set_color("pocket", st.rgb(st.BACKDROP))
        png = render(ins.stem, open_view, ins.size, section=[srf], section_view=open_view, section_light=soft,
                     section_ink=None, under=[(frame, "cartoon", "sage")] + under, ghost=list(ghost), top=list(top),
                     extra=list(extra))
        cmd.set_color("pocket", st.rgb(st.POCKET))
    elif style == "section":
        png = render(ins.stem, open_view, ins.size, halo=[srf], halo_alpha=0.55, section=[pkt], section_view=slab,
                     under=under, ghost=list(ghost), top=list(top), extra=list(extra))
    elif style == "cut":  # look down into the cavity: near wall clipped, soft matte shading
        cut = list(view)
        cut[15], cut[16] = float(dist.min() - 2.0), float(dist.max() + 40.0)
        png = render(ins.stem, open_view, ins.size, halo=[srf], halo_alpha=0.45, section=[pkt], section_view=cut,
                     section_light=soft, section_ink=None, under=under, ghost=list(ghost), top=list(top),
                     extra=list(extra))
    elif style == "open":  # residues in front of the ligand removed: look into the shaded cavity, no cut faces
        cmd.delete(pkt)
        lig_depth = float(np.median(dist))
        lig_xy = ((np.asarray(keep) - origin) @ m + cam)[:, :2].mean(0)
        drop = []
        for a in cmd.get_model(f"byres ({obj} and polymer within 12 of ({lining_sel or lig_sel})) and name CA").atom:
            rc = centroid(f"{obj} and polymer and resi {a.resi}")
            c = (rc - origin) @ m + cam
            if -c[2] < lig_depth - 1.5 and np.linalg.norm(c[:2] - lig_xy) < 13.0:
                drop.append(a.resi)
        keep_sel = f"byres ({obj} and polymer within 12 of ({lining_sel or lig_sel}))"
        if drop:
            keep_sel += f" and not resi {'+'.join(drop)}"
        cmd.create(f"pkt_{ins.stem}", keep_sel)
        pkt = f"pkt_{ins.stem}"
        cmd.set_color("pocket", st.rgb(st.POCKET_TINT))
        under = [(f"({u[0]}) and not resi {'+'.join(drop)}" if drop else u[0], u[1], u[2]) for u in under]
        png = render(ins.stem, open_view, ins.size, halo=[srf], halo_alpha=0.35, section=[pkt], section_view=open_view,
                     section_light=soft, section_ink=None, under=under, ghost=list(ghost), top=list(top),
                     extra=list(extra))
        cmd.set_color("pocket", st.rgb(st.POCKET))
        ins.notes["front_residues_removed"] = [int(r) + offset for r in drop]
    elif style == "groove":  # the pocket surface seen from its mouth, opaque and softly shaded; ligand on top
        cmd.delete(pkt)
        pkt = pocket_surface(f"pkt_{ins.stem}", obj, lining_sel or lig_sel, radius=10.0)
        cmd.set_color("pocket", st.rgb(st.POCKET_TINT))
        png = render(ins.stem, open_view, ins.size, section=[pkt], section_view=open_view, section_light=soft,
                     section_ink=None, under=under, ghost=list(ghost), top=list(top), extra=list(extra))
        cmd.set_color("pocket", st.rgb(st.POCKET))
    else:  # glass: a soft translucent pocket surface over the side chains, ligand on top
        cmd.delete(pkt)
        pkt = pocket_surface(f"pkt_{ins.stem}", obj, lining_sel or lig_sel, radius=8.0)
        cmd.set_color("pocket", st.rgb(st.POCKET_TINT))
        png = render(ins.stem, open_view, ins.size, halo=[srf], halo_alpha=0.35, section=[pkt], section_view=open_view,
                     section_light=soft, section_ink=None, section_alpha=0.62, section_over=True, under=under,
                     ghost=list(ghost), top=list(top), extra=list(extra))
        cmd.set_color("pocket", st.rgb(st.POCKET))
    W, H = ins.size
    shown = []
    removed = set(ins.notes.get("front_residues_removed", []))
    for r, n, d in lin[:n_labels] + [(r, None, 0.0) for r in label_also]:
        if r in shown or (r + offset) in removed:
            continue
        shown.append(r)
        resn = n or cmd.get_model(f"{obj} and resi {r} and name CA").atom[0].resn
        side = f"{obj} and resi {r} and not name N+C+O+CA" if resn != "GLY" else f"{obj} and resi {r} and name CA"
        ins.anchor(f"res:{three(resn)}{r + offset}", centroid(side))
    ins.notes.setdefault("lining", [f"{three(n)}{r + offset} {d:.1f}" for r, n, d in lin])
    ins.finish(open_view, png)


def face_camera(point: np.ndarray, about: np.ndarray) -> None:
    """Spin the camera about the screen x axis so ``point`` sits in front of ``about`` (toward the viewer)."""
    best = (-1e9, 0)
    for ang in range(0, 360, 15):
        cmd.turn("x", 15 if ang else 0)
        m, _c, _o = st.view_matrices(cmd.get_view())
        z = ((np.asarray(point) - np.asarray(about)) @ m)[2]
        if z > best[0]:
            best = (z, ang)
    cmd.turn("x", 15)  # back to the start (24 x 15 = 360)
    cmd.turn("x", best[1])


class Inset:
    """Collects anchors and arrows for one inset, projects them, crops the image, writes PNG + JSON."""

    def __init__(self, stem: str, size: tuple[int, int] = (900, 760)):
        self.stem, self.size = stem, size
        self.anchors: dict[str, np.ndarray] = {}
        self.arrows: list[dict] = []
        self.marks: list[dict] = []
        self.arcs: list[dict] = []
        self.notes: dict = {}

    def anchor(self, name: str, p) -> None:
        self.anchors[name] = np.asarray(p, dtype=float)

    def arrow(self, a, b, *, scale: float = 1.0, rad: float = 0.0, kind: str = "change", label: str = "",
              both: bool = False) -> None:
        a, b = np.asarray(a, float), np.asarray(b, float)
        self.arrows.append({"a": a, "b": a + scale * (b - a), "scale": scale, "rad": rad, "kind": kind,
                            "label": label, "both": both, "length_A": float(np.linalg.norm(b - a))})

    def arc(self, center, a, b, label: str = "") -> None:
        """A rotation about an axis through ``center`` (seen end-on), from point ``a`` to point ``b``."""
        self.arcs.append({"c": np.asarray(center, float), "a": np.asarray(a, float), "b": np.asarray(b, float),
                          "label": label})

    def mark(self, p, radius_A: float, label: str = "") -> None:
        self.marks.append({"p": np.asarray(p, float), "r": radius_A, "label": label})

    def finish(self, view, full_png: Path, box: tuple[int, int, int, int] | None = None) -> None:
        W, H = self.size
        l, t, r, b = box if box is not None else st.crop_box(full_png, pad=16)
        # keep arrows and marks inside the crop
        pts = [st.project(a["a"], view, W, H)[0] for a in self.arrows] + [st.project(a["b"], view, W, H)[0] for a in self.arrows]
        pts += [st.project(m["p"], view, W, H)[0] for m in self.marks]
        for x, y in pts:
            l, t, r, b = min(l, int(x) - 30), min(t, int(y) - 30), max(r, int(x) + 30), max(b, int(y) + 30)
        l, t, r, b = int(max(0, l)), int(max(0, t)), int(min(W, r)), int(min(H, b))
        from PIL import Image

        Image.open(full_png).crop((l, t, r, b)).save(OUT / f"{self.stem}.png")
        px_per_A = H / (2.0 * abs(st.view_matrices(view)[1][2]) * np.tan(np.radians(st.FOV / 2)))

        def pj(p):
            x, y = st.project(p, view, W, H)[0]
            return [float(x - l), float(y - t)]

        doc = {"png": f"{self.stem}.png", "size": [r - l, b - t], "px_per_A": float(px_per_A),
               "anchors": {k: pj(v) for k, v in self.anchors.items()},
               "arrows": [{**{k: v for k, v in a.items() if k not in ("a", "b")}, "from": pj(a["a"]), "to": pj(a["b"])}
                          for a in self.arrows],
               "marks": [{"at": pj(m["p"]), "r_px": float(m["r"] * px_per_A), "label": m["label"]} for m in self.marks],
               "arcs": [{"center": pj(a["c"]), "from": pj(a["a"]), "to": pj(a["b"]), "label": a["label"]} for a in self.arcs],
               "notes": self.notes}
        (OUT / f"{self.stem}.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(f"  {self.stem}: {r - l}x{b - t}px, {len(self.arrows)} arrows, anchors {sorted(self.anchors)}", flush=True)


def reset() -> None:
    cmd.reinitialize()
    st.setup(cmd)


def rep_cif(S: dict, t: str, k: int) -> str:
    from scripts.progress_report.confornet_accuracy import relocate

    return relocate(S[t]["basins"][k - 1]["rep"]["cif"])


# ------------------------------------------------------------------------------------------ targets
def chignolin(S: dict) -> None:
    """Folded hairpin (basin 1) and an unfolded hairpin from OPES MetaD, superposed on residues 1-4."""
    import glob

    import gemmi

    reset()
    load(rep_cif(S, "chignolin", 1), "fold")
    # the most unfolded intact structure among the last OPES MetaD checkpoints
    best = None
    for d in sorted(glob.glob(str(_REPO / "outputs/ablation_5x11_af3/chignolin/opes_metad/checkpoints/step_0000000*/structures")))[-6:]:
        for cif in sorted(glob.glob(d + "/r*_w*.cif")):
            ch = gemmi.read_structure(cif)[0][0]
            res = {r.seqid.num: r for r in ch}
            try:
                n3, o7, o8 = res[3]["N"][0].pos, res[7]["O"][0].pos, res[8]["O"][0].pos
            except (KeyError, IndexError):
                continue
            ca = [res[i]["CA"][0].pos for i in sorted(res)]
            if max(ca[i].dist(ca[i + 1]) for i in range(len(ca) - 1)) > 4.3:
                continue
            d1, d2 = n3.dist(o7), n3.dist(o8)
            if best is None or d1 + d2 > best[0]:
                best = (d1 + d2, cif, d1, d2)
    load(best[1], "unf")
    fit("unf and resi 1-4", "fold and resi 1-4")
    cmd.orient("fold")
    in_plane(centroid("fold and resi 1-3 and name CA"), centroid("fold and resi 8-10 and name CA"))
    cmd.zoom("fold or unf", 3)
    view = cmd.get_view()
    cmd.set("cartoon_transparency", 0.0)
    cmd.set("cartoon_loop_radius", 0.45)
    cmd.set("stick_radius", 0.3)
    cmd.create("srf_f", "fold")
    cmd.distance("hb", "fold and resi 3 and name N", "fold and resi 8 and name O")
    cmd.hide("labels", "hb")
    cmd.set("dash_color", "gold_dark", "hb")
    cmd.set("dash_gap", 0.35)
    cmd.set("dash_radius", 0.1)
    # folded
    ins = Inset("chignolin_folded", (700, 640))
    cmd.disable("unf")
    png = render(ins.stem, view, ins.size, halo=["srf_f"],
                 top=[("fold", "cartoon", "sage"), ("fold and resi 2+9 and not name N+C+O", "sticks", "slate")], extra=["hb"])
    ins.anchor("hbond", (centroid("fold and resi 3 and name N") + centroid("fold and resi 8 and name O")) / 2)
    ins.anchor("Tyr2", centroid("fold and resi 2 and not name N+C+O+CA"))
    ins.anchor("Trp9", centroid("fold and resi 9 and not name N+C+O+CA"))
    ins.notes = {"hbond_A": float(np.linalg.norm(centroid("fold and resi 3 and name N") - centroid("fold and resi 8 and name O")))}
    ins.finish(view, png)
    # unfolded, over a ghost of the folded hairpin
    cmd.enable("unf")
    cmd.delete("hb")
    cmd.create("srf_u", "unf")
    ins = Inset("chignolin_unfolded", (700, 640))
    png = render(ins.stem, view, ins.size, halo=["srf_u"], ghost=[("fold", "cartoon", "ghost")],
                 top=[("unf", "cartoon", "sage"), ("unf and resi 7-10", "cartoon", "gold"),
                      ("unf and resi 2+9 and not name N+C+O", "sticks", "slate")])
    ins.arrow(centroid("fold and resi 8-10 and name CA"), centroid("unf and resi 8-10 and name CA"), rad=-0.3,
              label="strand 2 peels off")
    ins.notes = {"cif": best[1], "d_N3_O7": best[2], "d_N3_O8": best[3]}
    ins.finish(view, png)


def mek1(S: dict) -> None:
    """Whole kinase with FZC (basin 1), and the pocket of basin 2 over a ghost of the basin-1 pose: ring flip."""
    reset()
    load(rep_cif(S, "mek1", 1), "p1")
    load(rep_cif(S, "mek1", 2), "p2")
    pocket = pocket_resi("p1")
    fit(f"p2 and polymer and {pocket}", f"p1 and polymer and {pocket}")
    # per-atom displacement of the ligand between the two poses (same atom order in both files)
    la, lb = xyz("p1 and not polymer"), xyz("p2 and not polymer")
    disp = np.linalg.norm(la - lb, axis=1)
    names = [at.name for at in cmd.get_model("p1 and not polymer").atom]
    moved = [n for n, d in zip(names, disp) if d > 1.0]
    k = int(np.argmax(disp))
    # whole protein, basin 1
    cmd.orient("p1 and polymer")
    view = cmd.get_view()
    cmd.create("srf_p1", "p1 and polymer")
    cmd.create("lig_a", "p1 and not polymer")
    cmd.set("surface_mode", 1, "lig_a")
    cmd.disable("p2")
    ins = Inset("mek1_whole", (900, 760))
    png = render(ins.stem, view, ins.size, halo=["srf_p1"], top=[("p1 and polymer", "cartoon", "sage"), ("lig_a", "surface", "slate")])
    ins.anchor("ligand", centroid("lig_a"))
    ins.finish(view, png)
    # pocket cutaway: basin 2 pose over the basin-1 pose, with the amine's hydrogen-bond partners in each
    cmd.enable("p2")
    group_a = la[[names.index(n) for n in moved]].mean(0) if moved else la[k]
    group_b = lb[[names.index(n) for n in moved]].mean(0) if moved else lb[k]
    sel_moved = "+".join(moved) if moved else "none"
    cmd.set("stick_radius", 0.3)
    h1 = hbond("hb1", f"p1 and not polymer and name {names[k]}", "p1 and ((resi 159 and name O) or (resi 160 and name OD1))")
    h2 = hbond("hb2", f"p2 and not polymer and name {names[k]}", "p2 and ((resi 115 and name OG) or (resi 117 and name OD1))")
    ins = Inset("mek1_flip", (900, 760))
    ins.anchor("group_b1", group_a)
    ins.anchor("group_b2", group_b)
    ins.arrow(la[k], lb[k], rad=0.45, label="amine swings")
    ins.notes = {"moved_atoms": moved, "max_disp_A": float(disp.max()), "max_atom": names[k],
                 "ligand_rmsd_A": float(np.sqrt((disp ** 2).mean())), "uniprot_offset": UNIPROT_OFFSET["mek1"],
                 "partners_b1": "Ser159 O, Asn160 OD1 (Ser194, Asn195 UniProt)",
                 "partners_b2": "Ser115 OG, Asp117 OD1 (Ser150, Asp152 UniProt)"}
    pocket_inset(ins, "p2", "p2 and not polymer", keep=np.vstack([la, lb]), offset=UNIPROT_OFFSET["mek1"],
                 flat=(la[k], lb[k]), lining_sel="(p2 and not polymer)",
                 ghost=[("p1 and not polymer", "sticks", "ghost"), (h1, "dashes", "ghost_ink")],
                 top=[("p2 and not polymer", "sticks", "el:slate"), (f"p2 and not polymer and name {sel_moved}", "sticks", "el:gold")],
                 extra=[h2], label_also=[159, 115, 111], n_labels=0, zoom=4.5)

    # the terminal ring seen down its O18-C19 ether bond: it rotates about that bond between the basins
    def tors(o):
        a = [centroid(f"{o} and not polymer and name {n}") for n in ("C17", "O18", "C19", "C20")]
        b0, b1, b2 = a[0] - a[1], a[2] - a[1], a[3] - a[2]
        b1n = b1 / np.linalg.norm(b1)
        v, w = b0 - (b0 @ b1n) * b1n, b2 - (b2 @ b1n) * b1n
        return float(np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w)))

    t1, t2 = tors("p1"), tors("p2")
    o18, c19 = centroid("p1 and not polymer and name O18"), centroid("p1 and not polymer and name C19")
    ring = "name C19+C20+C21+C22+C23+C25+N24"
    ring_a, ring_b = centroid(f"p1 and not polymer and {ring}"), centroid(f"p2 and not polymer and {ring}")
    n_a, n_b = centroid("p1 and not polymer and name N24"), centroid("p2 and not polymer and name N24")

    def side_view():
        """The amine's sweep left to right in the screen plane, the O18-C19 bond turned into the plane too."""
        cmd.orient("p1 and not polymer")
        in_plane(n_a, n_b)
        m, _c, _o = st.view_matrices(cmd.get_view())
        bnd = (c19 - o18) @ m
        cmd.turn("x", -np.degrees(np.arctan2(bnd[2], bnd[1])))

    ins = Inset("mek1_ring", (900, 760))
    axis = (c19 - o18) / np.linalg.norm(c19 - o18)
    ins.arrow(o18 - 1.2 * axis, c19 + 2.6 * axis, kind="axis", label="")
    ins.arrow(n_a, n_b, rad=-0.5, label=f"{abs(t2 - t1):.0f}°")
    ins.anchor("ring_b1", ring_a)
    ins.anchor("ring_b2", ring_b)
    ins.anchor("ether", o18)
    ins.notes = {"torsion_C17_O18_C19_C20": {"basin1": t1, "basin2": t2}, "uniprot_offset": UNIPROT_OFFSET["mek1"]}
    pocket_inset(ins, "p2", "p2 and not polymer", keep=np.vstack([la, lb]), offset=UNIPROT_OFFSET["mek1"],
                 lining_sel="(p2 and not polymer)", orient=side_view,
                 zoom_sel=f"(p1 and not polymer and ({ring} or name O18)) or (p2 and not polymer and {ring}) or "
                          "(p2 and resi 159+115 and not name N+C+O+CA)", zoom=1.6, frame_radius=6.0,
                 ghost=[("p1 and not polymer", "sticks", "ghost"), (h1, "dashes", "ghost_ink")],
                 top=[("p2 and not polymer", "sticks", "el:slate"), (f"p2 and not polymer and name {sel_moved}", "sticks", "el:gold")],
                 extra=[h2], label_also=[159, 160, 115, 117], n_labels=0)

    # FZC alone in each basin, same view (superposed on the pocket): the terminal ring in gold, the O18-C19 bond
    # as the rotation axis, the amine's partners as faint sticks with their hydrogen bonds
    side_view()
    end = f"{ring} or name O18+C17+C16+C26"
    cmd.zoom(f"((p1 or p2) and not polymer and ({end})) or (p1 and resi 159+160 and not name N+C+O+CA) or "
             "(p2 and resi 115+117 and not name N+C+O+CA)", 1.0)
    view = cmd.get_view()
    cmd.set("stick_radius", 0.3)
    torsion = {1: t1, 2: t2}
    partners = {1: ("p1", "resi 159+160", h1), 2: ("p2", "resi 115+117", h2)}
    done = []
    for k in (1, 2):
        o, res, hb = partners[k]
        ins = Inset(f"mek1_lig_b{k}", (900, 760))
        ins.arrow(o18 - 1.0 * axis, c19 + 3.2 * axis, kind="spin" if k == 2 else "axis",
                  label=f"{abs(t2 - t1):.0f}°" if k == 2 else "")
        ring_k = centroid(f"{o} and not polymer and {ring}")
        ins.anchor("ring", ring_k)
        ins.anchor("amine", centroid(f"{o} and not polymer and name N24"))
        ins.anchor("indazole", centroid(f"{o} and not polymer and name C15+C16+C17+C26+C27+N29+N30+C31+C32"))
        for r, nm in ((159, "Ser194"), (160, "Asn195"), (115, "Ser150"), (117, "Asp152")):
            if f"{r}" in res:
                ins.anchor(f"res:{nm}", centroid(f"{o} and resi {r} and not name N+C+O+CA"))
        ins.notes = {"torsion_C17_O18_C19_C20": torsion[k], "uniprot_offset": UNIPROT_OFFSET["mek1"]}
        ghost = [] if k == 1 else [(f"p1 and not polymer and {ring}", "sticks", "ghost")]
        for j in ("p1", "p2"):
            (cmd.enable if j == o or (k == 2 and j == "p1") else cmd.disable)(j)
        png = render(ins.stem, view, ins.size,
                     under=[(f"{o} and {res} and not name N+C+O", "sticks", "sage")], under_alpha=0.75,
                     ghost=ghost,
                     top=[(f"{o} and not polymer", "sticks", "el:slate"), (f"{o} and not polymer and {ring}", "sticks", "el:gold")],
                     extra=[hb])
        done.append((ins, png))
    # one crop for both, so the pair lines up
    boxes = [st.crop_box(png, pad=24) for _ins, png in done]
    union = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    for ins, png in done:
        ins.finish(view, png, box=union)
    cmd.enable("p1")
    cmd.enable("p2")


def p38_sb203580(S: dict) -> None:
    """1a9u: whole p38α with SB203580, and the spread of the pose over the basin's saved structures."""
    reset()
    B = S["1a9u"]["basins"][0]
    load(rep_cif(S, "1a9u", 1), "p1")
    pocket = pocket_resi("p1")
    members = [m for m in B["members"] if m["id"] != B["rep"]["id"]][:10]
    names = []
    for i, m in enumerate(members):
        load(m["cif"], f"m{i}")
        fit(f"m{i} and polymer and {pocket}", f"p1 and polymer and {pocket}")
        names.append(f"m{i}")
    cmd.orient("p1 and polymer")
    view = cmd.get_view()
    cmd.create("srf_p1", "p1 and polymer")
    cmd.create("lig_a", "p1 and not polymer")
    cmd.set("surface_mode", 1, "lig_a")
    for n in names:
        cmd.disable(n)
    ins = Inset("1a9u_whole", (900, 760))
    png = render(ins.stem, view, ins.size, halo=["srf_p1"], top=[("p1 and polymer", "cartoon", "sage"), ("lig_a", "surface", "slate")])
    ins.anchor("ligand", centroid("lig_a"))
    ins.finish(view, png)
    # spread: per-atom spread of the ligand over members
    L = np.stack([xyz(f"{n} and not polymer") for n in names] + [xyz("p1 and not polymer")])
    k = int(np.argmax(np.linalg.norm(L.std(0), axis=1)))
    # principal direction of atom k over the members
    pk = L[:, k, :]
    u = np.linalg.svd(pk - pk.mean(0))[2][0]
    proj = (pk - pk.mean(0)) @ u
    lo, hi = pk.mean(0) + proj.min() * u, pk.mean(0) + proj.max() * u
    for n in names:
        cmd.enable(n)
    ins = Inset("1a9u_spread", (900, 760))
    ins.arrow(lo, hi, both=True, label="pose spread")
    ins.notes = {"n_poses": len(names) + 1, "spread_atom_range_A": float(proj.max() - proj.min()),
                 "rms_spread_A": float(np.sqrt((L.std(0) ** 2).sum(1).mean())), "uniprot_offset": UNIPROT_OFFSET["1a9u"]}
    cmd.set("stick_radius", 0.3)
    pocket_inset(ins, "p1", "p1 and not polymer", keep=L.reshape(-1, 3), offset=UNIPROT_OFFSET["1a9u"], flat=(lo, hi),
                 ghost=[(f"{n} and not polymer", "sticks", "ghost") for n in names],
                 top=[("p1 and not polymer", "sticks", "el:slate")], label_also=[50, 106, 103],
                 n_labels=0, zoom=4.5)


def src(S: dict) -> None:
    """Inactive Src (basin 1) with αC and the activation segment marked, and basin 2 over a ghost of basin 1."""
    reset()
    load(rep_cif(S, "kinase", 1), "p1")
    load(rep_cif(S, "kinase", 2), "p2")
    core = "resi 186-220+241-320+354-440"  # the state-RMSD alignment set: the kinase core without αC and A-loop
    fit(f"p2 and {core}", f"p1 and {core}")
    segs = {"SH2 loop": "124-140", "SH2 βD": "151-156", "A-loop tip": "333-341"}
    disp = {k: float(np.linalg.norm(xyz(f"p2 and name CA and resi {v}").mean(0) - xyz(f"p1 and name CA and resi {v}").mean(0)))
            for k, v in segs.items()}
    cmd.orient("p1 and polymer")
    view = cmd.get_view()
    cmd.create("srf_p1", "p1 and polymer")
    cmd.create("srf_p2", "p2 and polymer")
    cmd.disable("p2")
    ins = Inset("src_inactive", (900, 760))
    png = render(ins.stem, view, ins.size, halo=["srf_p1"],
                 top=[("p1 and polymer", "cartoon", "sage"), ("p1 and resi 221-240", "cartoon", "slate"),
                      ("p1 and resi 321-353", "cartoon", "gold")])
    ins.anchor("aC", centroid("p1 and name CA and resi 221-240"))
    ins.anchor("Aloop", centroid("p1 and name CA and resi 321-353"))
    ins.anchor("SH2", centroid("p1 and name CA and resi 124-156"))
    ins.finish(view, png)
    cmd.enable("p2")
    ins = Inset("src_basin2", (900, 760))
    moved = "resi 98-100+113+124-140+148+151-156+333-334+336-341"
    png = render(ins.stem, view, ins.size, halo=["srf_p2"], ghost=[(f"p1 and {moved}", "cartoon", "ghost")],
                 top=[("p2 and polymer", "cartoon", "sage"), (f"p2 and {moved}", "cartoon", "gold")])
    for k, v in segs.items():
        a, b = xyz(f"p1 and name CA and resi {v}").mean(0), xyz(f"p2 and name CA and resi {v}").mean(0)
        if np.linalg.norm(b - a) > 1.0:
            ins.arrow(a, b, scale=4.0, label=k)
    ins.anchor("aC", centroid("p2 and name CA and resi 221-240"))
    ins.anchor("Aloop", centroid("p2 and name CA and resi 333-341"))
    ins.anchor("SH2", centroid("p2 and name CA and resi 124-156"))
    ins.notes = {"segment_shift_A": disp}
    ins.finish(view, png)


def eftu(S: dict) -> None:
    """The three EF-Tu basins superposed on domains II+III: domain I (gold) swings away from them."""
    reset()
    for k in (1, 2, 3):
        load(rep_cif(S, "cryptic", k), f"e{k}")
    dom1, dom23 = "resi 1-210", "resi 211-403"
    for k in (2, 3):
        fit(f"e{k} and {dom23}", f"e1 and {dom23}")
    c1 = {k: centroid(f"e{k} and name CA and {dom1}") for k in (1, 2, 3)}
    cmd.orient("e1 and polymer")
    in_plane(c1[1], c1[3])
    cmd.zoom("e1 or e3", 2)
    view = cmd.get_view()
    for k in (1, 2, 3):
        cmd.create(f"srf{k}", f"e{k} and polymer")
    shifts = {}
    for k in (1, 2, 3):
        for j in (1, 2, 3):
            (cmd.enable if j == k or j == 1 else cmd.disable)(f"e{j}")
        ins = Inset(f"eftu_b{k}", (900, 760))
        ghost = [] if k == 1 else [(f"e1 and {dom1}", "cartoon", "ghost")]
        png = render(ins.stem, view, ins.size, halo=[f"srf{k}"], ghost=ghost,
                     top=[(f"e{k} and {dom23}", "cartoon", "sage"), (f"e{k} and {dom1}", "cartoon", "gold"),
                          (f"e{k} and resi 45-61", "cartoon", "slate")])
        ins.anchor("domI", c1[k])
        ins.anchor("domII", centroid(f"e{k} and name CA and resi 211-300"))
        ins.anchor("domIII", centroid(f"e{k} and name CA and resi 301-403"))
        ins.anchor("effector", centroid(f"e{k} and name CA and resi 45-61"))
        if k > 1:
            ins.arrow(c1[1], c1[k], rad=-0.25, label="domain I swing")
            shifts[k] = float(np.linalg.norm(c1[k] - c1[1]))
        ins.notes = {"domI_centroid_shift_A": shifts.get(k, 0.0)}
        ins.finish(view, png)


def _p38_pair(S: dict, t: str, ligs: dict[str, str]) -> None:
    """Two basins of a p38α two-site system, whole protein, the ligand(s) as blobs; arrows follow each ligand."""
    reset()
    load(rep_cif(S, t, 1), "p1")
    load(rep_cif(S, t, 2), "p2")
    fit("p2 and polymer and resi 1-350", "p1 and polymer and resi 1-350")
    atp = centroid("p1 and name CA and resi 50+106")
    lip = centroid("p1 and name CA and resi 194+243")
    cmd.orient("p1 and polymer")
    in_plane(atp, lip)
    cmd.zoom("p1 and polymer", 2)
    view = cmd.get_view()
    for o in ("p1", "p2"):
        cmd.create(f"srf_{o}", f"{o} and polymer")
        for resn in ligs:
            cmd.create(f"{o}_{resn}", f"{o} and not polymer and resn {resn}")
            cmd.set("surface_mode", 1, f"{o}_{resn}")
    where = {}
    for o in ("p1", "p2"):
        for resn in ligs:
            c = centroid(f"{o}_{resn}")
            where[f"{o}_{resn}"] = "ATP site" if np.linalg.norm(c - atp) < np.linalg.norm(c - lip) else "lipid pocket"
    for k, o in ((1, "p1"), (2, "p2")):
        cmd.disable("p2" if o == "p1" else "p1")
        cmd.enable(o)
        ins = Inset(f"{t}_b{k}", (900, 760))
        ghost = [] if k == 1 else [(f"p1_{r}", "surface", "ghost") for r in ligs] + [("p1 and resi 28-33", "cartoon", "ghost")]
        top = [(f"{o} and polymer", "cartoon", "sage")]
        if k == 2 and t == "p38_gg5":
            top.append(("p2 and resi 28-33", "cartoon", "gold"))
        top += [(f"{o}_{r}", "surface", col) for r, col in ligs.items()]
        png = render(ins.stem, view, ins.size, halo=[f"srf_{o}"], ghost=ghost, top=top)
        for r in ligs:
            ins.anchor(f"{r}", centroid(f"{o}_{r}"))
        ins.anchor("atp_site", atp)
        ins.anchor("lipid_pocket", lip)
        ins.anchor("Trp194", centroid(f"{o} and resi 194 and not name N+C+O+CA"))
        ins.anchor("gly_loop", centroid(f"{o} and name CA and resi 28-33"))
        if k == 1 and t == "p38_gg5":
            ins.mark(centroid("p2_GG5"), 5.0, "lipid pocket (empty)")
        if k == 2:
            for r in ligs:
                ins.arrow(centroid(f"p1_{r}"), centroid(f"p2_{r}"), rad=-0.35 if r == "GG5" else 0.35,
                          label=r, kind="relocation")
            if t == "p38_gg5":
                ins.arrow(centroid("p1 and name CA and resi 28-33"), centroid("p2 and name CA and resi 28-33"),
                          scale=2.0, label="Gly-rich loop")
        ins.notes = {"where": where}
        ins.finish(view, png)


def p38_two_site(S: dict) -> None:
    _p38_pair(S, "p38_gg5", {"GG5": "slate"})
    _p38_pair(S, "p38_sb2_gg5", {"GG5": "slate", "SB2": "gold"})
    # the lipid pocket of the C-lobe holding 4-FPP (basin 2 of the 4-FPP system), in slab section
    reset()
    load(rep_cif(S, "p38_gg5", 2), "p2")
    cmd.set("stick_radius", 0.3)
    ins = Inset("p38_gg5_lipid", (900, 760))
    lig = "p2 and not polymer and resn GG5"
    ins.notes = {"uniprot_offset": UNIPROT_OFFSET["p38"]}
    pocket_inset(ins, "p2", lig, keep=xyz(lig), offset=UNIPROT_OFFSET["p38"],
                 top=[(lig, "sticks", "el:slate")], label_also=[194], n_labels=2, zoom=5.0)


def p38_apo(S: dict) -> None:
    """Ligand-free p38α: the ATP site in its two shapes, in slab section. SB203580 from the 1a9u basin, superposed
    on the site, marks where a ligand sits; Tyr35 (model Tyr32) swings between the shapes."""
    reset()
    load(rep_cif(S, "p38_apo", 1), "p1")
    load(rep_cif(S, "p38_apo", 2), "p2")
    load(rep_cif(S, "1a9u", 1), "ref")
    site = "resi 28-36+48-50+70+81-83+101-110+165-170"
    fit(f"p2 and polymer and {site}", f"p1 and polymer and {site}")
    fit(f"ref and polymer and {site}", f"p1 and polymer and {site}")
    oh = {k: centroid(f"{o} and resi 32 and name OH") for k, o in ((1, "p1"), (2, "p2"))}
    ring = {k: centroid(f"{o} and resi 32 and name CG+CD1+CD2+CE1+CE2+CZ") for k, o in ((1, "p1"), (2, "p2"))}
    lig = xyz("ref and not polymer")
    lig_c = lig.mean(0)
    notes = {"Tyr32_OH_shift_A": float(np.linalg.norm(oh[2] - oh[1])),
             "ring_to_SB203580_centroid_A": {k: float(np.linalg.norm(ring[k] - lig_c)) for k in (1, 2)},
             "ring_min_to_SB203580_atom_A": {k: float(np.min(np.linalg.norm(lig - ring[k], axis=1))) for k in (1, 2)},
             "OH_to_Lys50_NZ_A": {k: float(np.linalg.norm(oh[k] - centroid(f"{o} and resi 50 and name NZ")))
                                  for k, o in ((1, "p1"), (2, "p2"))},
             "uniprot_offset": UNIPROT_OFFSET["p38"]}
    keep = np.vstack([lig, xyz("p1 and resi 32 and not name N+C+O"), xyz("p2 and resi 32 and not name N+C+O")])
    cmd.disable("ref")
    cmd.set("stick_radius", 0.3)
    for k, o in ((1, "p1"), (2, "p2")):
        for j in ("p1", "p2"):
            (cmd.enable if j == o else cmd.disable)(j)
        cmd.enable("ref")
        ins = Inset(f"p38_apo_b{k}", (900, 760))
        ghost = [("ref and not polymer", "sticks", "ghost")]
        if k == 2:
            ghost.append(("p1 and resi 32 and not name N+C+O", "sticks", "ghost"))
            ins.arrow(oh[1], oh[2], rad=0.4, label="Tyr35 swings")
        ins.anchor("Tyr32", centroid(f"{o} and resi 32 and not name N+C+O+CA"))
        ins.anchor("ligand_site", lig_c)
        ins.notes = dict(notes)
        pocket_inset(ins, o, "ref and not polymer", keep=keep, offset=UNIPROT_OFFSET["p38"], flat=(oh[1], oh[2]),
                     ghost=ghost, top=[(f"{o} and resi 32 and not name N+C+O", "sticks", "gold")],
                     label_also=[32, 50, 106], n_labels=0, zoom=4.5, lining_sel="ref and not polymer")
    print("  apo notes:", notes, flush=True)


def structures_on_map(S: dict, t: str) -> list[dict]:
    """Every saved structure of every cell of ``t`` with its position on the basin map (map CVs) and method."""
    from scripts.progress_report import fes2d
    from scripts.progress_report.basin_structures import ARCHIVE_ROOTS, BREAK_FRAC, _ca_index, chain_breaks, dumped_structures

    T = S[t]
    out = []
    for m in ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore"):
        best = None
        for root in (_REPO / "outputs/ablation_5x11_af3", Path(ARCHIVE_ROOTS[0])):
            try:
                got = fes2d.load(root / t / m, t, m, **LOAD_KW)
            except Exception:  # noqa: BLE001
                got = None
            if got is not None and (best is None or got["round"] > best["round"]):
                got["dir"] = root / t / m
                best = got
        if best is None:
            continue
        key = {(int(a), int(r), int(w)): i for i, (a, r, w) in enumerate(zip(best["step"], best["rep"], best["walker"])) if a % 250 == 0}
        for npz in dumped_structures(best["dir"]):
            z = np.load(npz)
            torn = chain_breaks(z["coords"], *_ca_index(npz)) > BREAK_FRAC
            for row, (a, r, w) in enumerate(zip(z["mc_step"], z["replica_idx"], z["walker_idx"])):
                i = key.get((int(a), int(r), int(w)))
                if i is None or torn[row]:
                    continue
                out.append({"cif": str(npz.parent / f"r{int(r):03d}_w{int(w):03d}.cif"), "cv": [float(v) for v in best["cv"][i]],
                            "method": m, "step": int(a)})
    return out


def src_tour(S: dict) -> None:
    """A walk across the Src surface drawn in the paper (OPES MetaD on the basin map): the tip of the pointed upper
    tongue (A), the minimum (B), the bottom of the lower lobe (C), each the saved structure nearest that point of
    the map. Each is superposed on the kinase core over a ghost of B; arrows follow the centroids of αC and of the
    two halves of the activation loop, four times their displacement."""
    T = S["kinase"]
    B = json.loads((_REPO / "outputs/analysis/basin_fes" / "kinase.json").read_text())
    f = np.array([[np.nan if v is None else v for v in r] for r in B["cells"][TOUR_METHOD]["f_hi"]])  # [iy][ix]
    nh = f.shape[0]
    xc = np.linspace(T["x"][0], T["x"][1], nh + 1)
    yc = np.linspace(T["y"][0], T["y"][1], nh + 1)
    xc, yc = 0.5 * (xc[1:] + xc[:-1]), 0.5 * (yc[1:] + yc[:-1])
    jj, ii = np.nonzero(np.isfinite(f) & (f <= TOUR_FMAX))
    up, dn = int(np.argmax(yc[jj])), int(np.argmin(yc[jj]))
    jm, im = np.unravel_index(np.nanargmin(f), f.shape)
    stops = {"A": (xc[ii[up]], yc[jj[up]]), "B": (xc[im], yc[jm]), "C": (xc[ii[dn]], yc[jj[dn]])}
    cand = structures_on_map(S, "kinase")
    scale = np.array([T["x"][1] - T["x"][0], T["y"][1] - T["y"][0]])
    pick = {}
    for k, pt in stops.items():
        d = [np.linalg.norm((np.array(c["cv"]) - np.array(pt)) / scale) for c in cand]
        pick[k] = cand[int(np.argmin(d))]
        print(f"  stop {k}: map point {np.round(10 * np.array(pt), 2)} A -> {pick[k]['method']} "
              f"{np.round(10 * np.array(pick[k]['cv']), 2)} A", flush=True)
    reset()
    core = "resi 186-220+241-320+354-440"
    for k in "ABC":
        load(pick[k]["cif"], f"s{k}")
    for k in "AC":
        fit(f"s{k} and {core}", f"sB and {core}")
    segs = {"αC": "221-240", "A-loop (N)": "321-337", "A-loop (C)": "338-353"}
    region = "resi 210-245+318-356"
    cmd.orient(f"sB and {region} and polymer")
    shift = {k: {n: float(np.linalg.norm(centroid(f"s{k} and name CA and resi {r}") - centroid(f"sB and name CA and resi {r}")))
                 for n, r in segs.items()} for k in "AC"}
    big = max(("A", "C"), key=lambda k: shift[k]["A-loop (C)"] + shift[k]["αC"])
    in_plane(centroid("sB and name CA and resi 221-224"), centroid("sB and name CA and resi 237-240"))
    cmd.zoom(f"sB and {region} and polymer", 1.5)
    view = cmd.get_view()
    for k in "ABC":
        cmd.create(f"srf{k}", f"s{k} and polymer and resi 180-452")
    notes = {"method": TOUR_METHOD, "fmax": TOUR_FMAX, "shift_A": shift,
             "stops": {k: {"map_point_A": [10 * float(v) for v in stops[k]], "cv_A": [10 * v for v in pick[k]["cv"]],
                           "method": pick[k]["method"], "cif": pick[k]["cif"]} for k in "ABC"}}
    for k in "ABC":
        for j in "ABC":
            (cmd.enable if j == k or j == "B" else cmd.disable)(f"s{j}")
        ins = Inset(f"src_tour_{k}", (820, 760))
        ghost = [] if k == "B" else [("sB and resi 221-240+321-353", "cartoon", "ghost")]
        top = [(f"s{k} and polymer and resi 180-452", "cartoon", "sage"), (f"s{k} and resi 221-240", "cartoon", "slate"),
               (f"s{k} and resi 321-353", "cartoon", "gold"),
               (f"s{k} and resi 324+335 and not name N+C+O", "sticks", "gold_dark")]
        if k != "B":
            ghost.append(("sB and resi 324+335 and not name N+C+O", "sticks", "ghost"))
        png = render(ins.stem, view, ins.size, halo=[f"srf{k}"], ghost=ghost, top=top)
        ins.anchor("Phe405", centroid(f"s{k} and resi 324 and not name N+C+O+CA"))
        ins.anchor("Tyr416", centroid(f"s{k} and resi 335 and not name N+C+O+CA"))
        ins.anchor("preaC", centroid(f"s{k} and name CA and resi 216-219"))
        ins.anchor("aC", centroid(f"s{k} and name CA and resi 221-240"))
        ins.anchor("Aloop", centroid(f"s{k} and name CA and resi 321-353"))
        if k != "B":
            for n, r in segs.items():
                a0, a1 = centroid(f"sB and name CA and resi {r}"), centroid(f"s{k} and name CA and resi {r}")
                if np.linalg.norm(a1 - a0) > 0.5:
                    ins.arrow(a0, a1, scale=4.0, label=n)
        ins.notes = notes
        ins.finish(view, png)
    print("  tour shifts (A):", json.dumps(shift), flush=True)


#: The surface the Src tour walks on, and the highest free energy (kBT) a stop may sit at.
TOUR_METHOD = "opes_metad"
TOUR_FMAX = 9.0

# ------------------------------------------------------------------------------------------ ConforNet transporters
#: The six transporters of the ConforNet ladder; their references are Cα-only caches in query numbering
#: (row i = query residue i), state 1 inward-facing (IF) and state 2 outward-facing (OF).
CN_TARGETS = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
CN_NATIVE = _REPO / "cache/bm_targets/confornets"
#: Names of the static core and the moving part, by fold (MATE: PF0708 and its three homologs).
CN_PARTS = {"mdfA": ("C-domain", "N-domain"), "ptsG": ("scaffold", "transport domain")}
CN_PARTS_DEFAULT = ("N-lobe", "C-lobe")
#: A residue belongs to the moving part when its Cα moves more than this after the core fit (Å), smoothed over
#: a window of CN_WIN residues; the core is refit on the residues that move less than CN_CORE.
CN_MOVE, CN_WIN, CN_CORE = 5.0, 15, 2.0
#: The domain moves are 2-10 A on a ~50 A protein: arrows are drawn at twice the displacement.
CN_ARROW = 2.0


def _kabsch(P: np.ndarray, Q: np.ndarray):
    """The rigid map that superposes P on Q (least squares)."""
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    Rm = Vt.T @ D @ U.T
    return lambda X: (np.asarray(X) - pc) @ Rm.T + qc


def cn_parts(t: str) -> dict:
    """The two references, the core they share, and the moving part (query rows), from an iterative core fit."""
    z1, z2 = np.load(CN_NATIVE / f"{t}_state1_native_x1.npz"), np.load(CN_NATIVE / f"{t}_state2_native_x1.npz")
    A, B = z1["x1"][0].astype(float), z2["x1"][0].astype(float)
    m = z1["atom_mask"].ravel().astype(bool) & z2["atom_mask"].ravel().astype(bool)
    rmsd = float(np.sqrt(np.mean(np.sum((_kabsch(A[m], B[m])(A[m]) - B[m]) ** 2, 1))))
    core = m.copy()
    for _ in range(10):
        d = np.linalg.norm(_kabsch(A[core], B[core])(A) - B, axis=1)
        new = m & (d < max(CN_CORE, float(np.quantile(d[m], 0.4))))
        if (new == core).all():
            break
        core = new
    d = np.where(m, np.linalg.norm(_kabsch(A[core], B[core])(A) - B, axis=1), 0.0)
    k = np.ones(CN_WIN) / CN_WIN
    moving = m & (np.convolve((d > CN_MOVE).astype(float), k, mode="same") > 0.5)
    return {"A": A, "B": B, "mask": m, "core": core, "moving": moving, "disp": d, "rmsd_if_of": rmsd}


def _resi(rows: np.ndarray) -> str:
    """``resi`` selection of query rows (row i is residue i + 1), as ranges."""
    idx = np.flatnonzero(rows) + 1
    if not idx.size:
        return "resi 0"
    runs, a = [], idx[0]
    for p, q in zip(idx[:-1], idx[1:]):
        if q != p + 1:
            runs.append((a, p)); a = q
    runs.append((a, idx[-1]))
    return "resi " + "+".join(f"{x}-{y}" if y > x else f"{x}" for x, y in runs)


def cn_write_ref(t: str, s: int, X: np.ndarray, mask: np.ndarray) -> Path:
    """A Cα-only PDB of reference state ``s`` in query numbering."""
    TMP.mkdir(parents=True, exist_ok=True)
    p = TMP / f"cn_{t}_state{s}.pdb"
    with p.open("w") as fh:
        for i in np.flatnonzero(mask):
            x, y, z = X[i]
            fh.write(f"ATOM  {i + 1:5d}  CA  ALA A{i + 1:4d}    {x:8.3f}{y:8.3f}{z:8.3f}  1.00  0.00           C\n")
        fh.write("END\n")
    return p


def cn_cylinders(obj: str, ssmap: dict[int, str], sel: str, color: str, name: str) -> tuple[str, str]:
    """CGO cylinders along the helices of the Cα-only ``obj`` within ``sel`` (one per helix, on its principal axis,
    radius as the cartoon's), in ``color``; returns (the CGO object, a selection of the residues not in a helix,
    which are drawn as a Cα trace)."""
    from pymol import cgo

    rows = {int(a.resi): np.array(a.coord, float) for a in cmd.get_model(f"{obj} and name CA and {sel}").atom}
    rgb = list(cmd.get_color_tuple(color))
    radius = float(cmd.get("cartoon_helix_radius"))
    obj_cgo, in_helix, run = [], set(), []
    for r in sorted(rows) + [None]:
        if r is not None and ssmap.get(r) == "H" and (not run or r == run[-1] + 1):
            run.append(r)
            continue
        if len(run) >= 5:
            X = np.stack([rows[q] for q in run])
            c = X.mean(0)
            v = np.linalg.svd(X - c)[2][0]
            pr = (X - c) @ v
            a, b = c + v * pr.min(), c + v * pr.max()
            obj_cgo += [cgo.CYLINDER, *a, *b, radius, *rgb, *rgb]
            in_helix.update(run)
        run = [r] if r is not None and ssmap.get(r) == "H" else []
    cmd.load_cgo(obj_cgo, name)
    loops = "resi " + "+".join(str(q) for q in sorted(set(rows) - in_helix)) if set(rows) - in_helix else "resi 0"
    return name, loops


def _spin_for(vectors: list[tuple[np.ndarray, np.ndarray]]) -> None:
    """Turn the camera about the screen's vertical axis so the moves ``(from, to)`` lie most in the screen plane."""
    best = (-1.0, 0)
    for ang in range(0, 360, 10):
        cmd.turn("y", 10 if ang else 0)
        mat, _c, _o = st.view_matrices(cmd.get_view())
        s = sum(float(np.linalg.norm(((b - a) @ mat)[:2])) for a, b in vectors)
        if s > best[0]:
            best = (s, ang)
    cmd.turn("y", 10)  # back to the start (36 x 10 = 360)
    cmd.turn("y", best[1])


def confornet(S: dict) -> None:
    """Each transporter: the inward- and outward-facing references superposed on their shared core, the moving part
    in gold over a ghost of the outward-facing state; then each basin's representative over a ghost of the reference
    it is nearer to. The membrane normal (mean axis of the long helices) is vertical; arrows follow the centroids of
    the upper and lower halves of the moving part, so a rocker switch shows two opposed arrows and an elevator two
    parallel ones. The basins drawn are those the figure shows (``paper_target_panels.cn_shown``)."""
    from scripts.progress_report.paper_target_panels import cn_shown

    for t in CN_TARGETS:
        if t not in S:
            continue
        print(f"  -- {t}", flush=True)
        T = S[t]
        P = cn_parts(t)
        static_name, moving_name = CN_PARTS.get(t, CN_PARTS_DEFAULT)
        mov, core, mask = _resi(P["moving"]), _resi(P["core"]), P["mask"]
        static = _resi(mask & ~P["moving"])
        reset()
        # transmembrane helices as cylinders (drawable from Cα alone, so references and models look alike)
        cmd.set("cartoon_cylindrical_helices", 1)
        cmd.set("cartoon_helix_radius", 1.9)
        show = cn_shown(t)
        assert len(T["basins"]) >= max(show), (t, show, len(T["basins"]))
        for k in show:
            load(rep_cif(S, t, k), f"b{k}")
        n_ca = cmd.count_atoms(f"b{show[0]} and name CA")
        assert n_ca == len(mask), (t, n_ca, len(mask))
        cmd.load(str(cn_write_ref(t, 1, P["A"], mask)), "if1")
        cmd.load(str(cn_write_ref(t, 2, P["B"], mask)), "of2")
        for o in ("if1", "of2"):
            cmd.set("cartoon_trace_atoms", 1, o)
        # secondary structure of the references from the first representative (the caches hold Cα only)
        cmd.dss(f"b{show[0]}")
        ssmap = {int(a.resi): a.ss or "L" for a in cmd.get_model(f"b{show[0]} and name CA").atom}
        for o in ("if1", "of2"):
            cmd.alter(o, "ss=ssmap.get(int(resi), 'L')", space={"ssmap": ssmap})
            cmd.alter(o, "vdw=3.0")
        for k in show:
            cmd.dss(f"b{k}")
        cmd.rebuild()
        # everything on the outward-facing reference's core
        # residue for residue (same query numbering); align() would sequence-align the poly-Ala traces
        cmd.pair_fit(f"if1 and name CA and {core}", f"of2 and name CA and {core}")
        for k in show:
            r = cmd.pair_fit(f"b{k} and name CA and {core}", f"of2 and name CA and {core}")
            print(f"     basin {k} core RMSD to OF core {r:.2f} A", flush=True)
        # membrane normal: mean axis of the long helices of the outward-facing reference
        axes = []
        helix = [int(a.resi) for a in cmd.get_model("of2 and name CA").atom if a.ss == "H"]
        runs, a0 = [], None
        for p, q in zip([None] + helix, helix + [None]):
            if a0 is None:
                a0 = q
            elif q is None or q != p + 1:
                runs.append((a0, p)); a0 = q
        for x, y in runs:
            if y - x >= 14:
                v = xyz(f"of2 and name CA and resi {y}")[0] - xyz(f"of2 and name CA and resi {x}")[0]
                axes.append(v / np.linalg.norm(v))
        # the leading axis of the helix-orientation tensor (sign-free, so antiparallel helices agree)
        w_, V_ = np.linalg.eigh(sum(np.outer(v, v) for v in axes))
        nrm = V_[:, -1]
        ctr = centroid("of2")

        def part_halves(obj: str, sel: str) -> tuple[np.ndarray, np.ndarray]:
            X = xyz(f"{obj} and name CA and {sel}")
            h = (X - ctr) @ nrm
            return X[h > 0].mean(0), X[h <= 0].mean(0)

        # orient the normal so the cytoplasm is down: the side on which the two parts lie farther apart in the
        # inward-facing reference than in the outward-facing one is the side that opens to the cytoplasm
        gap = {}
        for o in ("if1", "of2"):
            (su, sl), (mu, ml) = part_halves(o, static), part_halves(o, mov)
            gap[o] = (float(np.linalg.norm(su - mu)), float(np.linalg.norm(sl - ml)))
        opens_up = (gap["if1"][0] - gap["of2"][0]) > (gap["if1"][1] - gap["of2"][1])
        if opens_up:
            nrm = -nrm
            gap = {o: (g[1], g[0]) for o, g in gap.items()}
        cmd.orient("of2")
        in_plane(ctr - 20 * nrm, ctr + 20 * nrm, horizontal=True)
        cmd.turn("z", 90)
        m_, _c, _o = st.view_matrices(cmd.get_view())
        if (nrm @ m_)[1] < 0:  # periplasm up on the screen
            cmd.turn("z", 180)

        def halves(obj: str) -> dict:
            """Centroids of the moving part on the periplasmic and cytoplasmic sides of the protein's centre."""
            X = xyz(f"{obj} and name CA and {mov}")
            h = (X - ctr) @ nrm
            return {"periplasmic": X[h > 0].mean(0), "cytoplasmic": X[h <= 0].mean(0)}

        h_of, h_if = halves("of2"), halves("if1")
        _spin_for([(h_of[s], h_if[s]) for s in ("periplasmic", "cytoplasmic")])
        cmd.zoom("of2 or if1", 3)
        view = cmd.get_view()
        cmd.create("srf_if", "if1")
        notes = {"rmsd_if_of_A": P["rmsd_if_of"], "core": core, "moving": mov, "parts": [static_name, moving_name],
                 "max_disp_A": float(P["disp"].max()), "normal": nrm.tolist(),
                 "lobe_gap_A": {r: {"periplasmic": gap[o][0], "cytoplasmic": gap[o][1]}
                                for r, o in (("IF", "if1"), ("OF", "of2"))}}
        # (1) the two references
        cyl = {}
        for o in ("if1", "of2"):
            for part, sel_, col in (("static", static, "sage"), ("moving", mov, "gold"), ("ghost", mov, "ghost")):
                cyl[(o, part)] = cn_cylinders(o, ssmap, sel_, col, f"cyl_{o}_{part}")
        cmd.disable("cyl_*")

        def ref_items(o: str, part: str, col: str) -> list[tuple]:
            name, loops = cyl[(o, part)]
            cmd.enable(name)
            return [(name, "cgo", col), (f"{o} and {loops}", "cartoon", col)]

        for o in cmd.get_object_list():
            (cmd.enable if o in ("if1", "of2", "srf_if") else cmd.disable)(o)
        ins = Inset(f"cn_{t}_refs", (820, 900))
        png = render(ins.stem, view, ins.size, halo=["srf_if"], ghost=ref_items("of2", "ghost", "ghost"),
                     top=ref_items("if1", "static", "sage") + ref_items("if1", "moving", "gold"))
        ins.anchor("static", centroid(f"if1 and {static}"))
        ins.anchor("moving", centroid(f"if1 and {mov}"))
        for s in ("periplasmic", "cytoplasmic"):
            ins.arrow(h_of[s], h_if[s], scale=CN_ARROW)
        notes["shift_halves_A"] = {s: float(np.linalg.norm(h_if[s] - h_of[s])) for s in ("periplasmic", "cytoplasmic")}
        ins.notes = dict(notes)
        ins.finish(view, png)
        # (2) each basin over the reference it is nearer to
        for k in show:
            b = T["basins"][k - 1]
            d_if, d_of = 10 * b["centre"][0], 10 * b["centre"][1]  # the map is in nm
            ref = "if1" if d_if < d_of else "of2"
            hr, hb = halves(ref), halves(f"b{k}")
            cmd.create(f"srf_b{k}", f"b{k} and polymer")
            for o in cmd.get_object_list():
                (cmd.enable if o in (f"b{k}", ref, f"srf_b{k}") else cmd.disable)(o)
            ins = Inset(f"cn_{t}_b{k}", (820, 900))
            png = render(ins.stem, view, ins.size, halo=[f"srf_b{k}"], ghost=ref_items(ref, "ghost", "ghost"),
                         top=[(f"b{k} and polymer and {static}", "cartoon", "sage"),
                              (f"b{k} and polymer and {mov}", "cartoon", "gold")])
            ins.anchor("static", centroid(f"b{k} and name CA and {static}"))
            ins.anchor("moving", centroid(f"b{k} and name CA and {mov}"))
            shifts, way = {}, {}
            other = h_if if ref == "of2" else h_of
            for s in ("periplasmic", "cytoplasmic"):
                shifts[s] = float(np.linalg.norm(hb[s] - hr[s]))
                # fraction of the way from the nearer reference to the other one, along the line between them
                u = other[s] - hr[s]
                way[s] = float((hb[s] - hr[s]) @ u / (u @ u))
                if shifts[s] > 1.0:
                    ins.arrow(hr[s], hb[s], scale=CN_ARROW)
            ins.notes = {**notes, "basin": k, "pop_map": b["pop"], "centre_A": [d_if, d_of],
                         "rep_A": [10 * b["rep"]["cv"][0], 10 * b["rep"]["cv"][1]],
                         "nearer": "IF" if ref == "if1" else "OF", "shift_halves_A": shifts, "fraction_toward_other": way,
                         "lobe_gap_ref_A": notes["lobe_gap_A"],
                         "lobe_gap_A": dict(zip(("periplasmic", "cytoplasmic"),
                                                (float(np.linalg.norm(a - b)) for a, b in
                                                 zip(part_halves(f"b{k}", static), part_halves(f"b{k}", mov))))),
                         "rep": b["rep"]["id"]}
            ins.finish(view, png)


TARGETS = {"src_tour": src_tour, "chignolin": chignolin, "mek1": mek1, "1a9u": p38_sb203580, "kinase": src, "cryptic": eftu,
           "p38_two_site": p38_two_site, "p38_apo": p38_apo, "confornet": confornet}


def main() -> None:
    global cmd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=None)
    from scripts.progress_report.mbar_weights import add_estimator_args

    add_estimator_args(ap)
    args = ap.parse_args()
    LOAD_KW.update(estimator=args.estimator, normalization=args.normalization)
    import pymol
    from pymol import cmd as _cmd

    pymol.finish_launching(["pymol", "-cq"])
    cmd = _cmd
    OUT.mkdir(parents=True, exist_ok=True)
    S = json.loads(SEL.read_text())
    for t, fn in TARGETS.items():
        if args.targets and t not in args.targets:
            continue
        print(f"== {t}", flush=True)
        fn(S)


if __name__ == "__main__":
    main()

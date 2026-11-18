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
``outputs/analysis/paper_insets/{inset}.png`` and ``.json``. States that no checkpoint dump holds (EF-Tu's half-open
and open forms, p38α's lipid-pocket pose and ligand swap, chignolin's frayed hairpin) are taken from the cell's terminal
ensemble, which holds every replica-0 draw (``Terminal``), and written to ``paper_insets/structures/*.cif``; the notes
of each inset record which draw it is and how it was chosen.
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


#: Depth fade of close-ups (17 Nov 2026, the user: "if the protein structure is behind the ligand we can fade it ... the front
#: part a lot more solid ... keep the quasi-2D color scheme"). Context residues (ribbon and side chains in the colours of
#: ``DEPTH_COLOURS``) are cut into four layers by how far their atoms lie behind the plane of ``depth_site`` along the line of
#: sight (lower limit in A, opacity); the farthest two are painted under everything, the two level with and in front of the
#: site over everything but the dashes, so that they veil the ligand. A layer's ribbon runs ``DEPTH_REACH`` residues past its
#: residues along the chain, so that every side chain sits on continuous backbone.
DEPTH_BINS = ((4.0, 0.35), (1.5, 0.50), (-1.5, 0.65), (-1e9, 0.80))
DEPTH_OVER = 2
DEPTH_REACH = 2
DEPTH_COLOURS = ("sage",)


def depth_layers(items: list[tuple], view, site: str, colours=DEPTH_COLOURS, bins=DEPTH_BINS, reach: int = DEPTH_REACH):
    """Split the cartoon and stick ``items`` whose colour is in ``colours`` by residue depth behind ``site``.
    Returns (items left as they were, [items of each depth layer])."""
    m, cam, origin = st.view_matrices(list(view))

    def depth(X):
        return -(((np.asarray(X, dtype=float) - origin) @ m) + cam)[:, 2]

    d0 = float(depth(xyz(site)).mean())
    keep, layers = [], [[] for _ in bins]
    for sel, rep, col in items:
        if col not in colours or rep not in ("cartoon", "sticks"):
            keep.append((sel, rep, col))
            continue
        atoms: list = []
        cmd.iterate_state(1, sel, "atoms.append((model, chain, resi, x, y, z))", space={"atoms": atoms})
        if not atoms:
            continue
        res: dict = {}
        for mo, ch, ri, x, y, z in atoms:
            res.setdefault((mo, ch), {}).setdefault(ri, []).append((x, y, z))
        for (mo, ch), rd in res.items():
            order = list(rd)
            rel = {r: float(depth(np.array(rd[r])).mean()) - d0 for r in order}
            for k, (lo, _a) in enumerate(bins):
                hi = bins[k - 1][0] if k else 1e9
                last = k == len(bins) - 1
                ids = [r for r in order if (rel[r] <= hi if last else (rel[r] > lo if k == 0 else lo < rel[r] <= hi))]
                if not ids:
                    continue
                if rep == "cartoon":
                    pos = {r: i for i, r in enumerate(order)}
                    ids = sorted({order[j] for r in ids for j in range(max(0, pos[r] - reach), min(len(order), pos[r] + reach + 1))}, key=pos.get)
                chain = f"chain {ch}" if ch else "chain ''"
                layers[k].append((f"({sel}) and {mo} and {chain} and resi {'+'.join(ids)}", rep, col))
    return keep, layers


def render(stem: str, view, size: tuple[int, int], halo: list[str] = (), under: list[tuple] = (),
           ghost: list[tuple] = (), top: list[tuple] = (), extra: list[str] = (), halo_alpha: float = 0.85,
           under_alpha: float = 1.0, ghost_alpha: float = 0.75, halo_color: str = "halo",
           halo_ink: str = "halo_ink", section: list[str] = (), section_view=None,
           section_light: dict | None = None, section_alpha: float = 1.0, section_over: bool = False,
           section_ink: str | None = "outline_ink", depth_site: str | None = None, depth_colours=DEPTH_COLOURS,
           depth_lists: tuple = ("under", "top")) -> Path:
    """Flat layers stacked bottom to top into ``{stem}_full.png``: halo surfaces (objects), a slab cross-section of
    surface objects (``section``, drawn with ``section_view``, whose two clipping planes cut the protein just in
    front of and behind the ligand), context reps under everything that matters (so a pocket's cartoon never
    hides its ligand), a grey ghost of basin 1, and the top reps. Items are (selection, representation, colour);
    representation ``dashes`` draws a distance object."""
    W, H = size
    TMP.mkdir(parents=True, exist_ok=True)
    layers = []
    top = list(top) + [(o, "dashes", "gold_dark") for o in extra]
    depth_under, depth_over, top_actors = [], [], []
    if depth_site is not None:  # the context of a close-up in four layers by depth, the nearer ones over the ligand
        lists = {"under": list(under), "ghost": list(ghost), "top": list(top)}
        layers_by_bin = [[] for _ in DEPTH_BINS]
        # A colour here belongs to atoms, so a later gold item recolours the sticks of its residues. The moving residues
        # (cartoon items in other colours) are therefore left out of the faded sticks, and drawn at full strength as sticks
        # of their own colour over the faded layers.
        is_lig0 = lambda it: it[1] != "dashes" and ("not polymer" in it[0] or "resn" in it[0])  # noqa: E731
        movers = [it for it in top if it[1] == "cartoon" and it[2] not in depth_colours and not is_lig0(it)]
        mover_sel = " or ".join(f"({it[0]})" for it in movers)
        stick_sel = " or ".join(f"({it[0]})" for n_ in depth_lists for it in lists[n_] if it[1] == "sticks" and it[2] in depth_colours)
        if mover_sel:
            for n_ in depth_lists:
                lists[n_] = [(f"({sel}) and not ({mover_sel})" if rep == "sticks" and col in depth_colours else sel, rep, col)
                             for sel, rep, col in lists[n_]]
        mover_sticks = [(f"({it[0]}) and ({stick_sel})", "sticks", it[2]) for it in movers] if stick_sel else []
        for name in depth_lists:
            lists[name], lay = depth_layers(lists[name], view, depth_site, depth_colours)
            for k, items_k in enumerate(lay):
                layers_by_bin[k] += items_k
        under, ghost, top = lists["under"], lists["ghost"], lists["top"]
        # the nearer layers veil the ligands; what moves (the gold residues, the dashes) is drawn over them
        is_lig = lambda it: it[1] != "dashes" and ("not polymer" in it[0] or "resn" in it[0])  # noqa: E731
        top_actors = [it for it in top if not is_lig(it)] + mover_sticks
        top = [it for it in top if is_lig(it)]
        depth_under = [(f"depth{k}", layers_by_bin[k], "outline_ink", DEPTH_BINS[k][1], view) for k in range(DEPTH_OVER)]
        depth_over = [(f"depth{k}", layers_by_bin[k], "outline_ink", DEPTH_BINS[k][1], view) for k in range(DEPTH_OVER, len(DEPTH_BINS))]
    sec = ("section", [(o, "surface", "pocket") for o in section], section_ink, section_alpha,
           section_view if section_view is not None else view)
    order = [("halo", [(o, "surface", halo_color) for o in halo], halo_ink, halo_alpha, view)]
    order += depth_under
    order += [("under", list(under), "outline_ink", under_alpha, view), sec] if section_over else \
             [sec, ("under", list(under), "outline_ink", under_alpha, view)]
    order += [("ghost", list(ghost), "ghost_ink", ghost_alpha, view), ("top", top, "outline_ink", 1.0, view)]
    order += depth_over
    if top_actors:
        order += [("actors", top_actors, "outline_ink", 1.0, view)]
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
        self.lines: list[tuple] = []  # drawn in the render (hydrogen bonds): labels keep off them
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

    def line(self, a, b) -> None:
        self.lines.append((np.asarray(a, float), np.asarray(b, float)))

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
               "lines": [{"from": pj(a), "to": pj(b)} for a, b in self.lines],
               "notes": self.notes}
        (OUT / f"{self.stem}.json").write_text(json.dumps(doc, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)))
        print(f"  {self.stem}: {r - l}x{b - t}px, {len(self.arrows)} arrows, anchors {sorted(self.anchors)}", flush=True)


def reset() -> None:
    cmd.reinitialize()
    st.setup(cmd)


def rep_cif(S: dict, t: str, k: int) -> str:
    from scripts.progress_report.confornet_accuracy import relocate

    return relocate(S[t]["basins"][k - 1]["rep"]["cif"])


# ------------------------------------------------------------------------------------------ every draw of a cell
LIVE = _REPO / "outputs/ablation_5x11_af3"
#: mmCIFs written from rows of a cell's terminal ensemble (structures shown that no checkpoint dump holds)
STRUCT = OUT / "structures"


def _member(path: Path, name: str) -> np.ndarray:
    """One array of an npz: memory-mapped when stored uncompressed (the terminal ensembles of the i.i.d. cells, 11-19 GB),
    read whole otherwise."""
    import struct
    import zipfile

    from numpy.lib import format as npf

    info = zipfile.ZipFile(path).getinfo(name)
    if info.compress_type != 0:
        with zipfile.ZipFile(path).open(name) as fh:
            return npf.read_array(fh)
    with open(path, "rb") as f:
        f.seek(info.header_offset)
        n, m = struct.unpack("<HH", f.read(30)[26:30])
        f.seek(info.header_offset + 30 + n + m)
        ver = npf.read_magic(f)
        shape, fo, dt = npf.read_array_header_1_0(f) if ver == (1, 0) else npf.read_array_header_2_0(f)
        off = f.tell()
    return np.memmap(path, dtype=dt, mode="r", offset=off, shape=shape, order="F" if fo else "C")


class Terminal:
    """Every replica-0 draw of a cell (``tps_terminal_ensemble.npz``): the stored CVs by name, the round and walker of
    each row, and its coordinates. Rows run by round, then walker, and hold the coordinates of the checkpoint dumps
    exactly (checked on cryptic, p38_gg5, p38_sb2_gg5 and p38_apo: identical arrays); a dumped mmCIF of the same cell
    gives the atom order (its atoms are the first rows of the padded coordinates)."""

    def __init__(self, cell: Path):
        self.cell, self.path = Path(cell), Path(cell) / "tps_terminal_ensemble.npz"
        self.names = [str(x) for x in np.asarray(_member(self.path, "cv_names.npy"))]
        self.cv = np.asarray(_member(self.path, "sample_cvs.npy"), dtype=float)
        self.round = np.asarray(_member(self.path, "sample_times.npy")).astype(int)
        u, first = np.unique(self.round, return_index=True)
        self.walker = np.arange(len(self.round)) - first[np.searchsorted(u, self.round)]
        self._xyz = None
        self.template = sorted(self.cell.glob("checkpoints/step_*/structures/r000_w*.cif"))[0]

    def col(self, name: str) -> np.ndarray:
        return self.cv[:, self.names.index(name)]

    def coords(self, rows) -> np.ndarray:
        if self._xyz is None:
            self._xyz = _member(self.path, "coords.npy")
        return np.asarray(self._xyz[np.asarray(rows)], dtype=float)

    def atom_index(self) -> dict:
        """(chain, residue number, atom name) -> column of the coordinates, from the template mmCIF."""
        import gemmi

        st = gemmi.read_structure(str(self.template))
        return {(ch.name, r.seqid.num, a.name): i for i, (ch, r, a) in
                enumerate((ch, r, a) for ch in st[0] for r in ch for a in r)}

    def cif(self, row: int, stem: str) -> str:
        """The structure of ``row`` as an mmCIF in STRUCT (the template's atoms with this row's positions)."""
        import gemmi

        st = gemmi.read_structure(str(self.template))
        X = self.coords([row])[0]
        for i, a in enumerate(a for ch in st[0] for r in ch for a in r):
            a.pos = gemmi.Position(*map(float, X[i]))
        STRUCT.mkdir(parents=True, exist_ok=True)
        out = STRUCT / f"{stem}.cif"
        st.make_mmcif_document().write_file(str(out))
        return str(out)

    def ident(self, row: int) -> dict:
        return {"cell": str(self.cell.relative_to(_REPO)) if self.cell.is_relative_to(_REPO) else str(self.cell),
                "row": int(row), "round": int(self.round[row]), "walker": int(self.walker[row]),
                "cv": {n: float(v) for n, v in zip(self.names, self.cv[row])}}


def dihedral(p0, p1, p2, p3) -> float:
    b0, b1, b2 = p0 - p1, p2 - p1, p3 - p2
    b1n = b1 / np.linalg.norm(b1)
    v, w = b0 - (b0 @ b1n) * b1n, b2 - (b2 @ b1n) * b1n
    return float(np.degrees(np.arctan2(np.cross(b1n, v) @ w, v @ w)))


def chi1(X: np.ndarray, idx: dict, chain: str, resi: int, g: str = "CG") -> np.ndarray:
    """χ1 (N-CA-CB-CG) of residue ``resi`` in every structure of ``X`` (n, atoms, 3), degrees."""
    a = [X[:, idx[(chain, resi, n)]] for n in ("N", "CA", "CB", g)]
    return np.array([dihedral(*(p[i] for p in a)) for i in range(len(X))])


# ------------------------------------------------------------------------------------------ targets
#: Chignolin outside its fold: OPES MetaD walkers of the last CHIG_LAST rounds with d(Asp3 N, Thr8 O) of at least
#: CHIG_OUT (A); "Tyr2-Trp9 packed" = closest ring heavy atoms within CHIG_PACK (A).
CHIG_LAST, CHIG_OUT, CHIG_PACK = 1000, 3.5, 4.5


def chig_frayed() -> dict:
    """The frayed hairpin shown: among the OPES MetaD walkers outside the fold in the last CHIG_LAST rounds (what the
    walkers hold at the end), those with Tyr2 packed on Trp9, the median number of backbone N-O contacts and
    d(Asp3 N, Thr8 O) within 0.25 A of its median, the one nearest the medians of the excursion (d(Asp3 N, Thr8 O),
    d(Asp3 N, Gly7 O), d(Asp3 O, Gly7 N), Ca1-Ca10, each over its interquartile range). Returns the structure (mmCIF)
    and the statistics of the excursion."""
    T = Terminal(LIVE / "chignolin/opes_metad")
    rows = np.flatnonzero(T.round > T.round.max() - CHIG_LAST)
    X = T.coords(rows)
    idx = {(r, a): i for (c, r, a), i in T.atom_index().items()}
    n_real = len(idx)

    def dist(r1, a1, r2, a2):
        return np.linalg.norm(X[:, idx[(r1, a1)]] - X[:, idx[(r2, a2)]], axis=1)

    f = {"d_N3_O8": dist(3, "N", 8, "O"), "d_N3_O7": dist(3, "N", 7, "O"), "d_O3_N7": dist(3, "O", 7, "N"),
         "ca1_ca10": dist(1, "CA", 10, "CA")}
    ring_y = [idx[(2, n)] for n in ("CG", "CD1", "CD2", "CE1", "CE2", "CZ")]
    ring_w = [idx[(9, n)] for n in ("CG", "CD1", "CD2", "NE1", "CE2", "CE3", "CZ2", "CZ3", "CH2")]
    f["tyr2_trp9"] = np.min(np.linalg.norm(X[:, ring_y][:, :, None] - X[:, ring_w][:, None], axis=3), axis=(1, 2))
    nbb = np.zeros(len(X), int)
    for i in range(1, 11):
        for j in range(1, 11):
            if abs(i - j) >= 3:
                nbb += dist(i, "N", j, "O") < 3.5
    f["n_backbone_NO"] = nbb
    H = X[:, :n_real]
    f["rg_heavy"] = np.sqrt(((H - H.mean(1, keepdims=True)) ** 2).sum(2).mean(1))
    out = f["d_N3_O8"] >= CHIG_OUT
    med = {k: float(np.median(v[out])) for k, v in f.items()}
    keys = ("d_N3_O8", "d_N3_O7", "d_O3_N7", "ca1_ca10")
    iqr = np.array([np.subtract(*np.percentile(f[k][out], [75, 25])) for k in keys])
    ok = (out & (f["tyr2_trp9"] < CHIG_PACK) & (nbb == int(round(med["n_backbone_NO"])))
          & (np.abs(f["d_N3_O8"] - med["d_N3_O8"]) < 0.25))  # at the median excursion first
    # nearest the medians of the excursion (the rows outside the fold, not all rows): every feature at once
    d = (np.abs(np.stack([f[k] for k in keys], 1) - np.array([med[k] for k in keys])) / iqr).max(1)
    j = int(np.argmin(np.where(ok, d, np.inf)))
    row = int(rows[j])
    return {"cif": T.cif(row, "chignolin_frayed"), "ident": T.ident(row),
            "rep": {k: float(v[j]) for k, v in f.items()},
            "excursion": {"rounds": [int(T.round[rows].min()), int(T.round[rows].max())], "n_walkers": int(len(rows)),
                          "n_outside": int(out.sum()), "frac_outside": float(out.mean()),
                          "frac_tyr2_trp9_packed": float((f["tyr2_trp9"][out] < CHIG_PACK).mean()),
                          "median": med, "p25": {k: float(np.percentile(v[out], 25)) for k, v in f.items()},
                          "p75": {k: float(np.percentile(v[out], 75)) for k, v in f.items()},
                          "max_d_N3_O8": float(f["d_N3_O8"][out].max()),
                          "definition": f"d(Asp3 N, Thr8 O) >= {CHIG_OUT} A, last {CHIG_LAST} rounds; packed: Tyr2 "
                                        f"and Trp9 ring heavy atoms within {CHIG_PACK} A"}}


def chignolin(S: dict) -> None:
    """Folded hairpin (basin 1) with its cross-strand (Asp3 N-Thr8 O) and turn (Asp3 O-Gly7 N) hydrogen bonds, and a
    typical frayed hairpin of the OPES MetaD walkers outside the fold (``chig_frayed``) over a ghost of the fold,
    superposed on residues 1-4; residues whose Ca moved more than 2 A in gold."""
    reset()
    fr = chig_frayed()
    load(rep_cif(S, "chignolin", 1), "fold")
    load(fr["cif"], "unf")
    fit("unf and resi 1-4", "fold and resi 1-4")
    moved = [r for r in range(1, 11) if np.linalg.norm(centroid(f"unf and resi {r} and name CA")
                                                        - centroid(f"fold and resi {r} and name CA")) > 2.0]
    cmd.orient("fold")
    in_plane(centroid("fold and resi 1-3 and name CA"), centroid("fold and resi 8-10 and name CA"))
    cmd.zoom("fold or unf", 3)
    view = cmd.get_view()
    cmd.set("cartoon_transparency", 0.0)
    cmd.set("cartoon_loop_radius", 0.45)
    cmd.set("stick_radius", 0.3)
    cmd.create("srf_f", "fold")
    for name, a, b in (("hb_cross", "fold and resi 3 and name N", "fold and resi 8 and name O"),
                       ("hb_turn", "fold and resi 3 and name O", "fold and resi 7 and name N")):
        cmd.distance(name, a, b)
        cmd.hide("labels", name)
        cmd.set("dash_color", "gold_dark", name)
    cmd.set("dash_gap", 0.3)
    cmd.set("dash_radius", 0.09)
    # folded
    ins = Inset("chignolin_folded", (700, 640))
    cmd.disable("unf")
    png = render(ins.stem, view, ins.size, halo=["srf_f"],
                 top=[("fold", "cartoon", "sage"), ("fold and resi 2+9 and not name N+C+O", "sticks", "slate"),
                      ("fold and resi 3+7+8 and name N+O", "sticks", "sage")], extra=["hb_cross", "hb_turn"])
    for name, (r1, a1), (r2, a2) in (("hb_cross", (3, "N"), (8, "O")), ("hb_turn", (3, "O"), (7, "N"))):
        ins.anchor(name, (centroid(f"fold and resi {r1} and name {a1}") + centroid(f"fold and resi {r2} and name {a2}")) / 2)
        ins.line(centroid(f"fold and resi {r1} and name {a1}"), centroid(f"fold and resi {r2} and name {a2}"))
    ins.anchor("Tyr2", centroid("fold and resi 2 and not name N+C+O+CA"))
    ins.anchor("Trp9", centroid("fold and resi 9 and not name N+C+O+CA"))
    d = lambda o, r1, a1, r2, a2: float(np.linalg.norm(centroid(f"{o} and resi {r1} and name {a1}")  # noqa: E731
                                                       - centroid(f"{o} and resi {r2} and name {a2}")))
    ins.notes = {"rep": S["chignolin"]["basins"][0]["rep"]["id"], "d_N3_O8_A": d("fold", 3, "N", 8, "O"),
                 "d_O3_N7_A": d("fold", 3, "O", 7, "N"), "d_N3_O7_A": d("fold", 3, "N", 7, "O")}
    ins.finish(view, png)
    # frayed, over a ghost of the folded hairpin
    cmd.enable("unf")
    cmd.delete("hb_*")
    cmd.create("srf_u", "unf")
    ins = Inset("chignolin_frayed", (700, 640))
    gold = [("unf and resi " + "+".join(map(str, moved)), "cartoon", "gold")] if moved else []
    png = render(ins.stem, view, ins.size, halo=["srf_u"], ghost=[("fold", "cartoon", "ghost")],
                 top=[("unf", "cartoon", "sage")] + gold + [("unf and resi 2+9 and not name N+C+O", "sticks", "slate")])
    ins.anchor("Tyr2", centroid("unf and resi 2 and not name N+C+O+CA"))
    ins.anchor("Trp9", centroid("unf and resi 9 and not name N+C+O+CA"))
    ins.notes = {**fr, "moved_ca_gt2A": moved, "fit": "residues 1-4 (Ca)",
                 "d_N3_O7": fr["rep"]["d_N3_O7"], "d_N3_O8": fr["rep"]["d_N3_O8"]}
    ins.finish(view, png)


#: MAP2K1 (model numbering; UniProt = model + 35): the amine's partners in each basin, as (residue, atoms) with the
#: UniProt name; a representative must reach every partner within MEK_HB (A, heavy atoms).
MEK_PARTNERS = {1: ((159, ("O",), "Ser194"), (160, ("OD1",), "Asn195")),
                2: ((115, ("OG",), "Ser150"), (117, ("OD1", "OD2"), "Asp152"))}
MEK_HB = 3.5


def _mek_measure(cif: str) -> dict:
    """Ring torsion C17-O18-C19-C20 and the amine (N24) to partner distances of one MAP2K1-FZC structure."""
    import gemmi

    st = gemmi.read_structure(cif)
    lig = {a.name: np.array(a.pos.tolist()) for ch in st[0] if ch.name != "A" for r in ch for a in r}
    prot = {(r.seqid.num, a.name): np.array(a.pos.tolist()) for r in st[0]["A"] for a in r}
    out = {"torsion": dihedral(*(lig[n] for n in ("C17", "O18", "C19", "C20"))), "partners_A": {}}
    for k, partners in MEK_PARTNERS.items():
        for r, atoms, name in partners:
            out["partners_A"][name] = float(min(np.linalg.norm(lig["N24"] - prot[(r, a)]) for a in atoms))
    return out


def mek_reps(S: dict) -> dict:
    """The structure shown for each MAP2K1-FZC basin: among the basin's i.i.d. members (selection.json), those whose
    amine reaches the basin's partners (MEK_PARTNERS), the one whose ring torsion is nearest the median torsion of all
    the basin's i.i.d. members; so the turn drawn between the two is the turn between the basin medians."""
    from scripts.progress_report.confornet_accuracy import relocate

    out = {}
    for k in (1, 2):
        mem = [m for m in S["mek1"]["basins"][k - 1]["members"] if m["method"] == "iid"]
        meas = [_mek_measure(relocate(m["cif"])) for m in mem]
        med = float(np.median([q["torsion"] for q in meas]))
        ok = [i for i, q in enumerate(meas) if all(q["partners_A"][n] <= MEK_HB for _r, _a, n in MEK_PARTNERS[k])]
        i = min(ok or range(len(mem)), key=lambda i: abs(meas[i]["torsion"] - med))
        out[k] = {"cif": relocate(mem[i]["cif"]), "id": mem[i]["id"], "torsion": meas[i]["torsion"],
                  "partners_A": meas[i]["partners_A"], "median_torsion_iid_members": med, "n_iid_members": len(mem),
                  "n_with_partners": len(ok),
                  "frac_partners": {n: float(np.mean([q["partners_A"][n] <= MEK_HB for q in meas]))
                                    for _r, _a, n in MEK_PARTNERS[k]}}
    return out


def mek1(S: dict) -> None:
    """Whole kinase with FZC (basin 1), and FZC alone in each basin in one view after superposing the pocket: the
    terminal aminocyclohexyl ring in gold, the O18-C19 ether bond as the rotation axis, the amine's hydrogen bonds to
    its partners dotted. The structures are ``mek_reps``."""
    reset()
    R = mek_reps(S)
    load(R[1]["cif"], "p1")
    load(R[2]["cif"], "p2")
    pocket = pocket_resi("p1")
    fit(f"p2 and polymer and {pocket}", f"p1 and polymer and {pocket}")
    cmd.orient("p1 and polymer")
    view = cmd.get_view()
    cmd.create("srf_p1", "p1 and polymer")
    cmd.create("lig_a", "p1 and not polymer")
    cmd.set("surface_mode", 1, "lig_a")
    cmd.disable("p2")
    ins = Inset("mek1_whole", (900, 760))
    png = render(ins.stem, view, ins.size, halo=["srf_p1"], top=[("p1 and polymer", "cartoon", "sage"), ("lig_a", "surface", "slate")])
    ins.anchor("ligand", centroid("lig_a"))
    ins.notes = {"rep": R[1]["id"]}
    ins.finish(view, png)
    cmd.enable("p2")
    cmd.set("stick_radius", 0.3)
    t1, t2 = R[1]["torsion"], R[2]["torsion"]
    o18, c19 = centroid("p1 and not polymer and name O18"), centroid("p1 and not polymer and name C19")
    ring = "name C19+C20+C21+C22+C23+C25+N24"
    n_a, n_b = centroid("p1 and not polymer and name N24"), centroid("p2 and not polymer and name N24")
    axis = (c19 - o18) / np.linalg.norm(c19 - o18)
    # each basin's amine hydrogen bonds, one dotted line per partner (its nearer atom)
    hb, hb_xyz = {}, {}
    for k, o in ((1, "p1"), (2, "p2")):
        hb[k], hb_xyz[k] = [], []
        n24 = centroid(f"{o} and not polymer and name N24")
        for r, atoms, name in MEK_PARTNERS[k]:
            a = min(atoms, key=lambda a, r=r: np.linalg.norm(n24 - centroid(f"{o} and resi {r} and name {a}")))
            hb_xyz[k].append((n24, centroid(f"{o} and resi {r} and name {a}")))
            hb[k].append(hbond(f"hb{k}_{name}", f"{o} and not polymer and name N24", f"{o} and resi {r} and name {a}"))
    # the amine's sweep left to right in the screen plane, the O18-C19 bond turned into the plane too
    cmd.orient("p1 and not polymer")
    in_plane(n_a, n_b)
    m, _c, _o = st.view_matrices(cmd.get_view())
    bnd = (c19 - o18) @ m
    cmd.turn("x", -np.degrees(np.arctan2(bnd[2], bnd[1])))
    # then the smallest turn that leaves every hydrogen bond in view: neither its midpoint nor its partner atom behind
    # a ligand atom (within 1.4 A of it on the screen)
    pairs = []
    for k, o in ((1, "p1"), (2, "p2")):
        n24 = centroid(f"{o} and not polymer and name N24")
        lig_k = xyz(f"{o} and not polymer")
        for r, atoms, _name in MEK_PARTNERS[k]:
            a = min((centroid(f"{o} and resi {r} and name {a}") for a in atoms), key=lambda p: np.linalg.norm(p - n24))
            pairs.append(((n24 + a) / 2, a, lig_k))
    v0, best = cmd.get_view(), None
    for ax_ in range(-60, 61, 10):
        for ay_ in range(-30, 31, 10):
            cmd.set_view(v0)
            cmd.turn("x", ax_)
            cmd.turn("y", ay_)
            m, cam, orig = st.view_matrices(cmd.get_view())
            hidden = 0
            for mid, a, L in pairs:
                cl = (L - orig) @ m + cam
                for p in (mid, a):
                    cp = (p - orig) @ m + cam
                    near = np.linalg.norm(cl[:, :2] - cp[:2], axis=1) < 1.4
                    hidden += int(np.any(near & (cl[:, 2] > cp[2] + 0.3)))
            cost = (hidden, abs(ax_) + abs(ay_))
            if best is None or cost < best[0]:
                best = (cost, cmd.get_view())
    cmd.set_view(best[1])
    end = f"{ring} or name O18+C17+C16+C26"
    res = {1: "resi 159+160", 2: "resi 115+117"}
    # the partners as sticks: side chains, and the backbone carbonyl where the amine bonds it (Ser194 O)
    shown = {1: "((resi 159 and not name N) or (resi 160 and not name N+C+O))", 2: "(resi 115+117 and not name N+C+O)"}
    cmd.zoom(f"((p1 or p2) and not polymer and ({end})) or (p1 and {res[1]} and not name N+C+O+CA) or "
             f"(p2 and {res[2]} and not name N+C+O+CA)", 1.0)
    view = cmd.get_view()
    done = []
    for k, o in ((1, "p1"), (2, "p2")):
        ins = Inset(f"mek1_lig_b{k}", (900, 760))
        ins.arrow(o18 - 1.0 * axis, c19 + 3.2 * axis, kind="spin" if k == 2 else "axis",
                  label=f"{abs(t2 - t1):.0f}°" if k == 2 else "")
        ins.anchor("ring", centroid(f"{o} and not polymer and {ring}"))
        ins.anchor("amine", centroid(f"{o} and not polymer and name N24"))
        ins.anchor("indazole", centroid(f"{o} and not polymer and name C15+C16+C17+C26+C27+N29+N30+C31+C32"))
        for r, _atoms, name in MEK_PARTNERS[k]:
            ins.anchor(f"res:{name}", centroid(f"{o} and resi {r} and not name N+C+O+CA"))
        for a, b in hb_xyz[k]:
            ins.line(a, b)
        ins.notes = {"rep": R[k]["id"], "torsion_C17_O18_C19_C20": R[k]["torsion"], "turn_between_shown": abs(t2 - t1),
                     "median_torsion_iid_members": R[k]["median_torsion_iid_members"],
                     "n_iid_members": R[k]["n_iid_members"], "partners_A": R[k]["partners_A"],
                     "frac_partners_iid_members": R[k]["frac_partners"], "uniprot_offset": UNIPROT_OFFSET["mek1"]}
        ghost = [] if k == 1 else [(f"p1 and not polymer and {ring}", "sticks", "ghost")]
        for j in ("p1", "p2"):
            (cmd.enable if j == o or (k == 2 and j == "p1") else cmd.disable)(j)
        png = render(ins.stem, view, ins.size,
                     under=[(f"{o} and {shown[k]}", "sticks", "sage")], under_alpha=0.75,
                     ghost=ghost,
                     top=[(f"{o} and not polymer", "sticks", "el:slate"), (f"{o} and not polymer and {ring}", "sticks", "el:gold")],
                     extra=hb[k])
        done.append((ins, png))
    # one crop for both, so the pair lines up
    boxes = [st.crop_box(png, pad=24) for _ins, png in done]
    union = (min(b[0] for b in boxes), min(b[1] for b in boxes), max(b[2] for b in boxes), max(b[3] for b in boxes))
    for ins, png in done:
        ins.finish(view, png, box=union)
    cmd.enable("p1")
    cmd.enable("p2")


def p38_sb203580(S: dict) -> None:
    """1a9u: whole p38α with SB203580 (basin 1), and the i.i.d. members of basin 1 (selection.json) superposed on the
    pocket around the representative: the spread of the pose in the model's own draws."""
    from scripts.progress_report.confornet_accuracy import relocate

    reset()
    B = S["1a9u"]["basins"][0]
    load(rep_cif(S, "1a9u", 1), "p1")
    pocket = pocket_resi("p1")
    members = [m for m in B["members"] if m["method"] == "iid" and m["id"] != B["rep"]["id"]]
    names = []
    for i, m in enumerate(members):
        load(relocate(m["cif"]), f"m{i}")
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
    ins.notes = {"rep": B["rep"]["id"]}
    ins.finish(view, png)
    # spread: per-atom spread of the ligand over the members
    L = np.stack([xyz(f"{n} and not polymer") for n in names] + [xyz("p1 and not polymer")])
    atom_names = [a.name for a in cmd.get_model("p1 and not polymer").atom]
    sd = np.linalg.norm(L.std(0), axis=1)
    k = int(np.argmax(sd))
    pk = L[:, k, :]
    u = np.linalg.svd(pk - pk.mean(0))[2][0]
    proj = (pk - pk.mean(0)) @ u
    lo, hi = pk.mean(0) + proj.min() * u, pk.mean(0) + proj.max() * u
    for n in names:
        cmd.enable(n)
    ins = Inset("1a9u_spread", (900, 760))
    ins.arrow(lo, hi, both=True, label="pose spread")
    ins.notes = {"n_poses": len(names) + 1, "n_iid_members": len(names) + 1, "members": [m["id"] for m in members],
                 "rep": B["rep"]["id"], "spread_atom": atom_names[k], "spread_atom_range_A": float(proj.max() - proj.min()),
                 "rms_spread_A": float(np.sqrt((L.std(0) ** 2).sum(1).mean())),
                 "sd_by_atom_A": {a: float(v) for a, v in zip(atom_names, sd)}, "uniprot_offset": UNIPROT_OFFSET["1a9u"]}
    cmd.set("stick_radius", 0.3)
    pocket_inset(ins, "p1", "p1 and not polymer", keep=L.reshape(-1, 3), offset=UNIPROT_OFFSET["1a9u"], flat=(lo, hi),
                 ghost=[(f"{n} and not polymer", "sticks", "ghost") for n in names],
                 top=[("p1 and not polymer", "sticks", "el:slate")], label_also=[106, 32],
                 n_labels=0, zoom=4.5)


# ------------------------------------------------------------------------------------------ EF-Tu
#: EF-Tu (model numbering; Thermus crystal numbering = model + 2): domains, the effector region (switch I, model 45-61
#: = Thermus 47-63) and its C-terminal half that refolds into the GDP-form beta-hairpin (model 54-61 = Thermus 56-63).
EFTU_DOM = {"I": (1, 210), "II": (211, 310), "III": (311, 403)}
EFTU_EFFECTOR, EFTU_HAIRPIN = (45, 61), (54, 61)
EFTU_STATES = _REPO / "cache/eftu_states"
#: What places a structure along the swing (``_eftu_measure``): the representative of the half-open and open regions
#: is the draw nearest the region's medians of these (each over its interquartile range).
EFTU_SWING = ("theta_I_deg_vs_1EXM", "d_I_II_A")


def _eftu_crystal(pid: str) -> dict:
    """{model residue: {atom: xyz}} of chain A of an EF-Tu crystal, residues mapped to the model by sequence alignment."""
    import gemmi

    seq_st = gemmi.read_structure(str(sorted((LIVE / "cryptic/iid").glob("checkpoints/step_*/structures/r000_w000.cif"))[0]))
    model_seq = gemmi.one_letter_code([r.name for r in seq_st[0]["A"]])
    st = gemmi.read_structure(str(EFTU_STATES / f"{pid}.cif"))
    st.setup_entities()
    st.remove_alternative_conformations()
    pol = st[0]["A"].get_polymer()
    xs = gemmi.one_letter_code([r.name for r in pol])
    al = gemmi.align_string_sequences(list(model_seq), list(xs), [])
    ga, gb = al.add_gaps(model_seq, 1), al.add_gaps(xs, 2)
    out, i, j = {}, 0, 0
    for a, b in zip(ga, gb):
        if a != "-" and b != "-":
            out[i + 1] = {at.name: np.array(at.pos.tolist()) for at in pol[j]}
        i += a != "-"
        j += b != "-"
    return out


def _eftu_measure(cif: str, refs: dict) -> dict:
    """Domain-I rotation relative to 1EXM after superposing domains II+III (degrees), Ca RMSD to 1TUI and 1EXM,
    domain I-II centroid distance, and the switch-I beta-hairpin hydrogen bonds (backbone N-O < 3.5 A between model
    53-58 and 59-62, both directions) of one EF-Tu structure."""
    import gemmi
    from scipy.spatial.transform import Rotation

    st = gemmi.read_structure(cif)
    d = {r.seqid.num: {a.name: np.array(a.pos.tolist()) for a in r} for r in st[0]["A"]}

    def ca(dd, ms):
        return np.array([dd[m]["CA"] for m in ms])

    def kabsch(P, Q):
        pc, qc = P.mean(0), Q.mean(0)
        U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
        D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
        Rm = Vt.T @ D @ U.T
        return Rm, qc - Rm @ pc

    def common(r, ms):
        return [m for m in ms if m in d and m in r and "CA" in d[m] and "CA" in r[m]]

    dI, d23 = range(EFTU_DOM["I"][0], EFTU_DOM["I"][1] + 1), range(EFTU_DOM["II"][0], EFTU_DOM["III"][1] + 1)
    out = {}
    ref = refs["1EXM"]
    c23, cI = common(ref, d23), common(ref, dI)
    Rm, tv = kabsch(ca(d, c23), ca(ref, c23))
    X = ca(d, cI) @ Rm.T + tv
    R2, _t2 = kabsch(X, ca(ref, cI))
    out["theta_I_deg_vs_1EXM"] = float(np.degrees(np.linalg.norm(Rotation.from_matrix(R2).as_rotvec())))
    for pid, r in refs.items():
        c = common(r, d.keys())
        Rm, tv = kabsch(ca(d, c), ca(r, c))
        out[f"ca_rmsd_{pid}_A"] = float(np.sqrt(((ca(d, c) @ Rm.T + tv - ca(r, c)) ** 2).sum(1).mean()))
        out[f"n_ca_{pid}"] = len(c)
    cen = {k: ca(d, [m for m in range(a, b + 1) if m in d]).mean(0) for k, (a, b) in EFTU_DOM.items()}
    out["d_I_II_A"] = float(np.linalg.norm(cen["I"] - cen["II"]))
    n = 0
    for i in range(53, 59):
        for j in range(59, 63):
            if abs(i - j) >= 3:
                n += int(np.linalg.norm(d[i]["N"] - d[j]["O"]) < 3.5) + int(np.linalg.norm(d[j]["N"] - d[i]["O"]) < 3.5)
    out["hairpin_hbonds"] = n
    out["rg_ca_A"] = float(np.sqrt(((ca(d, sorted(d)) - ca(d, sorted(d)).mean(0)) ** 2).sum(1).mean()))
    return out


def eftu_states() -> dict:
    """The structure shown for each region of the EF-Tu swing (basin_fes_by_method.REGIONS["cryptic"]), from the i.i.d.
    cell's draws. Compact: the draw nearest the median of the region's draws on the map (pocket RMSD, Rg; each over
    the map's span). Half-open and open: every draw is measured (``_eftu_measure``) and the one nearest the region's
    medians of EFTU_SWING is shown, in the half-open region among the draws whose switch I forms the beta-hairpin (at
    least 4 of its backbone hydrogen bonds), the GDP-form fold of that region."""
    from scripts.progress_report.basin_fes_by_method import REGIONS, in_region

    T = Terminal(LIVE / "cryptic/iid")
    B = json.loads((_REPO / "outputs/analysis/basin_fes/cryptic.json").read_text())
    xy = np.stack([T.col(B["cv_x"]), T.col(B["cv_y"])], 1)
    span = np.array([B["x"][1] - B["x"][0], B["y"][1] - B["y"][0]])
    refs = {pid: _eftu_crystal(pid) for pid in ("1EXM", "1TUI")}
    out = {}
    for name, r in REGIONS["cryptic"].items():
        rows = np.flatnonzero(in_region(xy, r))
        info = {"n_iid": int(len(rows)), "n_draws": int(len(xy)), "median_cv": np.median(xy[rows], 0).tolist()}
        if name == "compact":  # 99.98% of the draws: the medians alone, and the rows nearest them
            d = np.linalg.norm((xy[rows] - np.median(xy[rows], 0)) / span, axis=1)
            cand = rows[np.argsort(d)[:40]]
        else:
            cand = rows
        meas = {int(i): _eftu_measure(T.cif(int(i), "eftu_tmp"), refs) for i in cand}
        ok = np.array([name != "half_open" or meas[int(i)]["hairpin_hbonds"] >= 4 for i in cand])
        if name == "compact":  # nearest the median of the region on the map
            d = np.linalg.norm((xy[cand] - np.median(xy[rows], 0)) / span, axis=1)
        else:  # every draw measured: nearest the region's medians of the swing (rotation, domain I-II distance)
            S_ = np.array([[meas[int(i)][k] for k in EFTU_SWING] for i in cand])
            iqr = np.maximum(np.subtract(*np.percentile(S_, [75, 25], axis=0)), 1e-6)
            d = np.linalg.norm((S_ - np.median(S_, 0)) / iqr, axis=1)
        row = int(cand[int(np.argmin(np.where(ok, d, np.inf)))])
        info.update({"cif": T.cif(row, f"eftu_{name}"), "ident": T.ident(row), "rep": meas[row]})
        if name != "compact":  # every draw of the region measured
            info.update({"frac_hairpin_ge4": float(np.mean([meas[int(i)]["hairpin_hbonds"] >= 4 for i in cand])),
                         "median_measures": {k: float(np.median([meas[int(i)][k] for i in cand]))
                                             for k in meas[row] if isinstance(meas[row][k], float)}})
        out[name] = info
    (STRUCT / "eftu_tmp.cif").unlink(missing_ok=True)
    return out


def eftu(S: dict) -> None:
    """The three regions of the EF-Tu swing (``eftu_states``), superposed on domains II+III: domain I in gold swings
    away from them; the effector region in slate (in the half-open and open forms its beta-hairpin)."""
    reset()
    E = eftu_states()
    obj = {"compact": "e1", "half_open": "e2", "open": "e3"}
    for name, o in obj.items():
        load(E[name]["cif"], o)
    dom1, dom23 = "resi 1-210", "resi 211-403"
    for o in ("e2", "e3"):
        fit(f"{o} and {dom23}", f"e1 and {dom23}")
    c1 = {o: centroid(f"{o} and name CA and {dom1}") for o in obj.values()}
    cmd.orient("e1 and polymer")
    in_plane(c1["e1"], c1["e3"])
    cmd.zoom("e1 or e3", 2)
    view = cmd.get_view()
    for o in obj.values():
        cmd.create(f"srf_{o}", f"{o} and polymer")
    eff = f"resi {EFTU_EFFECTOR[0]}-{EFTU_EFFECTOR[1]}"
    hp = f"resi {EFTU_HAIRPIN[0]}-{EFTU_HAIRPIN[1]}"
    stems = {"compact": "eftu_b1", "half_open": "eftu_half", "open": "eftu_open"}
    for name, o in obj.items():
        for j in obj.values():
            (cmd.enable if j in (o, "e1") else cmd.disable)(j)
        ins = Inset(stems[name], (900, 760))
        ghost = [] if o == "e1" else [(f"e1 and {dom1}", "cartoon", "ghost")]
        png = render(ins.stem, view, ins.size, halo=[f"srf_{o}"], ghost=ghost,
                     top=[(f"{o} and {dom23}", "cartoon", "sage"), (f"{o} and {dom1}", "cartoon", "gold"),
                          (f"{o} and {eff}", "cartoon", "slate")])
        ins.anchor("domI", c1[o])
        ins.anchor("domII", centroid(f"{o} and name CA and resi 211-310"))
        ins.anchor("domIII", centroid(f"{o} and name CA and resi 311-403"))
        ins.anchor("effector", centroid(f"{o} and name CA and {eff}"))
        ins.anchor("hairpin", centroid(f"{o} and name CA and {hp}"))
        if o != "e1":
            ins.arrow(c1["e1"], c1[o], rad=-0.25, label="domain I swing")
        ins.notes = {**E[name], "domI_centroid_shift_A": float(np.linalg.norm(c1[o] - c1["e1"])), "thermus_offset": 2}
        ins.finish(view, png)


# ------------------------------------------------------------------------------------------ p38alpha, two pockets
#: p38alpha (model numbering; UniProt = model + 3): Trp197 (model 194), the gate Tyr35 (model 32). Trp197 is in its
#: closed rotamer (crystals with an empty lipid site, chi1 about -75 deg) when chi1 lies in P38_W197_CLOSED.
P38_W197, P38_Y35 = 194, 32
P38_W197_CLOSED = (-120.0, -30.0)


def p38_rare(t: str, cvy_below: float | None = None, cvx_below: float | None = None, closed_trp: bool = False) -> dict:
    """The i.i.d. draws of a rare p38alpha state (4-FPP within 3 A of a crystal pose: of its lipid-site pose,
    ``cvy_below``, or of its ATP-site pose, ``cvx_below``) and the one shown: nearest the median of the draws on the map
    (each axis over the map's span); with ``closed_trp`` among the draws whose Trp197 is in the closed rotamer. Also the
    Trp197 chi1 of every draw."""
    T = Terminal(LIVE / f"{t}/iid")
    B = json.loads((_REPO / f"outputs/analysis/basin_fes/{t}.json").read_text())
    xy = np.stack([T.col(B["cv_x"]), T.col(B["cv_y"])], 1)
    m = np.ones(len(xy), bool)
    if cvy_below is not None:
        m &= xy[:, 1] < cvy_below
    if cvx_below is not None:
        m &= xy[:, 0] < cvx_below
    rows = np.flatnonzero(m)
    idx = T.atom_index()
    w = chi1(T.coords(rows), idx, "A", P38_W197)
    closed = (w > P38_W197_CLOSED[0]) & (w < P38_W197_CLOSED[1])
    span = np.array([B["x"][1] - B["x"][0], B["y"][1] - B["y"][0]])
    d = np.linalg.norm((xy[rows] - np.median(xy[rows], 0)) / span, axis=1)
    j = int(np.argmin(np.where(closed, d, np.inf) if closed_trp and closed.any() else d))
    row = int(rows[j])
    return {"cif": T.cif(row, f"{t}_rare"), "ident": T.ident(row), "n_iid": int(len(rows)), "n_draws": int(len(xy)),
            "trp197_chi1_rep": float(w[j]), "trp197_closed": int(closed.sum()),
            "trp197_chi1_all": [round(float(v), 1) for v in w], "median_cv": np.median(xy[rows], 0).tolist()}


def p38_trp197_flip(t: str, every: int = 50) -> dict:
    """Trp197 chi1 over every ``every``-th i.i.d. draw of ``t``: the share outside the closed rotamer (3HVC-like)."""
    T = Terminal(LIVE / f"{t}/iid")
    rows = np.arange(0, len(T.round), every)
    idx = T.atom_index()
    keys = [idx[("A", P38_W197, n)] for n in ("N", "CA", "CB", "CG")]
    C = _member(T.path, "coords.npy")
    P = np.stack([np.asarray(C[rows, k], dtype=float) for k in keys], 1)  # (n, 4, 3)
    w = np.array([dihedral(*p) for p in P])
    closed = (w > P38_W197_CLOSED[0]) & (w < P38_W197_CLOSED[1])
    return {"n": int(len(rows)), "every": every, "frac_open_rotamer": float(1 - closed.mean()),
            "median_chi1_open": float(np.median(w[~closed])) if (~closed).any() else None,
            "median_chi1_closed": float(np.median(w[closed]))}


def _p38_pair(t: str, cifs: dict[int, str], ligs: dict[str, str], notes: dict[int, dict]) -> None:
    """Two states of a p38α two-site system, whole protein, the ligand(s) as blobs; in state 2 arrows follow each
    ligand from where it sits in state 1 (grey)."""
    reset()
    load(cifs[1], "p1")
    load(cifs[2], "p2")
    fit("p2 and polymer and resi 1-350", "p1 and polymer and resi 1-350")
    atp = centroid("p1 and name CA and resi 50+106")
    lip = centroid(f"p1 and name CA and resi {P38_W197}+243")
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
        ghost = [] if k == 1 else [(f"p1_{r}", "surface", "ghost") for r in ligs]
        top = [(f"{o} and polymer", "cartoon", "sage")] + [(f"{o}_{r}", "surface", col) for r, col in ligs.items()]
        png = render(ins.stem, view, ins.size, halo=[f"srf_{o}"], ghost=ghost, top=top)
        for r in ligs:
            ins.anchor(f"{r}", centroid(f"{o}_{r}"))
        ins.anchor("atp_site", atp)
        ins.anchor("lipid_pocket", lip)
        ins.anchor("Trp197", centroid(f"{o} and resi {P38_W197} and not name N+C+O+CA"))
        if k == 1 and len(ligs) == 1:
            ins.mark(centroid("p2_GG5"), 5.0, "lipid pocket (empty)")
        if k == 2:
            for r in ligs:
                ins.arrow(centroid(f"p1_{r}"), centroid(f"p2_{r}"), rad=-0.35 if r == "GG5" else 0.35,
                          label=r, kind="relocation")
        ins.notes = {"where": where, **notes.get(k, {})}
        ins.finish(view, png)


def p38_two_site(S: dict) -> None:
    """4-FPP alone: basin 1 (map representative) and the lipid-pocket state from its i.i.d. draws (``p38_rare``, Trp197
    closed as in 66 of the 69), with a close-up of that pocket; SB203580 + 4-FPP: basin 1 and the swap from its i.i.d.
    draws (4-FPP in the ATP site)."""
    gg = p38_rare("p38_gg5", cvy_below=3.0, closed_trp=True)
    _p38_pair("p38_gg5", {1: rep_cif(S, "p38_gg5", 1), 2: gg["cif"]}, {"GG5": "slate"},
              {1: {"rep": S["p38_gg5"]["basins"][0]["rep"]["id"]}, 2: {k: v for k, v in gg.items() if k != "cif"}})
    sw = p38_rare("p38_sb2_gg5", cvx_below=3.0)
    flip = p38_trp197_flip("p38_sb2_gg5")
    _p38_pair("p38_sb2_gg5", {1: rep_cif(S, "p38_sb2_gg5", 1), 2: sw["cif"]}, {"GG5": "slate", "SB2": "gold"},
              {1: {"rep": S["p38_sb2_gg5"]["basins"][0]["rep"]["id"], "trp197_flip_iid": flip},
               2: {k: v for k, v in sw.items() if k != "cif"}})
    # the lipid pocket holding 4-FPP (the lipid-pocket state of the 4-FPP system), in section
    reset()
    load(gg["cif"], "p2")
    cmd.set("stick_radius", 0.3)
    ins = Inset("p38_gg5_lipid", (900, 760))
    lig = "p2 and not polymer and resn GG5"
    ins.notes = {"uniprot_offset": UNIPROT_OFFSET["p38"], "trp197_chi1": gg["trp197_chi1_rep"], "ident": gg["ident"]}
    pocket_inset(ins, "p2", lig, keep=xyz(lig), offset=UNIPROT_OFFSET["p38"],
                 top=[(lig, "sticks", "el:slate"), (f"p2 and resi {P38_W197} and not name N+C+O", "sticks", "gold")],
                 label_also=[P38_W197], n_labels=2, zoom=5.0)


def p38_apo(S: dict) -> None:
    """Ligand-free p38α: the ATP site in its two shapes (map representatives), in section. SB203580 from the 1a9u
    basin, superposed on the site, marks where a ligand sits; the two shapes differ in the Tyr35 (model Tyr32)
    chi1 rotamer."""
    reset()
    load(rep_cif(S, "p38_apo", 1), "p1")
    load(rep_cif(S, "p38_apo", 2), "p2")
    load(rep_cif(S, "1a9u", 1), "ref")
    site = "resi 28-36+48-50+70+81-83+101-110+165-170"
    fit(f"p2 and polymer and {site}", f"p1 and polymer and {site}")
    fit(f"ref and polymer and {site}", f"p1 and polymer and {site}")
    y = P38_Y35
    oh ={k: centroid(f"{o} and resi {y} and name OH") for k, o in ((1, "p1"), (2, "p2"))}
    ref_oh = centroid(f"ref and resi {y} and name OH")
    chis = {k: dihedral(*(centroid(f"{o} and resi {y} and name {n}") for n in ("N", "CA", "CB", "CG")))
            for k, o in ((1, "p1"), (2, "p2"))}
    loop = "resi 28-33 and name CA"  # Gly-rich loop (UniProt 31-36)
    hinge = "resi 104-107 and name CA"
    lig = xyz("ref and not polymer")
    lig_c = lig.mean(0)
    notes = {"reps": {k: S["p38_apo"]["basins"][k - 1]["rep"]["id"] for k in (1, 2)},
             "tyr35_chi1": chis, "tyr35_OH_from_1a9u_A": {k: float(np.linalg.norm(oh[k] - ref_oh)) for k in (1, 2)},
             "tyr35_OH_shift_A": float(np.linalg.norm(oh[2] - oh[1])),
             "glyloop_ca_rmsd_b2_vs_b1_A": float(np.sqrt(((xyz(f"p2 and {loop}") - xyz(f"p1 and {loop}")) ** 2).sum(1).mean())),
             "glyloop_to_hinge_A": {k: float(np.linalg.norm(xyz(f"{o} and {loop}").mean(0) - xyz(f"{o} and {hinge}").mean(0)))
                                    for k, o in ((1, "p1"), (2, "p2"))},
             "uniprot_offset": UNIPROT_OFFSET["p38"]}
    keep = np.vstack([lig, xyz(f"p1 and resi {y} and not name N+C+O"), xyz(f"p2 and resi {y} and not name N+C+O")])
    cmd.disable("ref")
    cmd.set("stick_radius", 0.3)
    for k, o in ((1, "p1"), (2, "p2")):
        for j in ("p1", "p2"):
            (cmd.enable if j == o else cmd.disable)(j)
        cmd.enable("ref")
        ins = Inset(f"p38_apo_b{k}", (900, 760))
        ghost = [("ref and not polymer", "sticks", "ghost")]
        if k == 2:
            ghost.append((f"p1 and resi {y} and not name N+C+O", "sticks", "ghost"))
            ins.arrow(oh[1], oh[2], rad=0.4, label="Tyr35 swings")
        ins.anchor("Tyr35", centroid(f"{o} and resi {y} and not name N+C+O+CA"))
        ins.anchor("ligand_site", lig_c)
        ins.notes = dict(notes)
        pocket_inset(ins, o, "ref and not polymer", keep=keep, offset=UNIPROT_OFFSET["p38"], flat=(oh[1], oh[2]),
                     ghost=ghost, top=[(f"{o} and resi {y} and not name N+C+O", "sticks", "gold")],
                     label_also=[50, 106], n_labels=0, zoom=4.5, lining_sel="ref and not polymer")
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


#: Src (model numbering; chicken c-Src = model + 81): the elements the tour measures, as Ca ranges, and the side chains
#: (centroid displacement). The arrows of each stop follow the elements that move there (SRC_ARROWS, four times the
#: displacement of their Ca centroid); alphaC moves by less than 0.6 A at both stops and is drawn as a landmark only.
SRC_SEGS = {"αC": "221-240", "Asp413–Ala418": "332-337", "A-loop 419–434": "338-353", "pre-αC loop": "216-219",
            "Gly-rich loop": "192-200", "DFG": "323-325"}
SRC_SIDE = {"Gln420": 339, "Tyr416": 335, "Phe405": 324, "Asp413": 332, "Thr417": 336}
SRC_ARROWS = {"A": ("Asp413–Ala418",), "C": ("pre-αC loop", "Gly-rich loop")}
SRC_CORE = "resi 186-220+241-320+354-440"  # the state-RMSD alignment set: the kinase core without αC and A-loop
SRC_NEAR = 15  # structures nearest each stop over which the tour's shifts are averaged


def _src_shifts(o: str, ref: str) -> dict:
    """Ca RMSD and Ca-centroid shift of each SRC_SEGS element, and side-chain centroid shift of each SRC_SIDE
    residue, of object ``o`` against ``ref`` (both already superposed on the kinase core)."""
    out = {}
    for n, r in SRC_SEGS.items():
        a, b = xyz(f"{o} and name CA and resi {r}"), xyz(f"{ref} and name CA and resi {r}")
        out[n] = {"ca_rmsd": float(np.sqrt(((a - b) ** 2).sum(1).mean())),
                  "centroid": float(np.linalg.norm(a.mean(0) - b.mean(0)))}
    for n, r in SRC_SIDE.items():
        sel = f"resi {r} and not name N+C+O+CA"
        out[n] = {"sidechain_centroid": float(np.linalg.norm(centroid(f"{o} and {sel}") - centroid(f"{ref} and {sel}")))}
    return out


def src_tour(S: dict) -> None:
    """A walk across the Src surface drawn in the paper (OPES MetaD on the basin map): the tip of the pointed upper
    tongue (A), the minimum (B), the bottom of the lower lobe (C), each the saved structure nearest that point of
    the map. Each is superposed on the kinase core over a ghost of B, with αC in slate and the activation loop in
    gold; arrows follow what moves at that stop (SRC_ARROWS), four times the displacement of its Ca centroid. The
    shifts are also averaged over the SRC_NEAR structures nearest each stop (notes ``near``)."""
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
    pick, near = {}, {}
    for k, pt in stops.items():
        d = np.array([np.linalg.norm((np.array(c["cv"]) - np.array(pt)) / scale) for c in cand])
        order = np.argsort(d)
        pick[k] = cand[int(order[0])]
        near[k] = [cand[int(i)] for i in order[:SRC_NEAR]]
        print(f"  stop {k}: map point {np.round(10 * np.array(pt), 2)} A -> {pick[k]['method']} "
              f"{np.round(10 * np.array(pick[k]['cv']), 2)} A", flush=True)
    reset()
    for k in "ABC":
        load(pick[k]["cif"], f"s{k}")
    for k in "AC":
        fit(f"s{k} and {SRC_CORE}", f"sB and {SRC_CORE}")
    shift = {k: _src_shifts(f"s{k}", "sB") for k in "AC"}
    # the same against stop B's structure, averaged over the structures nearest stops A and C
    near_stats = {}
    for k in "AC":
        rows = []
        for i, c in enumerate(near[k]):
            load(c["cif"], f"n{i}")
            fit(f"n{i} and {SRC_CORE}", f"sB and {SRC_CORE}")
            rows.append(_src_shifts(f"n{i}", "sB"))
            cmd.delete(f"n{i}")
        near_stats[k] = {n: {q: [float(np.mean([r[n][q] for r in rows])), float(np.std([r[n][q] for r in rows]))]
                             for q in rows[0][n]} for n in rows[0]}
    region = "resi 190-245+318-356"
    cmd.orient(f"sB and {region} and polymer")
    in_plane(centroid("sB and name CA and resi 221-224"), centroid("sB and name CA and resi 237-240"))
    cmd.zoom(f"sB and {region} and polymer", 1.5)
    view = cmd.get_view()
    for k in "ABC":
        cmd.create(f"srf{k}", f"s{k} and polymer and resi 180-452")
    notes = {"method": TOUR_METHOD, "fmax": TOUR_FMAX, "shift_A": shift, "near": near_stats, "n_near": SRC_NEAR,
             "numbering": "chicken c-Src = model + 81",
             "stops": {k: {"map_point_A": [10 * float(v) for v in stops[k]], "cv_A": [10 * v for v in pick[k]["cv"]],
                           "method": pick[k]["method"], "step": pick[k]["step"], "cif": pick[k]["cif"]} for k in "ABC"}}
    moving = {"A": "resi 332-337", "C": "resi 216-219+192-200"}
    for k in "ABC":
        for j in "ABC":
            (cmd.enable if j == k or j == "B" else cmd.disable)(f"s{j}")
        ins = Inset(f"src_tour_{k}", (820, 760))
        ghost = [] if k == "B" else [("sB and resi 221-240+321-353" + ("+192-200+216-219" if k == "C" else ""),
                                      "cartoon", "ghost")]
        top = [(f"s{k} and polymer and resi 180-452", "cartoon", "sage"), (f"s{k} and resi 221-240", "cartoon", "slate"),
               (f"s{k} and resi 321-353", "cartoon", "gold"),
               (f"s{k} and resi 335 and not name N+C+O", "sticks", "gold_dark")]
        if k in moving:
            top.append((f"s{k} and {moving[k]}", "cartoon", "gold"))
        if k == "A":
            top.append(("sA and resi 339 and not name N+C+O", "sticks", "gold_dark"))
            ghost.append(("sB and resi 339 and not name N+C+O", "sticks", "ghost"))
        png = render(ins.stem, view, ins.size, halo=[f"srf{k}"], ghost=ghost, top=top)
        ins.anchor("Tyr416", centroid(f"s{k} and resi 335 and not name N+C+O+CA"))
        ins.anchor("Gln420", centroid(f"s{k} and resi 339 and not name N+C+O+CA"))
        ins.anchor("seg413", centroid(f"s{k} and name CA and resi 332-337"))
        ins.anchor("preaC", centroid(f"s{k} and name CA and resi 216-219"))
        ins.anchor("glyloop", centroid(f"s{k} and name CA and resi 192-200"))
        ins.anchor("aC", centroid(f"s{k} and name CA and resi 221-240"))
        ins.anchor("Aloop", centroid(f"s{k} and name CA and resi 321-353"))
        for n in SRC_ARROWS.get(k, ()):
            r = SRC_SEGS[n]
            ins.arrow(centroid(f"sB and name CA and resi {r}"), centroid(f"s{k} and name CA and resi {r}"), scale=4.0,
                      label=n)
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


TARGETS = {"src_tour": src_tour, "chignolin": chignolin, "mek1": mek1, "1a9u": p38_sb203580, "cryptic": eftu,
           "p38_two_site": p38_two_site, "p38_apo": p38_apo, "confornet": confornet}


def main() -> None:
    global cmd
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=None)
    from scripts.progress_report.mbar_weights import add_estimator_args

    add_estimator_args(ap)
    args = ap.parse_args()
    LOAD_KW.update(estimator=args.estimator, normalization=args.normalization, bias_timing=args.bias_timing)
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

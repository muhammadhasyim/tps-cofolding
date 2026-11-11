"""Draw one case-study figure (``case_figures figure``): the leader-line layout of the paper's target pages, built on
the states, strings and transition states of ``landscape_states``.

Layout (``figure*``, one row PAGE_W wide; ``draw_row``):

* left: the pooled landscape (``display_surface``), the route's string, the marks, a colour bar above it;
* middle: one structure inset per mark on the route, in path order, in one row (up to two) or a two-row grid, each
  carrying its mark (a numbered circle for a state, a red double dagger for a transition state, a dotted circle for an
  intermediate on flat land) and its value in the corner (-ln p and population of a state; -ln p and the two heights
  of a transition state); leader lines run from each mark right to a gutter, up or down to a band above or below the
  grid, across and into the inset, with the fewest crossings;
* right: -ln p along the route (plateaus shaded), and under it the energetics of the structures along the route
  (AMARO energy for protein-only systems, AMBER repulsion per residue for complexes; median and interquartile band of
  the scored draws within R_E bins of each point).

Fonts: Computer Modern (``cmr10``, TeX encoding, with the ``cm`` math set), as in the LaTeX text.
"""
from __future__ import annotations

import json
import re
from itertools import permutations
from pathlib import Path

import numpy as np

from scripts.paper.energy_zero import KJ_PER_KCAL, zeroed_kcal
from scripts.paper.landscape_states import OUT as LS

REPO = Path(__file__).resolve().parents[2]
INS = REPO / "outputs/analysis/paper_insets"
ENER = REPO / "outputs/analysis/energetics_freeze_20261020"
FIGS = REPO / "outputs/analysis/case_figures"
PAGE_W = 6.75  # in, the text width: fonts print at the sizes below
#: Font sizes (pt).
FS = {"tick": 7.5, "label": 8.0, "head": 8.0, "glyph": 8.0, "title": 10.0, "inset": 7.5, "legend": 7.0, "cbar": 7.5}
INK = "#26332a"
ARROW = "#8a6418"
TS_RED = "#b3261e"
JUNCTION_BINS = 3.0  # a path whose first image is this close to an earlier one leaves it there
EXT_DASH = (0, (2.2, 1.3))  # a string continued past its last state to a point that is not a state
PATH_COLOURS = [INK, "#e07b00", "#a6249a", "#0b6fa8", "#2e8b3d", "#c9a400"]  # independent paths of a route, the first in ink
PLATEAU = "#ecdfb4"
CAP = 16.0
CAP_ONE = 30.0  # the colour scale of a target sampled by one cell (Runs N' Poses), drawn over its full extent
R_E = 2.5  # bins
MIN_ARROW_FRAC = 0.07  # of the inset width
TITLE = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "kinase": "Src kinase", "cryptic": "EF-Tu",
         "1a9u": "p38α–SB203580 (1A9U)", "p38_gg5": "p38α + 4-FPP", "p38_sb2_gg5": "p38α + SB203580 + 4-FPP",
         "p38_apo": "p38α, no ligand", "rnp_8a3a_kyr": "8A3A / KYR", "rnp_8c3u_t9c": "8C3U / T9C",
         "rnp_8cjg_uv3": "8CJG / UV3"}
PROTEIN_ONLY = {"chignolin", "kinase", "cryptic", "p38_apo"}
#: Residue labels shown in the first inset of a figure (anchor name -> text).
LABELS = {"mek1": {"lab:FZC": "FZC", "lab:Ser194": "Ser194", "lab:Asn195": "Asn195", "lab:Ser150": "Ser150",
                   "lab:Asp152": "Asp152"},
          "chignolin": {"lab:Tyr2": "Tyr2", "lab:Trp9": "Trp9"},
          "p38_apo": {"lab:Tyr35": "Tyr35", "lab:Lys53": "Lys53", "lab:Met109": "Met109"},
          "cryptic": {"lab:I": "I", "lab:II": "II", "lab:III": "III"},
          "1a9u": {"lab:SB203580": "SB203580"}, "p38_gg5": {"lab:4-FPP": "4-FPP"},
          "p38_sb2_gg5": {"lab:SB203580": "SB203580", "lab:4-FPP": "4-FPP"}}


#: Figure 1's typeface: CMU Serif (Computer Modern with Unicode: en dash, angstrom, degree and Greek set directly) with
#: its bold for panel letters, and Computer Modern for mathematics.
BOLD_FONT = Path.home() / ".local/share/fonts/cmu/cmunbx.otf"


def bold(size: float = 10.0):
    """Font properties of a panel letter (Figure 1's bold)."""
    from matplotlib import font_manager

    return font_manager.FontProperties(fname=str(BOLD_FONT), size=size) if BOLD_FONT.is_file() else \
        font_manager.FontProperties(family="serif", weight="bold", size=size)


def style(plt) -> None:
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm", "axes.unicode_minus": False,
        "axes.formatter.use_mathtext": True, "font.size": 7, "axes.linewidth": 0.5, "xtick.major.width": 0.5,
        "ytick.major.width": 0.5, "xtick.major.size": 2.2, "ytick.major.size": 2.2, "axes.edgecolor": INK,
        "text.color": INK, "xtick.color": INK, "ytick.color": INK, "axes.labelcolor": INK, "pdf.fonttype": 42})


def tex(s: str) -> str:
    """Text for CMU Serif, which holds the en dash, angstrom, degree, minus, times and Greek letters: unchanged."""
    return s


#: Axis names the progress page does not label.
CV_EXTRA = {"sucos_shape_pocket_qcov": "SuCOS to the training ligand", "ligand_rmsd_xtal": "ligand RMSD to crystal (Å)"}


def cv_label(cv: str, short: bool = False) -> str:
    from scripts.progress_report import paper_target_panels as ptp

    raw = ptp.CV_LABEL.get(cv, CV_EXTRA.get(cv, cv))
    if short:  # the y label of a compact row: no longer than its axis
        for a, b in ((", RMSD to holo", " RMSD"), ("ligand–pocket distance", "pocket distance"),
                     ("ligand-pocket distance", "pocket distance"), ("ligand RMSD to crystal", "ligand RMSD")):
            raw = raw.replace(a, b)
    return tex(raw).replace("$R_g$", r"$R_\mathrm{g}$")


def fmt_pop(p: float | None) -> str:
    if p is None or not np.isfinite(p) or p <= 0:
        return ""
    if p >= 0.01:
        return (f"{100 * p:.0f}" if p >= 0.1 else f"{100 * p:.1f}") + r"$\%$"
    e = int(np.floor(np.log10(p)))
    return rf"${p / 10 ** e:.1f}\times10^{{{e}}}$"


def num(v: float) -> str:
    return f"{max(v, 0.0):.1f}" if abs(v) < 0.05 else f"{v:.1f}"


# ---------------------------------------------------------------------------------------------------- data
def load(t: str, tag: str = "") -> dict:
    doc = json.loads((LS / f"{t}{tag}.json").read_text())
    S = dict(np.load(LS / f"{t}{tag}_surface.npz"))
    route = json.loads((LS / f"{t}{tag}_route.json").read_text())
    marks = {m["key"]: m for m in json.loads((LS / f"{t}{tag}_structures.json").read_text())["marks"]}
    return {"doc": doc, "S": S, "route": route, "marks": marks, "disp": display_surface(t), "iid_ess": iid_ess(t)}


IID_TAKEOVER = 1.0  # i.i.d. effective samples at which the drawn surface is half i.i.d.


def iid_ess(t: str) -> np.ndarray:
    """Effective i.i.d. draws per bin (zeros where the target has no i.i.d. cell)."""
    p = LS / f"{t}_m_iid_surface.npz"
    if not p.is_file():
        return np.zeros((len(np.load(LS / f"{t}_surface.npz")["xe"]) - 1,) * 2)
    R = np.load(p)
    return np.where(R["sup"].astype(bool), R["ess"], 0.0)


def display_surface(t: str, pre: str = "") -> np.ndarray:
    """The landscape drawn in the figures: every method's own surface (each 0 at the main minimum they share), mixed
    as densities with weights equal to their effective samples per bin, and the i.i.d. surface taking over smoothly
    where it holds draws (weight n/(n + IID_TAKEOVER), smoothed by the analysis kernel), because there its heights are
    exact while the reweighted ones can be off by tens (Appendix). States and transition states come from the
    analysis, not from this surface."""
    from scipy.ndimage import gaussian_filter

    num, den, iid = 0.0, 0.0, None
    for p in sorted(LS.glob(f"{t}{pre}_m_*_surface.npz")):
        m = p.name[len(f"{t}{pre}_m_"):-len("_surface.npz")]
        R = np.load(p)
        ok = R["sup"].astype(bool)
        pm = np.where(ok, np.exp(-np.nan_to_num(R["F"], nan=np.inf)), 0.0)
        e = np.where(ok, R["ess"], 0.0)
        num, den = num + e * pm, den + e
        if m == "iid":
            iid = (np.where(ok, R["F"], np.nan), e)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = -np.log(num / den)
    F[~np.isfinite(F)] = np.nan
    if iid is not None:
        Fi, e = iid
        a = gaussian_filter(e / (e + IID_TAKEOVER), 2.0)
        F = np.where(np.isfinite(Fi) & np.isfinite(F), a * Fi + (1 - a) * F, F)
    return F - np.nanmin(F)


def edge_of(doc: dict, pair) -> dict:
    return next(e for e in doc["edges"] if [e["from"], e["to"]] == list(pair))


def route_path(D: dict) -> dict:
    """The route on the plane: the strings of its steps in route direction (NaN between steps that do not join), the
    arc length along it (bins), where each mark sits, and the plateaus of the analysis in route coordinates.

    A step that does not join the previous one starts an independent path. If it leaves an earlier path (its first image
    within ``JUNCTION_BINS``), its arc length starts at that point: position is the distance walked from the route's
    start to get there, and no stretch counts twice. ``s`` then rises along each path, not along the whole array. A path
    with no such junction (another component) starts after a gap past everything drawn so far.

    ``ext`` flags the images of a step marked ``extension`` in the route: a string continued past its last state to a
    point that is not a state (chignolin's misfolded hairpin), drawn dashed."""
    doc, route, S = D["doc"], D["route"], D["S"]
    bx, by = S["xe"][1] - S["xe"][0], S["ye"][1] - S["ye"][0]
    P_all, F_all, s_all, ext_all, plateaus, retrace = [], [], [], [], [], []
    s0, last_end = 0.0, None
    anchors: list[float | None] = [None]
    for st in route["steps"]:
        e = edge_of(doc, st["edge"])
        P, f = np.array(e["string_xy"]), np.array(e["F"])
        if not st["forward"]:
            P, f = P[::-1], f[::-1]
        leaves = P[0]
        if "first_image" in st:  # a branch starts where it leaves the stretch an earlier path already walks
            leaves = P[max(st["first_image"] - 1, 0)]  # its last image on that stretch: this is the junction
            P, f = P[st["first_image"]:], f[st["first_image"]:]
        ds = np.concatenate([[0.0], np.cumsum(np.hypot(np.diff(P[:, 0]) / bx, np.diff(P[:, 1]) / by))])
        if last_end is not None and st["from"] != last_end:  # an independent path: from its junction, or after a gap
            earlier, s_earlier = np.array(P_all), np.array(s_all)
            d = np.hypot((earlier[:, 0] - leaves[0]) / bx, (earlier[:, 1] - leaves[1]) / by)
            joined = np.isfinite(d).any() and float(np.nanmin(d)) <= JUNCTION_BINS
            s0 = float(s_earlier[int(np.nanargmin(d))]) if joined else float(np.nanmax(s_earlier)) + 2.0
            anchors.append(s0 if joined else None)
            P_all.append([np.nan, np.nan])
            F_all.append(np.nan)
            s_all.append(s0)
            ext_all.append(False)
        L = ds[-1]
        if st.get("retrace"):  # the way back along a string to a branch point (eftu_complexes.continuous_route)
            retrace.append((s0, s0 + L))
        for pl in e.get("plateaus", []) if not st.get("retrace") else []:
            a, b = (pl["s0"], pl["s1"]) if st["forward"] else (1 - pl["s1"], 1 - pl["s0"])
            plateaus.append((s0 + a * L, s0 + b * L, pl["F_mean"]))
        P_all.extend(P.tolist())
        F_all.extend(f.tolist())
        s_all.extend((s0 + ds).tolist())
        ext_all.extend([bool(st.get("extension"))] * len(P))
        s0 += L
        last_end = st["to"]
    P, F, s = np.array(P_all), np.array(F_all), np.array(s_all)
    at = {}
    for k in route["order"]:
        m = D["marks"].get(k)
        if m is None:
            continue
        d = np.hypot((P[:, 0] - m["xy"][0]) / bx, (P[:, 1] - m["xy"][1]) / by)
        if np.nanmin(d) <= 2.0:  # a mark off every string (an island state) has no place on the profile
            at[k] = float(s[int(np.nanargmin(d))])
    return {"xy": P, "F": F, "s": s, "at": at, "plateaus": plateaus, "retrace": retrace, "anchors": anchors, "bins": (bx, by),
            "ext": np.array(ext_all, dtype=bool)}


def height_on_route(path: dict, xy) -> float:
    """-ln p at the route image nearest ``xy``: ``s`` is not one rising axis when a route has branches."""
    bx, by = path["bins"]
    return float(path["F"][int(np.nanargmin(np.hypot((path["xy"][:, 0] - xy[0]) / bx, (path["xy"][:, 1] - xy[1]) / by)))])


def independent_paths(path: dict) -> list[np.ndarray]:
    """Index arrays of the route's independent paths: the stretches between the breaks ``route_path`` leaves."""
    ok = np.isfinite(path["xy"]).all(axis=1)
    edges = np.flatnonzero(np.diff(np.concatenate([[False], ok, [False]]).astype(int)))
    return [np.arange(a, b) for a, b in zip(edges[::2], edges[1::2])]


def draw_paths_on_plane(ax, path: dict, lw: float = 0.75, halo: float = 2.4, zorder: float = 4.0) -> None:
    """The route's strings on a landscape, each independent path in its own colour over a white halo; a stretch
    continued past the last state (``ext``) dashed."""
    ax.plot(path["xy"][:, 0], path["xy"][:, 1], color="white", lw=halo, solid_capstyle="round", zorder=zorder)
    ext = path.get("ext", np.zeros(len(path["xy"]), dtype=bool))
    for k, idx in enumerate(independent_paths(path)):
        xy = path["xy"][idx]
        for part, ls in ((~ext[idx], "-"), (ext[idx], EXT_DASH)):
            if part.any():
                ax.plot(np.where(part, xy[:, 0], np.nan), np.where(part, xy[:, 1], np.nan), color=PATH_COLOURS[k % len(PATH_COLOURS)],
                        lw=lw, ls=ls, zorder=zorder + 1)


def mark_paths_on_profile(ax_top, path: dict, *others, fontsize: float | None = None) -> None:
    """With several independent paths: each in its colour on the -ln p profile, leaving its parent path at the junction,
    with a tag in that colour inside the top of the panel ("path 1", then "2", "3", ...; tags keep apart). A path with no
    junction (another component) is set off by a thin rule on every panel that shares the route's axis."""
    from matplotlib import patheffects as pe

    paths = independent_paths(path)
    if len(paths) < 2:
        return
    s, F = np.asarray(path["s"], dtype=float), np.asarray(path["F"], dtype=float)
    size = FS["legend"] - 1.3 if fontsize is None else fontsize
    lo, hi = float(np.nanmin(s)), float(np.nanmax(s))
    wanted = {k: (0.5 * (s[idx[0]] + s[idx[-1]]) - lo) / max(hi - lo, 1e-9) for k, idx in enumerate(paths)}
    order = sorted(wanted, key=wanted.get)
    width = {k: 0.17 if k == 0 else 0.05 for k in wanted}
    spots: dict[int, float] = {}
    last_k = None
    for k in order:
        spots[k] = wanted[k] if last_k is None else max(wanted[k], spots[last_k] + 0.5 * (width[last_k] + width[k]))
        last_k = k
    excess = spots[order[-1]] + 0.5 * width[order[-1]] - 0.99
    if excess > 0:  # squeeze from the right so no tag leaves the panel
        limit = 0.99
        for k in reversed(order):
            spots[k] = min(spots[k], limit - 0.5 * width[k])
            limit = spots[k] - 0.5 * width[k]
    anchors = path.get("anchors") or [None] * len(paths)
    for k, idx in enumerate(paths):
        colour = PATH_COLOURS[k % len(PATH_COLOURS)]
        ax_top.plot(s[idx], F[idx], color=colour, lw=1.0, zorder=2.5)
        ax_top.text(spots[k], 0.985, "path 1" if k == 0 else str(k + 1), transform=ax_top.transAxes, color=colour,
                    fontsize=size, ha="center", va="top", zorder=12,
                    path_effects=[pe.withStroke(linewidth=1.4, foreground="white")])
        if k and anchors[k] is None:
            for ax in (ax_top, *others):
                ax.axvline(s[idx[0]] - 1.0, color="0.72", lw=0.45, zorder=0.5)


def colour_paths_along(ax, path: dict, y: np.ndarray, lw: float = 1.0) -> None:
    """``y`` along each path after the first in that path's colour, so overlaid branches stay apart on an energy panel."""
    y = np.asarray(y, dtype=float)
    if len(y) != len(path["s"]):
        return
    for k, idx in enumerate(independent_paths(path)):
        if k:
            ax.plot(np.asarray(path["s"])[idx], y[idx], color=PATH_COLOURS[k % len(PATH_COLOURS)], lw=lw, zorder=3)


def path_bars(ax, path: dict) -> None:
    """A thin bar per path after the first along the bottom of a panel whose line colours already mean something else:
    which stretch of the axis belongs to which path."""
    paths = independent_paths(path)
    if len(paths) < 2:
        return
    s = np.asarray(path["s"], dtype=float)
    trans = ax.get_xaxis_transform()
    for k, idx in enumerate(paths):
        if k:
            y = 0.015 + 0.03 * (k - 1)
            ax.plot([s[idx[0]], s[idx[-1]]], [y, y], color=PATH_COLOURS[k % len(PATH_COLOURS)], lw=1.4, transform=trans,
                    solid_capstyle="butt", clip_on=False, zorder=4)


def plot_along(ax, path: dict, y: np.ndarray, **kw) -> None:
    """``y`` along the route, solid, with the stretches walked back to a branch point dashed and lighter and a stretch
    continued past the last state (``ext``) dashed."""
    s = np.asarray(path["s"], dtype=float)
    y = np.asarray(y, dtype=float)
    back = np.zeros(len(s), dtype=bool)
    inner = np.zeros(len(s), dtype=bool)
    for a, b in path.get("retrace", []):
        back |= (s >= a) & (s <= b)
        inner |= (s > a) & (s < b)
    ext = path.get("ext", np.zeros(len(s), dtype=bool))
    ext = ext if len(ext) == len(s) else np.zeros(len(s), dtype=bool)
    ax.plot(s, np.where(inner | ext, np.nan, y), **kw)
    if back.any():
        ax.plot(s, np.where(back, y, np.nan), **{**kw, "ls": (0, (2.5, 1.5)), "alpha": 0.6})
    if ext.any():
        ax.plot(s, np.where(ext, y, np.nan), **{**kw, "ls": EXT_DASH})


#: Restrained-AMBER route profiles (scripts/analysis/eftu_pooled_mbar/route_profile.py, 3 Nov 2026): heavy atoms
#: relaxed under 25 kJ/mol/A^2 positional restraints, then an unrestrained single point; medians within R_E of each
#: route point. Used for a complex instead of the frozen-coordinate ligand LJ once the profile is complete and
#: ``USE_ROUTE_AMBER`` is on (the user decides after seeing the profile).
ROUTE_AMBER = REPO / "outputs/analysis/route_amber_20261103"
USE_ROUTE_AMBER = True  # the user approved the MAP2K1-FZC profile on 3 Nov 2026


def route_amber(t: str, path: dict) -> dict | None:
    f = ROUTE_AMBER / f"{t}_profile.json"
    if not (USE_ROUTE_AMBER and f.is_file()):
        return None
    d = json.loads(f.read_text())
    if d.get("n_scored", 0) < d.get("n_listed", 1) or len(d["s"]) != len(path["s"]):
        return None  # still partial, or not this route
    lig = d["ligand"]
    med, q1, q3 = (np.array([np.nan if v is None else v for v in lig[k]], float) for k in ("med", "q1", "q3"))
    return {"kind": "amber_restrained", "med": med, "q1": q1, "q3": q3, "meta": {k: d.get(k) for k in
            ("k_restraint_kj_mol_A2", "k_per_point", "radius_bins", "n_scored", "n_listed", "heavy_atom_rmsd_A")}}


def energetics_along(t: str, D: dict, path: dict) -> dict | None:
    if t.startswith("rnp_"):
        from scripts.paper.rnp_energetics import profile

        return profile(t, D, path)
    from scripts.progress_report import paper_target_panels as ptp

    ra = route_amber(t, path)
    if ra is not None:
        return ra
    doc, S = D["doc"], D["S"]
    bx, by = S["xe"][1] - S["xe"][0], S["ye"][1] - S["ye"][0]
    rows = []
    for cell in sorted((ENER / t).glob("*")):
        if not (cell / "selection.npz").is_file():
            continue
        sel = np.load(cell / "selection.npz")
        names = [str(n) for n in sel["cv_names"]]
        if doc["cv_x"] not in names or doc["cv_y"] not in names:
            continue
        xy = np.column_stack([sel["cv"][:, names.index(doc["cv_x"])] * ptp.sc(doc["cv_x"]),
                              sel["cv"][:, names.index(doc["cv_y"])] * ptp.sc(doc["cv_y"])])
        if t in PROTEIN_ONLY and (cell / "amaro.npz").is_file():
            v = np.load(cell / "amaro.npz")["amaro_energy"]
        elif t not in PROTEIN_ONLY and (cell / "amber.npz").is_file():
            # a complex: the ligand-protein Lennard-Jones interaction energy (the term that follows a pose change; the
            # protein's own AMBER terms at unrelaxed generated coordinates are dominated by clashes); the per-residue
            # repulsion where the file predates the ligand terms
            b = np.load(cell / "amber.npz", allow_pickle=True)
            v = b["lig_lj"] if "lig_lj" in b.files else b["lj_repulsive"] / b["n_res"]
        else:
            continue
        ok = np.isfinite(v)
        rows.append((xy[ok], v[ok]))
    if not rows:
        return None
    XY, V = np.vstack([r[0] for r in rows]), np.concatenate([r[1] for r in rows])
    med, q1, q3 = (np.full(len(path["s"]), np.nan) for _ in range(3))
    for i, p in enumerate(path["xy"]):
        if not np.isfinite(p).all():
            continue
        near = V[np.hypot((XY[:, 0] - p[0]) / bx, (XY[:, 1] - p[1]) / by) <= R_E]
        if len(near) >= 5:
            med[i], q1[i], q3[i] = np.median(near), np.quantile(near, 0.25), np.quantile(near, 0.75)
    kind = "amaro" if t in PROTEIN_ONLY else ("amber_ligand_lj" if any("lig_lj" in np.load(c / "amber.npz", allow_pickle=True).files
                                                                       for c in sorted((ENER / t).glob("*")) if (c / "amber.npz").is_file()) else "amber")
    if kind == "amaro" and np.isfinite(med).any():
        ref = med[np.isfinite(med)][0]
        med, q1, q3 = med - ref, q1 - ref, q3 - ref
    return {"kind": kind, "med": med, "q1": q1, "q3": q3}


# ---------------------------------------------------------------------------------------------------- drawing
def string_label(ap, label: str, s: np.ndarray, F: np.ndarray) -> None:
    """The profile's "string: <methods>" label in the first corner of ``ap`` (upper left, lower left, upper right,
    lower right) where it touches neither the curve nor a glyph and stays inside the axes, on one line if possible,
    else on two; above the axes when no corner is clear."""
    fig = ap.figure
    r = fig.canvas.get_renderer()
    ss = np.linspace(s.min(), s.max(), 8 * len(s))
    curve = ap.transData.transform(np.column_stack([ss, np.interp(ss, s, F)]))
    boxes = []
    for t in ap.texts:
        p = t.get_bbox_patch()
        if p is not None:
            t.update_bbox_position_size(r)  # a glyph's circle is only placed when drawn
        boxes.append(p.get_window_extent(r) if p is not None else t.get_window_extent(r))
    frame = ap.get_window_extent(r)
    txt = ap.text(0, 0, label, transform=ap.transAxes, fontsize=FS["legend"] - 0.5, color=INK, alpha=0.8)
    corners = ((0.02, 0.98, "left", "top"), (0.02, 0.02, "left", "bottom"),
               (0.98, 0.98, "right", "top"), (0.98, 0.02, "right", "bottom"))
    for text in (label, label.replace(": ", ":\n", 1)):
        txt.set_text(text)
        for x, y, ha, va in corners:
            txt.set_position((x, y))
            txt.set_ha(ha)
            txt.set_va(va)
            bb = txt.get_window_extent(r).padded(2.0)
            inside = frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1
            if inside and not bb.count_contains(curve) and not any(bb.overlaps(b) for b in boxes):
                return
    txt.set_text(label)  # no corner clear: just above the axes, in the strip the row keeps free there
    txt.set_position((0.0, 1.02))
    txt.set_ha("left")
    txt.set_va("bottom")
    txt.set_clip_on(False)
    width = txt.get_window_extent(r).width
    if width > frame.width:  # e.g. three readings: no wider than the axes
        txt.set_fontsize(txt.get_fontsize() * frame.width / width * 0.98)


def glyph(ax, x, y, kind: str, text: str = "", size: float = 7.0, transform=None, z: int = 10, box: bool = True) -> None:
    kw = {"transform": transform} if transform is not None else {}
    if kind == "state":
        ax.text(x, y, text, ha="center", va="center", fontsize=size, zorder=z,
                bbox=dict(boxstyle="circle,pad=0.14", fc="white", ec=INK, lw=0.6), **kw)
    elif kind == "ts":
        ax.text(x, y, r"$\ddagger$", ha="center", va="center", fontsize=size + 2.5, color=TS_RED, zorder=z,
                bbox=dict(boxstyle="round,pad=0.06", fc="white", ec="none", alpha=0.85) if box else None, **kw)
    elif kind == "crest":
        ax.text(x, y, r"$\triangle$", ha="center", va="center", fontsize=size + 1.5, color=ARROW, zorder=z, **kw)
    else:
        ax.text(x, y, text, ha="center", va="center", fontsize=size - 1, zorder=z,
                bbox=dict(boxstyle="circle,pad=0.14", fc="white", ec=INK, lw=0.6, ls=(0, (1.2, 1.0))), **kw)


def mark_info(D: dict, k: str) -> tuple[str, str, str]:
    """(kind, glyph text, value) of a mark on the route."""
    m, doc = D["marks"][k], D["doc"]
    if "presentation" in m:
        p = m["presentation"]
        return p["kind"], p["glyph"], p["value"]
    if m["kind"] == "state":
        s = next(s for s in doc["states"] if s["id"] == m["id"])
        numbering = D["route"].get("label_order") or [x for x in D["route"]["order"] if x.startswith("S")]
        n = 1 + numbering.index(k)  # label_order: a route rebuilt later keeps the numbers the text uses
        tot = sum(c["n"] for c in doc["cells"] if c["method"] == "iid")
        def pop(st):
            return st["iid_count"] / tot if (st.get("iid_count") and tot) else st["population_pooled"]

        # states that are the same conformation as this one (``same_as``, path_structures) add their populations
        merged = [int(m2["key"][1:]) for m2 in D["marks"].values() if m2.get("same_as") == k]
        p = pop(s) + sum(pop(next(x for x in doc["states"] if x["id"] == i)) for i in merged)
        rng = s.get("F_range")
        r_txt = f" [{np.floor(rng[0]):.0f}–{np.ceil(rng[1]):.0f}]" if rng and rng[1] - rng[0] > 1.0 else ""
        kind = "inter" if s.get("shallow") else "state"
        tail = ", shallow" if s.get("shallow") else (f", {fmt_pop(p)}" if fmt_pop(p) else "")
        return kind, str(n), rf"${num(s['F'])}$" + r_txt + tail
    e = edge_of(doc, m["edge"])
    if m["kind"] == "ts":
        ts = min(e["transition_states"], key=lambda r: np.hypot(r["xy"][0] - m["xy"][0], r["xy"][1] - m["xy"][1]))
        h = ts["height_above"]
        # Consensus state labels can come from another method or grid scale.
        # The analysis records each difference with a shared method and zero.
        a, b = h[str(e["from"])], h[str(e["to"])]
        return "ts", "", rf"${ts['F']:.1f}$ ($+{a:.1f}$ / $+{b:.1f}$)"
    return "inter", "i", rf"${m['F']:.1f}$, flat land"


def mark_info_F(D: dict, k: str) -> float:
    """-ln p shown for a mark (consensus value of a state or transition state, -ln p of an intermediate)."""
    m, doc = D["marks"][k], D["doc"]
    if m["kind"] == "state":
        return float(next(s["F"] for s in doc["states"] if s["id"] == m["id"]))
    return float(m.get("F", 0.0))


def draw_inset(fig, box, stem: str, labels: dict | None = None):
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.patches import FancyArrowPatch

    d = json.loads((INS / f"{stem}.json").read_text())
    img = plt.imread(INS / d["png"])
    h, w = img.shape[:2]
    FW, FH = fig.get_size_inches()
    x, y, bw, bh = box
    if (bh * FH) / (bw * FW) > h / w:
        nh = bw * FW * h / w / FH
        y, bh = y + (bh - nh) / 2, nh
    else:
        nw = bh * FH * w / h / FW
        x, bw = x + (bw - nw) / 2, nw
    ax = fig.add_axes([x, y, bw, bh])
    ax.imshow(img)
    ax.set_axis_off()
    for a in d["arrows"]:
        if np.hypot(a["to"][0] - a["from"][0], a["to"][1] - a["from"][1]) < MIN_ARROW_FRAC * w:
            continue  # too short to read at the printed size
        ax.add_patch(FancyArrowPatch(a["from"], a["to"], arrowstyle="-|>", connectionstyle=f"arc3,rad={a.get('rad', 0)}",
                                     lw=1.0, color=ARROW, mutation_scale=7, zorder=5))
        if a.get("label"):
            ax.text(a["to"][0] + 6, a["to"][1] - 6, tex(a["label"]), fontsize=FS["inset"], color=ARROW, ha="left",
                    va="bottom")
    for a in d.get("arcs", []):  # a rotation about an axis seen end-on: an arc around it, arrow at the end, the angle
        import math

        from matplotlib.path import Path as MPath

        c = np.array(a["center"])
        u, v = np.array(a["from"]) - c, np.array(a["to"]) - c
        t1, t2 = math.atan2(u[1], u[0]), math.atan2(v[1], v[0])
        dt = (t2 - t1 + math.pi) % (2 * math.pi) - math.pi
        # the turn in its sense as seen in the view, drawn around the group on the side away from its most displaced
        # atom (where the translation arrow of an attached group goes), opened to at least 60 degrees so that it reads
        # at inset size; the label gives the true 3-D angle of the best-fit rotation
        dt = math.copysign(max(abs(dt), math.radians(60)), dt)
        r = 0.12 * w
        t1 = t2 + math.pi - dt / 2
        ts = np.linspace(t1, t1 + dt, 40)
        pts = np.stack([c[0] + r * np.cos(ts), c[1] + r * np.sin(ts)], 1)
        ax.add_patch(FancyArrowPatch(path=MPath(pts), arrowstyle="-|>", lw=1.3, color=ARROW, mutation_scale=8, zorder=6))
        mid = t1 + dt / 2
        lab = a["label"]
        lab = rf"${lab[:-1]}^\circ$" if lab.endswith("°") else tex(lab)
        ax.text(c[0] + 1.45 * r * math.cos(mid), c[1] + 1.45 * r * math.sin(mid), lab, ha="center",
                va="center", fontsize=FS["inset"], color=ARROW, zorder=7,
                path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    for key, text in (labels or {}).items():
        if key in d["anchors"]:
            xx, yy = d["anchors"][key]
            ax.text(xx, yy, tex(text), fontsize=FS["inset"], ha="center", va="center", color=INK, zorder=6,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    return ax, (x, y, bw, bh)


#: The axis whose marginal a one-state figure shows (the one leading toward the other reference structure).
MARGINAL_AXIS = {"kinase": "y"}
ZOOM_ON_STATES = {"chignolin"}
#: One pooled marginal with the range of the methods as a band, instead of one line per method.
MARGINAL_POOLED = False
MCOL = {"iid": "#1f9d63", "opes_metad": "#5b2a86", "opes_explore": "#2f6f9f", "composite_metad": "#b57a00",
        "composite_explore": "#c0392b"}  # the paper's method colours (paper_figures.MCOL)
MSHORT = {"iid": "i.i.d.", "opes_metad": "OPES M", "opes_explore": "OPES E", "composite_metad": "Comp. M",
          "composite_explore": "Comp. E"}
MNAME = {"iid": "i.i.d.", "opes_metad": "OPES MetaD", "opes_explore": "OPES Explore", "composite_metad": "Composite MetaD",
         "composite_explore": "Composite Explore"}


def marginals(ax, D: dict, axis: str, legend_at: tuple | None = None) -> None:
    """-ln p of one CV (the other summed out) for every method's surface and the pooled one, each set to 0 at its
    minimum: where one state is all the landscape holds, this shows how fast each estimate rises away from it."""
    S, doc = D["S"], D["doc"]
    edges = S["ye"] if axis == "y" else S["xe"]
    c = 0.5 * (edges[1:] + edges[:-1])

    def marg(F):
        p = np.where(np.isfinite(F), np.exp(-np.nan_to_num(F, nan=np.inf)), 0.0)
        m = p.sum(axis=0 if axis == "y" else 1)
        with np.errstate(divide="ignore"):
            f = -np.log(m)
        f = f - np.min(f[np.isfinite(f)])
        f[~np.isfinite(f)] = np.nan
        return f

    methods = D.get("surface_methods", sorted(k[2:] for k in S if k.startswith("F_")))
    if MARGINAL_POOLED:
        fs = np.array([marg(np.where(S["sup"].astype(bool), S[f"F_{m}"], np.nan)) for m in methods])
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanmin(fs, axis=0), np.nanmax(fs, axis=0)
        ax.fill_between(c, lo, hi, color="#8fb49a", alpha=0.45, lw=0, label="method range", zorder=1)
        f = marg(np.where(S["sup"].astype(bool), S["F"], np.nan))
        ax.plot(c, f, color=INK, lw=1.4, label="pooled", zorder=4)
        ax.set_xlabel(cv_label(doc["cv_y"] if axis == "y" else doc["cv_x"]), fontsize=FS["label"], labelpad=2)
        ax.set_ylabel(r"marginal $-\ln p$", fontsize=FS["label"], labelpad=2)
        ax.tick_params(labelsize=FS["tick"])
        ax.set_ylim(-1, None)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.legend(fontsize=FS["legend"], frameon=False, loc="upper center", handlelength=1.8, ncol=1, borderaxespad=0.2,
                  labelspacing=0.2, bbox_to_anchor=(0.5, 1.0))
        return
    for m in methods:
        f = marg(np.where(S["sup"].astype(bool), S[f"F_{m}"], np.nan))
        ok = np.ones_like(f, dtype=bool)  # unsampled ranges stay gaps (NaN), not lines across them
        b = m.removesuffix("_nofreeze")  # 1a9u: the OPES reruns without the occupancy freeze are its OPES cells
        ax.plot(c[ok], f[ok], color=MCOL.get(b, INK), lw=0.9, label=MNAME.get(b, b), zorder=3 if m == "iid" else 2)
    f = marg(np.where(S["sup"].astype(bool), S["F"], np.nan))
    ok = np.ones_like(f, dtype=bool)
    ax.plot(c[ok], f[ok], color=INK, lw=1.4, ls=(0, (3, 1.5)), label="pooled", zorder=4)
    ax.set_xlabel(cv_label(doc["cv_y"] if axis == "y" else doc["cv_x"]), fontsize=FS["label"], labelpad=2)
    ax.set_ylabel(r"marginal $-\ln p$", fontsize=FS["label"], labelpad=2)
    for xv, name in MARGINAL_MARKS.get(doc["target"], []):
        ax.axvline(xv, color=INK, lw=0.6, ls=(0, (1, 2)), zorder=3)
        ax.text(xv, 0.42, name, transform=ax.get_xaxis_transform(), ha="left", va="center", fontsize=FS["inset"],
                color=INK, rotation=90)
    ax.tick_params(labelsize=FS["tick"])
    ax.set_ylim(-1, None)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if legend_at is None:
        ax.legend(fontsize=FS["legend"], frameon=False, loc="upper center", handlelength=2.0, ncol=2, columnspacing=1.2)
    else:  # in free space of the figure (figure fractions of the legend's lower left corner)
        ax.figure.legend(*ax.get_legend_handles_labels(), fontsize=FS["legend"], frameon=False, loc="lower left",
                         bbox_to_anchor=legend_at, handlelength=1.8, ncol=2, columnspacing=1.2, borderaxespad=0,
                         labelspacing=0.25)


def _cross(a: list, b: list) -> int:
    """Crossings between two orthogonal polylines (lists of points)."""
    n = 0
    for (x0, y0), (x1, y1) in zip(a[:-1], a[1:]):
        for (u0, v0), (u1, v1) in zip(b[:-1], b[1:]):
            h, v = (((x0, y0), (x1, y1)), ((u0, v0), (u1, v1))) if y0 == y1 else (((u0, v0), (u1, v1)), ((x0, y0), (x1, y1)))
            if h[0][1] != h[1][1] or v[0][0] != v[1][0]:
                continue  # both horizontal or both vertical
            x, (ya, yb) = v[0][0], sorted((v[0][1], v[1][1]))
            y, (xa, xb) = h[0][1], sorted((h[0][0], h[1][0]))
            if xa < x < xb and ya < y < yb:
                n += 1
    return n


#: Single-row layout, inches. Row height for one inset row and for the two-row grid; ``ONE_ROW_MAX`` insets fit in one
#: row. The compact layout (Figures 4 and 5 of the paper, 3 Nov 2026) halves the row height: a narrower, taller
#: landscape (more room for the leaders), three insets in one row, and the profile and energetics stacked tighter.
LAYOUTS = {"default": dict(ROW_H={1: 2.3, 2: 2.55}, L_W=1.62, GUTTER=0.30, P_W=1.45, BAND=0.17, LEG_H=0.50, ONE_ROW_MAX=2,
                           CBAR_W=0.85),
           "compact": dict(ROW_H={1: 1.5, 2: 2.1}, L_W=1.22, GUTTER=0.46, P_W=1.35, BAND=0.14, LEG_H=0.42, ONE_ROW_MAX=3,
                           CBAR_W=0.58)}
ROW_H = {1: 2.3, 2: 2.55}
L_LEFT, L_W = 0.47, 1.62  # landscape axes: left edge, width
GUTTER = 0.30  # between the landscape and the insets, where the leaders turn
P_W, P_RIGHT = 1.45, 0.05  # profile axes: width, right margin
BAND = 0.17  # height of a leader band (above the top inset row, below the bottom one)
LEG_H = 0.50  # in, the legend strip of a one-state figure
ONE_ROW_MAX = 2
CBAR_W = 0.85  # in, the colour bar above the landscape


def set_layout(name: str = "default") -> None:
    global ROW_H, L_W, GUTTER, P_W, BAND, LEG_H, ONE_ROW_MAX, CBAR_W
    L = LAYOUTS[name]
    ROW_H, L_W, GUTTER, P_W, BAND, LEG_H, ONE_ROW_MAX, CBAR_W = (L["ROW_H"], L["L_W"], L["GUTTER"], L["P_W"], L["BAND"],
                                                                 L["LEG_H"], L["ONE_ROW_MAX"], L["CBAR_W"])


#: Experimental structures on the landscape (CV units of the axes): chignolin, the 1UAO NMR ensemble mean of the two
#: hydrogen-bond distances; Src, the inactive crystal 2SRC, which sits at RMSD 0 to itself and 7.88 A to 1Y57 on the
#: measured atoms after the core superposition (the active-like 1Y57 lies at (7.88, 0), outside the sampled plane).
CRYSTAL_XY = {"chignolin": {"1UAO": (6.73, 3.57)}, "kinase": {"2SRC": (0.0, 7.88)}}
MARGINAL_MARKS = {"kinase": [(7.88, "2SRC")]}
ENTRY = 0.97  # where a leader enters its inset, as a fraction of the inset width (clear of the header text at the left)


def draw_row(fig, t: str, tag: str = "", y0: float = 0.0, title: str | None = None, extra_insets=(), single_stem: str | None = None,
             single_panel=None, single_note: str | None = None, extra_panel=None, p_w: float | None = None,
             single_cell_w: float = 1.15, only_keys=None, h: float | None = None) -> None:
    """One case in one row of ``fig`` starting y0 inches from the bottom: landscape (left), the structures in a grid fed
    by leader lines (middle), the profile along the string and the energetics (right).

    ``extra_insets``: (stem, caption) pairs appended to the structure grid without a mark or leader (an overlay on an
    experimental structure); ``single_stem``: the inset drawn for a one-state target instead of its path inset;
    ``single_panel``: a callable given axes to the right of that structure; ``single_note``: a line under it;
    ``extra_panel``: a callable given a third axes under the profile and energetics; ``only_keys``: the marks whose
    structures are drawn (all rendered ones when None)."""
    from matplotlib import patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    W, Hf = fig.get_size_inches()
    P_W = p_w if p_w is not None else globals()["P_W"]  # the right column's width for this row
    D = load(t, tag)
    doc, S, route = D["doc"], D["S"], D["route"]
    idx = LS / f"{t}{tag}_insets.json"
    rendered = {r["key"] for r in json.loads(idx.read_text())} if idx.is_file() else set()
    allk = [k for k in route["order"] if k in D["marks"]]
    keys = [k for k in allk if k in rendered]
    if only_keys is not None:  # a chosen subset of the rendered structures (a crowded route: the rest stay in the supplement)
        keys = [k for k in keys if k in set(only_keys)]
    items = [(k, f"path_{t}{tag}_{k}", None) for k in keys] + [(None, stem, head) for stem, head in extra_insets]
    n = len(items)
    rows = 2 if n > ONE_ROW_MAX else 1
    H = h if h is not None else ROW_H[rows]  # ``h`` overrides the layout's row height (a shorter two-row grid)
    single = not route["steps"]
    path = None if single else route_path(D)
    ener = None if single else energetics_along(t, D, path)

    def F(x: float, y: float, w: float, h: float) -> list:  # inches in the row -> figure fractions
        return [x / W, (y0 + y) / Hf, w / W, h / Hf]

    def P(x: float, y: float) -> tuple:
        return x / W, (y0 + y) / Hf

    # --- landscape, with a horizontal colour bar above it
    ax = fig.add_axes(F(L_LEFT, 0.40, L_W, H - 0.40 - 0.30))
    cmap = LinearSegmentedColormap.from_list("fes_soft", ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"])
    Fd = D["disp"]
    # a target sampled by one cell has no i.i.d. reference and no second estimate to trim against: its full extent
    one = len(doc["cells"]) == 1
    cap = CAP_ONE if (one and np.nanmax(Fd) > CAP + 4) else CAP  # the wider scale only where the surface reaches it
    f_marks = max([mark_info_F(D, k) for k in allk] + [0.0])
    main = np.isfinite(Fd) & ((Fd <= max(CAP + 4, f_marks + 2)) | one)
    xc, yc = 0.5 * (S["xe"][1:] + S["xe"][:-1]), 0.5 * (S["ye"][1:] + S["ye"][:-1])
    # filled contours at fine levels: a smooth surface at any zoom (bins show as blocks when an axis is enlarged)
    pcm = ax.contourf(xc, yc, np.where(main, np.minimum(Fd, cap), np.nan).T, levels=np.linspace(0, cap, 65), cmap=cmap,
                      vmin=0, vmax=cap, antialiased=True)
    pcm.set_rasterized(True)
    pcm.set_edgecolor("face")  # no hairline seams between the filled bands
    ax.contour(xc, yc, np.where(main, Fd, np.nan).T, levels=np.arange(2, cap, 2), colors="white", linewidths=0.3, alpha=0.7)
    if path is not None:
        draw_paths_on_plane(ax, path)
    # axes: the well-sampled part (-ln p <= CAP - 4), every mark and the strings, with a margin (stray far islands
    # of the biased cells do not stretch them)
    reach = main if one else np.isfinite(Fd) & ((Fd <= CAP - 4) | (D["iid_ess"] >= 1.0))  # or where i.i.d. draws went
    ii, jj = np.nonzero(reach)
    xa = [S["xe"][ii.min()], S["xe"][ii.max() + 1]] + [D["marks"][k]["xy"][0] for k in allk]
    ya = [S["ye"][jj.min()], S["ye"][jj.max() + 1]] + [D["marks"][k]["xy"][1] for k in allk]
    if path is not None:
        xa += [np.nanmin(path["xy"][:, 0]), np.nanmax(path["xy"][:, 0])]
        ya += [np.nanmin(path["xy"][:, 1]), np.nanmax(path["xy"][:, 1])]
    # targets in ZOOM_ON_STATES: an axis on which the marks and the string span under 40 % of the reached region is zoomed
    # on them (with a margin of half their range); islands far from the states would otherwise shrink them to a dot
    mk_x = [D["marks"][k]["xy"][0] for k in allk] + ([] if path is None else list(path["xy"][:, 0]))
    mk_y = [D["marks"][k]["xy"][1] for k in allk] + ([] if path is None else list(path["xy"][:, 1]))
    lims = []
    for full, mk in ((xa, mk_x), (ya, mk_y)):
        lo_f, hi_f = min(full), max(full)
        lo_m, hi_m = np.nanmin(mk), np.nanmax(mk)
        if t in ZOOM_ON_STATES and path is not None and hi_m - lo_m < 0.40 * (hi_f - lo_f):
            m_ = 0.5 * (hi_m - lo_m)
            lims.append((max(lo_f, lo_m - m_), min(hi_f, hi_m + m_)))
        else:
            m_ = 0.10 * (hi_f - lo_f)
            lims.append((lo_f - m_, hi_f + m_))
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    for name, (sx, sy) in CRYSTAL_XY.get(t, {}).items():  # a star where the experimental structure sits
        x0_, x1_ = ax.get_xlim()
        y0_, y1_ = ax.get_ylim()
        ax.set_xlim(min(x0_, sx - 0.07 * (x1_ - x0_)), max(x1_, sx + 0.07 * (x1_ - x0_)))
        ax.set_ylim(min(y0_, sy - 0.07 * (y1_ - y0_)), max(y1_, sy + 0.07 * (y1_ - y0_)))
        ax.plot(sx, sy, marker="*", ms=9, mfc="white", mec=INK, mew=0.7, ls="none", zorder=11)
        ax.annotate(name, (sx, sy), xytext=(4, 3), textcoords="offset points", fontsize=FS["inset"], color=INK,
                    ha="left", va="bottom", zorder=12, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    ax.set_xlabel(cv_label(doc["cv_x"]), fontsize=FS["label"], labelpad=1.5)
    ax.set_ylabel(cv_label(doc["cv_y"], short=ONE_ROW_MAX > 2), fontsize=FS["label"], labelpad=1.5)
    ax.tick_params(labelsize=FS["tick"], pad=1.5)
    cax = fig.add_axes(F(L_LEFT + L_W - CBAR_W - 0.15, H - 0.20, CBAR_W, 0.055))
    cb = fig.colorbar(pcm, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=FS["cbar"], length=1.5, pad=1, top=True, bottom=False, labeltop=True, labelbottom=False)
    cb.set_ticks([0, cap / 2, cap])
    cb.outline.set_linewidth(0.4)
    fig.text(*P(L_LEFT + L_W - CBAR_W - 0.20, H - 0.172), r"$-\ln p$", fontsize=FS["cbar"], ha="right", va="center")
    # marks inside the core view of a one-cell target that crowd each other at the full extent (8A3A's streaks, 0.05 A
    # apart) are drawn in a magnified panel of that view, on the finer grid's surface; the main map outlines it
    zax, zoomed = None, set()
    cv_ = doc.get("core_view")
    if cv_:
        inside = [k for k in allk if cv_["x"][0] <= D["marks"][k]["xy"][0] <= cv_["x"][1]
                  and cv_["y"][0] <= D["marks"][k]["xy"][1] <= cv_["y"][1]]
        pts = [ax.transAxes.inverted().transform(ax.transData.transform(D["marks"][k]["xy"])) for k in inside]
        crowded = any(np.hypot(*(a - b)) < 0.03 for i, a in enumerate(pts) for b in pts[i + 1:])
        if crowded:
            zoomed = set(inside)
            zax = ax.inset_axes([0.50, 0.50, 0.48, 0.48])
            Zc = display_surface(t, "_core")
            Rz = np.load(next(LS.glob(f"{t}_core_m_*_surface.npz")))
            zx, zy = 0.5 * (Rz["xe"][1:] + Rz["xe"][:-1]), 0.5 * (Rz["ye"][1:] + Rz["ye"][:-1])
            zm = np.isfinite(Zc)
            zax.set_facecolor("white")
            zc = zax.contourf(zx, zy, np.where(zm, np.minimum(Zc, cap), np.nan).T, levels=np.linspace(0, cap, 65),
                              cmap=cmap, vmin=0, vmax=cap)
            zc.set_rasterized(True)
            zc.set_edgecolor("face")
            if path is not None:
                draw_paths_on_plane(zax, path, lw=0.6, halo=2.0)
            xs_ = [D["marks"][k]["xy"][0] for k in inside]
            ys_ = [D["marks"][k]["xy"][1] for k in inside]
            px_, py_ = 0.25 * (max(xs_) - min(xs_)) + 1e-3, 0.6 * (max(ys_) - min(ys_)) + 0.05
            zax.set_xlim(min(xs_) - px_, max(xs_) + px_)
            zax.set_ylim(min(ys_) - py_, max(ys_) + py_)
            zax.tick_params(labelsize=FS["tick"] - 1.5, pad=1, length=1.5)
            for sp in zax.spines.values():
                sp.set_linewidth(0.5)
            ax.indicate_inset_zoom(zax, edgecolor=INK, lw=0.5, alpha=0.8)
    for k in allk:
        kind, gtext, _ = mark_info(D, k)
        glyph(zax if k in zoomed else ax, *D["marks"][k]["xy"], kind, gtext, size=FS["glyph"] - 0.6 - (1.0 * (k in zoomed)))
    for h in doc.get("shallow_hollows", []):
        if any(np.hypot((h["xy"][0] - st["xy"][0]) / (S["xe"][1] - S["xe"][0]),
                        (h["xy"][1] - st["xy"][1]) / (S["ye"][1] - S["ye"][0])) <= 3 for st in doc["states"]):
            continue  # another method's reading of a state's own basin
        ax.plot(*h["xy"], "o", ms=5.0, mfc="white", mec=INK, mew=0.6, ls="none", zorder=9, alpha=0.9)
        ax.plot(*h["xy"], "o", ms=1.5, color=INK, zorder=10)

    # --- the structure grid
    gx0 = L_LEFT + L_W + GUTTER
    gx1 = W - P_RIGHT - P_W - 0.42  # leave the profile's y label its room
    # the top row holds the first half (rounded up) in path order, the bottom row the rest, each row's cells sharing
    # its width; for an odd count the bottom row's insets sit centred under the top row's
    per_row = [-(-n // rows), n // rows] if rows == 2 else [n]
    cw = (gx1 - gx0) / max(per_row[0], 1)
    top_y, bot_y = H - 0.04 - BAND, 0.04 + BAND  # the grid between the two leader bands
    if single and not MARGINAL_POOLED:
        bot_y += LEG_H - BAND  # a strip under the one structure for the methods' legend (its leader comes from above)
    rh = (top_y - bot_y) / rows
    cells = {}
    for j, (k, stem, head_text) in enumerate(items):
        r, c = (0, j) if j < per_row[0] else (1, j - per_row[0])
        off = (per_row[0] - per_row[r]) * cw / 2
        cx0, cy0 = gx0 + off + c * cw, top_y - (r + 1) * rh
        if k is None:  # an overlay on an experimental structure (its caption at the outer edge, no mark, no leader)
            if callable(stem):  # or a small panel drawn into the cell
                stem(fig.add_axes(F(cx0 + 0.40, cy0 + 0.30, cw - 0.62, rh - 0.42)))
                continue
            draw_inset(fig, F(cx0 + 0.03, cy0 + 0.03, cw - 0.06, rh - 0.06), stem, None)
            gx, gy = P(cx0 + 0.06, cy0 + (rh - 0.10 if not (rows == 2 and r == 1) else 0.10))
            fig.text(gx, gy, head_text, ha="left", va="center", fontsize=FS["head"] - 1.0, zorder=12,
                     path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
            continue
        cell_w = min(cw, single_cell_w) if (single and single_panel is not None) else cw
        _a, real = draw_inset(fig, F(cx0 + 0.03, cy0 + 0.03, cell_w - 0.06, rh - 0.06),
                              single_stem if (single and single_stem) else stem, LABELS.get(t) if j == 0 else None)
        cells[k] = (r, real)
        if single and single_panel is not None:
            single_panel(fig.add_axes(F(cx0 + cell_w + 0.42, bot_y + 0.40, gx1 - (cx0 + cell_w + 0.42) - 0.30, rh - 0.60)))
        if single and single_note:
            fig.text(*P(cx0 + 0.02, bot_y + 0.08), single_note, ha="left", va="center", fontsize=FS["legend"], zorder=12)
        kind, gtext, value = mark_info(D, k)
        fs = FS["head"]
        if cw < 1.25:  # a narrow cell: the value on two lines beside its mark (heights or population on the second)
            value, fs = value.replace(" (", "\n(", 1).replace(", ", "\n", 1).replace(" [", "\n[", 1), FS["head"] - 1.0
            if cw < 0.9:  # very narrow: heights without brackets, small populations in percent
                value = re.sub(r"\((\$\+[^$]*\$) / (\$\+[^$]*\$)\)", r"\1/\2", value)
                value = re.sub(r"\$(\d\.\d)\\times10\^\{(-\d+)\}\$",
                               lambda g: f"{100 * float(g[1]) * 10 ** int(g[2]):.2g}$\\%$", value)
        # the mark and its value on the grid's outer edge (top of the top row, bottom of the bottom row), at the left;
        # the leader enters at the right (``ENTRY``), over the structure with a white halo
        outer_top = not (rows == 2 and r == 1)
        gx, gy = P(cx0 + 0.11, cy0 + (rh - 0.10 if outer_top else 0.10))
        glyph(fig, gx, gy, kind, gtext, size=FS["glyph"], transform=fig.transFigure, z=12)
        head = fig.text(gx + 0.09 / W, gy, value, ha="left", va="center", fontsize=fs, zorder=12, linespacing=1.05,
                        path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
        # the value ends before the leader's entry into the cell (and so before the next cell's mark)
        room = (cw * ENTRY - 0.11 - 0.09 - 0.05) * fig.dpi
        wide = head.get_window_extent(fig.canvas.get_renderer()).width
        if wide > room:
            head.set_fontsize(max(fs * room / wide, fs - 1.5))

    # --- leaders: right from the mark to its gutter column, up/down to its level in the band, across, into the inset
    r_mark = 0.075  # in: the leader starts at the edge of the mark

    def from_top(r: int) -> bool:  # the top row of a two-row grid, and a one-state figure's inset (its legend is below)
        return (r == 0 and rows == 2) or single
    legs = []
    for k in keys:
        fx, fy = fig.transFigure.inverted().transform((zax if k in zoomed else ax).transData.transform(D["marks"][k]["xy"]))
        r, (bx_, by_, bw_, bh_) = cells[k]
        # ``leader_via_y`` of a mark (data units): its leader leaves the mark vertically to that height and runs right
        # from there, clear of the glyphs and the string beside the mark
        via = D["marks"][k].get("leader_via_y")
        if via is not None:
            via = fig.transFigure.inverted().transform(ax.transData.transform((D["marks"][k]["xy"][0], via)))[1] * Hf - y0
        legs.append({"k": k, "fx": fx * W, "fy": fy * Hf - y0, "via": via, "tx": (bx_ + bw_ * ENTRY) * W,
                     "edge": (by_ + bh_) * Hf - y0 if from_top(r) else by_ * Hf - y0,
                     "band": "top" if from_top(r) else "bottom"})
    nl = len(legs)  # leaders: one per marked structure (an overlay inset has none)
    gcols = [L_LEFT + L_W + 0.05 + i * (GUTTER - 0.10) / max(nl - 1, 1) for i in range(nl)]
    tops = [i for i, g in enumerate(legs) if g["band"] == "top"]
    bots = [i for i, g in enumerate(legs) if g["band"] == "bottom"]
    lev_t = [H - 0.04 - BAND * (i + 0.5) / max(len(tops), 1) for i in range(len(tops))]
    lev_b = [0.04 + BAND * (i + 0.5) / max(len(bots), 1) for i in range(len(bots))]

    def polys(gperm, tperm, bperm) -> list:
        yl = {}
        yl.update({i: lev_t[r] for i, r in zip(tops, tperm)})
        yl.update({i: lev_b[r] for i, r in zip(bots, bperm)})
        def start(g) -> list:  # from the mark to the height its leader runs right at
            if g["via"] is None:
                return [(g["fx"] + r_mark, g["fy"])]
            return [(g["fx"], g["fy"] + np.sign(g["via"] - g["fy"]) * r_mark), (g["fx"], g["via"])]

        return [start(g) + [(gcols[gi], g["fy"] if g["via"] is None else g["via"]), (gcols[gi], yl[i]), (g["tx"], yl[i]),
                            (g["tx"], g["edge"])] for i, (g, gi) in enumerate(zip(legs, gperm))]

    best, best_n = None, None
    # every gutter order up to five leaders; beyond that (n! grows past the time a figure may take) the gutter order
    # follows the marks' heights, legs to the top band from the outside in, and only the band levels are searched
    if nl <= 5:
        gorders = permutations(range(nl))
    else:
        by_h = sorted(range(n), key=lambda i: (legs[i]["band"] != "top", legs[i]["fy"]))
        g = [0] * nl
        for rank, i in enumerate(by_h):
            g[i] = rank
        gorders = [tuple(g)]
    for gperm in gorders:
        for tperm in permutations(range(len(tops))):
            for bperm in permutations(range(len(bots))):
                pl = polys(gperm, tperm, bperm)
                c = sum(_cross(pl[a], pl[b]) for a in range(nl) for b in range(a + 1, nl))
                if best_n is None or c < best_n:
                    best, best_n = pl, c
                if best_n == 0:
                    break
            if best_n == 0:
                break
        if best_n == 0:
            break
    for pl in best or []:
        xs, ys = zip(*pl)
        fig.add_artist(Line2D([x / W for x in xs], [(y0 + y) / Hf for y in ys], transform=fig.transFigure, color=INK,
                              lw=0.45, alpha=0.85, zorder=3, solid_joinstyle="round"))

    # --- profile along the string and the energetics of the structures near it
    px = W - P_RIGHT - P_W
    if title:
        fig.text(*P(0.02, H - 0.05), title, fontproperties=bold(FS["title"]), ha="left", va="top")
    if single:
        # one structure leaves the right of its cell free: the methods' legend goes there
        marginals(fig.add_axes(F(px, 0.40, P_W, H - 0.40 - 0.12)), D, MARGINAL_AXIS.get(t, "y"),
                  legend_at=None if MARGINAL_POOLED else P(gx0 + 0.02, 0.06))
        return
    have_e = ener is not None and np.isfinite(ener["med"]).sum() >= 5
    if have_e and extra_panel is not None:  # a third panel under the energetics (per-residue comparison)
        # three stacked panels share the row height: 0.40 in under the lowest for its x label, 0.22 in between the
        # lower two for the energetics' x label, 0.14 in under the profile (its x tick labels are hidden), 0.14 at top
        avail = H - 0.14 - 0.40 - 0.22 - 0.14
        xh = min(0.36, max(0.30, 0.30 * avail))
        ax_x = fig.add_axes(F(px, 0.40, P_W, xh))
        ae = fig.add_axes(F(px, 0.40 + xh + 0.22, P_W, xh))
        ap = fig.add_axes(F(px, 0.40 + 2 * xh + 0.36, P_W, avail - 2 * xh))
        extra_panel(ax_x)
    elif have_e:
        ap = fig.add_axes(F(px, 0.40 + (H - 0.52) * 0.45 + 0.06, P_W, (H - 0.52) * 0.55 - 0.06))
        ae = fig.add_axes(F(px, 0.40, P_W, (H - 0.52) * 0.45 - 0.06))
    else:
        ap, ae = fig.add_axes(F(px, 0.40, P_W, H - 0.52)), None
    for a, b, _f in path["plateaus"]:
        ap.axvspan(a, b, color=PLATEAU, lw=0, zorder=0)
    plot_along(ap, path, path["F"], color=INK, lw=1.0, zorder=2)
    mark_paths_on_profile(ap, path, *([] if ae is None else [ae]))
    fin = np.isfinite(path["F"])
    Fr = path["F"][fin]
    placed_glyphs: list[tuple[float, float]] = []
    for k in allk:
        s_k = path["at"].get(k)
        if s_k is None:
            continue
        kind, gtext, _ = mark_info(D, k)
        yk = height_on_route(path, D["marks"][k]["xy"])
        if kind == "ts":  # the dagger sits just above the maximum it marks, the curve left whole
            yk += 0.05 * (Fr.max() - Fr.min() + 2.0)
        span_s, span_f = max(float(np.nanmax(path["s"]) - np.nanmin(path["s"])), 1.0), float(Fr.max() - Fr.min() + 2.0)
        if kind != "ts":  # states of overlaid branches keep apart; a state keeps its place beside a dagger
            while any(abs(s_k - a) < 0.06 * span_s and abs(yk - b) < 0.15 * span_f for a, b in placed_glyphs):
                yk += 0.16 * span_f
            placed_glyphs.append((s_k, yk))
        glyph(ap, s_k, yk, kind, gtext, size=FS["glyph"] - 0.8, box=False)
    s_lo, s_hi = np.nanmin(path["s"]), np.nanmax(path["s"])
    ap.set_xlim(s_lo - 0.05 * (s_hi - s_lo), s_hi + 0.05 * (s_hi - s_lo))
    ap.set_ylim(min(-1.0, Fr.min() - 1.0), Fr.max() + 0.12 * (Fr.max() - Fr.min()) + 1.0)
    ap.set_ylabel(r"$-\ln p$", fontsize=FS["label"], labelpad=1.5)
    reads = sorted({edge_of(doc, st["edge"])["reading"] for st in route["steps"]})
    line = independent_paths(path)[0]  # the label sits against path 1: s rises along one path at a time
    string_label(ap, "string: " + ", ".join(MSHORT.get(r, r) for r in reads), path["s"][line], path["F"][line])
    ap.tick_params(labelsize=FS["tick"], pad=1.5)
    for sp in ("top", "right"):
        ap.spines[sp].set_visible(False)
    xlabel = "position along the string"
    if ae is not None:
        ap.set_xticklabels([])
        ok = np.isfinite(ener["med"])
        med, q1, q3, _ = zeroed_kcal(path["F"], ener["med"], ener["q1"], ener["q3"])
        ae.fill_between(path["s"], q1, q3, where=ok, color="#d9c9a0", alpha=0.7, lw=0)
        plot_along(ae, path, med, color=ARROW, lw=1.0)
        colour_paths_along(ae, path, med)
        ae.set_xlim(ap.get_xlim())
        short = ae.get_position().height * Hf < 0.34  # a short panel: the energy label on two lines
        energy_label = {"amaro": r"$\Delta U$" + "\n(kcal/mol)" if short else r"$\Delta U$ (kcal/mol)",
                        "amber_ligand_lj": "ligand–protein LJ\n(kcal/mol)",
                        "amber_restrained": "ligand $\\Delta U$\n(kcal/mol)"}.get(ener["kind"], "repulsion (kcal/mol)")
        ae.set_ylabel(energy_label,
                      fontsize=FS["label"], labelpad=1.5)
        if ener["kind"] == "amber_ligand_lj" and np.nanmax(np.abs(q3)) > 1e4 / KJ_PER_KCAL:
            ae.set_yscale("symlog", linthresh=100 / KJ_PER_KCAL)
        ae.set_xlabel(xlabel, fontsize=FS["label"], labelpad=1.5)
        ae.tick_params(labelsize=FS["tick"], pad=1.5)
        for sp in ("top", "right"):
            ae.spines[sp].set_visible(False)
    else:
        ap.set_xlabel(xlabel, fontsize=FS["label"], labelpad=1.5)


def row_height(t: str, tag: str = "") -> float:
    idx = LS / f"{t}{tag}_insets.json"
    n = len(json.loads(idx.read_text())) if idx.is_file() else 1
    return ROW_H[2 if n > ONE_ROW_MAX else 1]


def figure(t: str, tag: str = "") -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    fig = plt.figure(figsize=(PAGE_W, row_height(t, tag)))
    draw_row(fig, t, tag)
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / f"fig_case_{t}{tag}.pdf"
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=220)
    plt.close(fig)
    return out


def figure_rows(targets: list[str], name: str, tag: str = "") -> Path:
    """Several case rows stacked in one figure (p38 alpha with ligands; the Runs N' Poses complexes), lettered."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    style(plt)
    hs = [row_height(t, tag) for t in targets]
    fig = plt.figure(figsize=(PAGE_W, sum(hs)))
    y = sum(hs)
    for i, (t, h) in enumerate(zip(targets, hs)):
        y -= h
        draw_row(fig, t, tag, y0=y, title=chr(ord("A") + i))
    FIGS.mkdir(parents=True, exist_ok=True)
    out = FIGS / f"fig_case_{name}.pdf"
    fig.savefig(out, dpi=300)
    fig.savefig(out.with_suffix(".png"), dpi=220)
    plt.close(fig)
    return out

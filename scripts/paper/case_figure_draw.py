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
#: The same sizes with the labels of the structures at the size of the paper's body text (17 Nov 2026, the user on the
#: EF-Tu figures: "labels sohuld have the same font size a sthe text size ... This rule applies for all the other
#: complexes!"): 10 pt inside the structure panels, the marks, values and axis text raised with them.
_FS_SMALL = dict(FS)
_FS_LARGE = {"tick": 8.2, "label": 8.8, "head": 9.5, "glyph": 9.5, "title": 10.5, "inset": 10.0, "legend": 8.0, "cbar": 8.2}


#: ... and with the text of the plots at the ratio to the body text of the paper's Figure 3 (18 Nov 2026, the user: "Do
#: similar ratios for fontsizes in all the results plots!"): on a figure included at the text width (print scale 1.052)
#: tick labels print at 10.2 pt, axis labels at 11 pt, headings and structure labels at 10.5 pt, legends at 10 pt.
_FS_BODY = {"tick": 9.7, "label": 10.5, "head": 10.0, "glyph": 10.0, "title": 10.5, "inset": 10.0, "legend": 9.5, "cbar": 9.7}


def set_label_size(large) -> None:
    """False: the small table; True: structure labels at body size; "body": the plots' text at body size as well."""
    FS.update(_FS_BODY if large == "body" else (_FS_LARGE if large else _FS_SMALL))


#: The model landscape on colour bars and profile axes (18 Nov 2026, the user: "stop using -ln p, we already define model
#: landscape as F_\\theta so why not use it?"); it was r"$-\\ln p$".
F_LABEL = r"$F_\theta$"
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
#: How the motion of a structure is drawn in its inset (``draw_inset``): the default thin arrows in ARROW, or, for the
#: EF-Tu figures (17 Nov 2026; the user: "I literally cannot see the arrow"), heavy ink arrows over a white outline.
_MOTION_THIN = dict(color="#8a6418", lw=1.0, head=7.0, swing_lw=1.5, swing_head=9.0, halo=0.0, min_frac=MIN_ARROW_FRAC, fs_add=0.0)
_MOTION_BOLD = dict(color="#26332a", lw=2.0, head=11.0, swing_lw=2.2, swing_head=12.0, halo=3.2, min_frac=0.035, fs_add=0.5)
MOTION = dict(_MOTION_THIN)


def set_motion(bold: bool) -> None:
    MOTION.clear()
    MOTION.update(_MOTION_BOLD if bold else _MOTION_THIN)
TITLE = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "kinase": "Src kinase", "cryptic": "EF-Tu",
         "1a9u": "p38α–SB203580 (1A9U)", "p38_gg5": "p38α + 4-FPP", "p38_sb2_gg5": "p38α + SB203580 + 4-FPP",
         "p38_apo": "p38α, no ligand", "rnp_8a3a_kyr": "8A3A / KYR", "rnp_8c3u_t9c": "8C3U / T9C",
         "rnp_8cjg_uv3": "8CJG / UV3"}
PROTEIN_ONLY = {"chignolin", "kinase", "cryptic", "p38_apo"}
#: Residue labels shown in the first inset of a figure (anchor name -> text).
LABELS = {"mek1": {"lab:FZC": "FZC", "lab:Ser194": ("Ser194", 0, -72), "lab:Asn195": ("Asn195", -109, 101),
                   "lab:Ser150": ("Ser150", -22, 86), "lab:Asp152": ("Asp152", -94, 87)},
          "chignolin": {"lab:Tyr2": "Tyr2", "lab:Trp9": "Trp9"},
          "p38_apo": {"lab:Tyr35": "Tyr35", "lab:Lys53": "Lys53", "lab:Val38": "Val38", "lab:Arg67": "Arg67"},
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
    width = {k: 0.20 if k == 0 else 0.065 for k in wanted}  # with room between tags (13 Nov 2026)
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


#: Dragged-energy strings (scripts/paper/string_drag, 14 Nov 2026): one system forced along the string, the two
#: collective variables held by Lagrange multipliers while a force field is minimized. Per force field, the energy of
#: each start from its own first point; the median and interquartile band over the starts are drawn in the panel under
#: the -ln p profile, in place of the energies of nearby generated structures, when ``DRAG_PANEL`` is on, in kcal/mol
#: (user, 14 Nov 2026; units of k_B T at the configurational temperature were tried and dropped the same day).
DRAG_PANEL = False
DRAG_DIR = REPO / "outputs/analysis/string_drag_20261113"
#: A list is a branched route, one dragged walk per independent path (path 1 first; a walk not run yet is left out).
DRAG_SYSTEM = {("chignolin", "_mis"): "chignolin", ("mek1", ""): "mek1", ("p38_apo", ""): "p38_apo", ("cryptic", ""): "eftu_apo",
               ("aurodox-antibiotic", ""): ["eftu_aurodox", "eftu_aurodox_b2", "eftu_aurodox_b3", "eftu_aurodox_b4", "eftu_aurodox_b5"],
               # one walk each, placed along the route in order (a route may pass a state along one corridor twice)
               ("gnp-switch", ""): ["eftu_gnp_switch"], ("ternary-trna", ""): ["eftu_ternary"], ("gdp-couple", ""): ["eftu_gdp_couple"]}
DRAG_STYLE = {"amber": dict(color="#1f4e79", ls="-"), "amaro": dict(color="#b3541e", ls=(0, (4, 1.6)))}
DRAG_MIN_STARTS = 4  # a force field with fewer finished starts is not drawn yet (p38 apo AMARO had two on 15 Nov 2026)


def drag_along(t: str, tag: str, path: dict) -> list[dict]:
    """The dragged-energy strings of a target on the images of its route: [{backend, n, med, lo, hi}] in kcal/mol."""
    name = DRAG_SYSTEM.get((t, tag))
    over = DRAG_DIR / "overview.json"
    if not DRAG_PANEL or name is None or not over.is_file():
        return []
    if isinstance(name, (list, tuple)):
        return drag_walks(json.loads(over.read_text()), name, path)
    e = json.loads(over.read_text()).get(name) or {}
    if "path" not in e:
        return []
    dp, (bx, by), P = np.array(e["path"], dtype=float), path["bins"], path["xy"]
    d = np.hypot((P[:, None, 0] - dp[None, :, 0]) / bx, (P[:, None, 1] - dp[None, :, 1]) / by)  # (route image, drag point), bins
    d = np.where(np.isfinite(d), d, np.inf)
    j, ok = d.argmin(1), d.min(1) <= 1.0
    out = []
    for be, b in e.get("backends", {}).items():
        if b.get("status") != "done" or be not in DRAG_STYLE:
            continue
        rel = np.array(b["within_each_start"], dtype=float)
        if len(rel) < DRAG_MIN_STARTS:
            continue
        few = len(rel) < 5  # as in drag_walks: the band is the range of the starts when there are fewer than five, else the quartiles
        med = np.median(rel, axis=0)
        lo, hi = (rel.min(axis=0), rel.max(axis=0)) if few else (np.percentile(rel, 25, axis=0), np.percentile(rel, 75, axis=0))
        out.append({"backend": be, "n": int(len(rel)), "band": "range" if few else "quartiles",
                    **{k: np.where(ok, v[j], np.nan) for k, v in (("med", med), ("lo", lo), ("hi", hi))}})
    return out


def place_walk(dp: np.ndarray, own: np.ndarray, path: dict) -> np.ndarray:
    """Route position ``s`` of every point of a dragged walk ``dp`` (n, 2) whose own stretch on the route is the
    images ``own`` (the last ``len(own)`` points of the walk are those images: a branch is drawn from where it leaves
    the stretch an earlier path already walks). The points before the junction lie on that earlier stretch. They are
    placed one by one backwards from the junction, each on the route image nearest in the plane among the earlier
    images within three bins of arc of the point placed before it and not behind it: a route may enter a state and
    leave it along the same corridor, where the plane alone cannot tell the two stretches apart. Path 1, which has no
    earlier stretch, is placed forwards from its first image in the same way. NaN where no image is within 1.5 bins."""
    (bx, by), P, s = path["bins"], np.asarray(path["xy"], dtype=float), np.asarray(path["s"], dtype=float)
    fin = np.isfinite(P).all(axis=1)

    def dist(q, cand):
        d = np.hypot((P[cand, 0] - q[0]) / bx, (P[cand, 1] - q[1]) / by)
        return np.where(fin[cand], d, np.inf)

    n, si = len(dp), np.full(len(dp), np.nan)
    n_own = min(len(own), n)
    matched = n_own and float(np.hypot((dp[n - n_own:, 0] - P[own[:n_own], 0]) / bx, (dp[n - n_own:, 1] - P[own[:n_own], 1]) / by).max()) <= 0.5
    if matched and own[0] > 0:  # a branch: its own images by index, the shared stretch backwards from the junction
        si[n - n_own:] = s[own[:n_own]]
        earlier = np.arange(own[0])
        prev, missed = float(s[own[0]]), 0
        for i in range(n - n_own - 1, -1, -1):
            d = dist(dp[i], earlier)
            ok = (d <= 1.5) & (s[earlier] <= prev + 0.25) & (s[earlier] >= prev - 3.0 * (1 + missed))  # a point off the route widens the reach
            if not ok.any():
                missed += 1
                continue
            si[i], missed = float(s[earlier[np.flatnonzero(ok)[np.argmin(d[ok])]]]), 0
            prev = si[i]
        return si
    cand, prev, missed = np.arange(len(s)) if not len(own) else own, None, 0  # path 1 (or a walk that is not the route's string): forwards
    for i in range(n):
        d = dist(dp[i], cand)
        ok = d <= 1.5 if prev is None else (d <= 1.5) & (s[cand] >= prev - 0.25) & (s[cand] <= prev + 3.0 * (1 + missed))
        if not ok.any():
            missed += 1
            continue
        si[i], missed = float(s[cand[np.flatnonzero(ok)[np.argmin(d[ok])]]]), 0
        prev = si[i]
    return si


def drag_walks(data: dict, names, path: dict) -> list[dict]:
    """The dragged walks of a branched route (15 Nov 2026): ``names[k]`` is the walk of independent path k + 1. A walk
    is one whole string between two states, so it begins on the stretch an earlier path already walks and leaves it at
    its junction (``place_walk``). Its energy stays measured from its own first point, the state where it starts.
    Per force field [{backend, n, band, curves: [{k, name, s, med, lo, hi}]}]; ``lo`` and ``hi`` are the extremes of
    the starts when there are fewer than five ("range"), else the quartiles."""
    paths = independent_paths(path)
    out: dict[str, dict] = {}
    for k, name in enumerate(names):
        e = data.get(name) or {}
        if "path" not in e or k >= len(paths):
            continue
        si = place_walk(np.array(e["path"], dtype=float), paths[k], path)
        for be, b in e.get("backends", {}).items():
            if b.get("status") != "done" or be not in DRAG_STYLE:
                continue
            rel = np.array(b["within_each_start"], dtype=float)
            if len(rel) < DRAG_MIN_STARTS:
                continue
            few = len(rel) < 5
            lo, hi = (rel.min(axis=0), rel.max(axis=0)) if few else (np.percentile(rel, 25, axis=0), np.percentile(rel, 75, axis=0))
            g = out.setdefault(be, {"backend": be, "n": int(len(rel)), "band": "range" if few else "quartiles", "curves": []})
            g["curves"].append({"k": k, "name": name, "s": si, "med": np.median(rel, axis=0), "lo": lo, "hi": hi})
    for g in out.values():
        # one reference for the whole route: where path 1 has been dragged, a branch continues from the median of
        # path 1 at the place where the branch's string starts (``referenced``); without path 1 each branch stays
        # measured from its own first point
        main = next((c for c in g["curves"] if c["k"] == 0), None)
        g["referenced"] = main is not None and len(g["curves"]) > 1
        if not g["referenced"]:
            continue
        on = np.isfinite(main["s"])
        order = np.argsort(main["s"][on], kind="stable")
        ms, mm = main["s"][on][order], main["med"][on][order]
        for c in g["curves"]:
            placed = c["s"][np.isfinite(c["s"])]
            if c["k"] == 0 or not len(placed):
                continue
            # a walk starts at a state: read path 1 at that state's own position, not at the nearest image a walk
            # happened to be placed on (the route passes state 4 of the aurodox plane along one corridor twice)
            at = np.array(list(path["at"].values()), dtype=float)
            near = at[np.argmin(np.abs(at - placed[0]))] if len(at) else placed[0]
            off = float(np.interp(near if abs(near - placed[0]) <= 1.5 else placed[0], ms, mm))
            c["offset"] = off
            for key in ("med", "lo", "hi"):
                c[key] = c[key] + off
    return list(out.values())


def path_steps(route: dict, k: int) -> list[dict]:
    """The steps of independent path ``k`` (0-based) of a route, as a route of their own. Its first step keeps its whole
    string: a branch drawn alone starts at the state where it starts, not where it leaves the stretch an earlier path
    walks (``first_image``)."""
    ids: list = []
    for st in route["steps"]:
        if st.get("path", 1) not in ids:
            ids.append(st.get("path", 1))
    steps = [dict(st) for st in route["steps"] if st.get("path", 1) == ids[k]]
    steps[0].pop("first_image", None)
    return steps


def drag_one(t: str, tag: str, k: int, sub: dict) -> list[dict]:
    """The dragged walk of independent path ``k`` of a branched route on that path's own axis (``sub``: the route of
    ``path_steps``), measured from the walk's first point."""
    name = DRAG_SYSTEM.get((t, tag))
    over = DRAG_DIR / "overview.json"
    if not DRAG_PANEL or not isinstance(name, (list, tuple)) or k >= len(name) or not over.is_file():
        return []
    return drag_walks(json.loads(over.read_text()), [name[k]], sub)


# ---------------------------------------------------------------------------------------------------- drawing
def string_label(ap, label: str, s: np.ndarray, F: np.ndarray) -> None:
    """A short label of a profile ("path 2") in the first corner of ``ap`` (upper left, lower left, upper right,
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


def fit_label(ax, which: str, room_in: float | None = None) -> None:
    """Break an axis label onto two lines (at the space nearest its middle, never inside $...$) when it is longer than
    ``room_in`` inches (default: the axis' own length plus 0.06 in), so that it neither leaves the figure nor reaches
    into the gutter where the leaders run (13 Nov 2026)."""
    lab = ax.xaxis.label if which == "x" else ax.yaxis.label
    text = lab.get_text()
    if not text or "\n" in text:
        return
    fig = ax.figure
    r = fig.canvas.get_renderer()
    pos = ax.get_position()
    W, H = fig.get_size_inches()
    room = room_in if room_in is not None else (pos.width * W if which == "x" else pos.height * H) + 0.06
    bb = lab.get_window_extent(r)
    if (bb.width if which == "x" else bb.height) / fig.dpi <= room:
        return
    spaces, inside = [], False
    for i, ch in enumerate(text):
        if ch == "$":
            inside = not inside
        elif ch == " " and not inside:
            spaces.append(i)
    if not spaces:
        return
    mid = len(text) / 2
    i = min(spaces, key=lambda k: abs(k - mid))
    lab.set_text(text[:i] + "\n" + text[i + 1:])
    lab.set_linespacing(1.0)
    if which == "x":  # a two-line label must stay inside the figure: the axes give up the height it lacks
        low = lab.get_window_extent(r).y0 / fig.dpi - 0.02
        if low < 0:
            ax.set_position([pos.x0, pos.y0 - low / H, pos.width, pos.height + low / H])


def declutter(ax, texts, pad_pt: float = 2.2, iters: int = 300, fixed=(), mark_home: bool = True) -> None:
    """Push apart glyphs of ``ax`` whose boxes (their circles) come closer than ``pad_pt``, each by the smallest
    moves that clear them (13 Nov 2026: marks of nearby states and saddles sat on top of each other). A glyph moved
    off its point keeps a thin line to it and a dot where it belongs. Glyphs stay inside the axes."""
    if len(texts) + len(fixed) < 2 or not texts:
        return
    fig = ax.figure
    r = fig.canvas.get_renderer()
    pad = pad_pt * fig.dpi / 72.0
    n_move = len(texts)
    texts = list(texts) + list(fixed)  # ``fixed``: texts that stay where they are (path tags); the others clear them
    home, half = [], []
    for i, t in enumerate(texts):
        bp = t.get_bbox_patch()
        if bp is not None:
            t.update_bbox_position_size(r)
            b = bp.get_window_extent(r)
        else:
            b = t.get_window_extent(r)
        half.append(np.array([b.width / 2 + pad / 2, b.height / 2 + pad / 2]))
        # a glyph is centred on its point; a fixed text is its box
        home.append(np.array(ax.transData.transform(t.get_position()), float) if i < n_move
                    else np.array([(b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2]))
    pos = [h.copy() for h in home]
    frame = ax.get_window_extent(r)
    # a saddle (no circle) yields more than a state: states keep their places where they can
    weight = [0.25 if t.get_bbox_patch() is not None and "ddagger" not in t.get_text() else 1.0 for t in texts]
    weight = [w_ if i < n_move else 1e-9 for i, w_ in enumerate(weight)]
    moved = False
    for _ in range(iters):
        clean = True
        for i in range(len(texts)):
            for j in range(i + 1, len(texts)):
                d = pos[j] - pos[i]
                ox = half[i][0] + half[j][0] - abs(d[0])
                oy = half[i][1] + half[j][1] - abs(d[1])
                if ox <= 0 or oy <= 0:
                    continue
                clean = False
                # separate along the axis needing the shorter move
                if ox < oy:
                    step, k = ox, 0
                else:
                    step, k = oy, 1
                sgn = np.sign(d[k]) if d[k] != 0 else (1.0 if k == 1 else -1.0)
                wi, wj = weight[i], weight[j]
                pos[i][k] -= sgn * step * wi / (wi + wj) + 0.25 * sgn
                pos[j][k] += sgn * step * wj / (wi + wj) + 0.25 * sgn
        for i in range(n_move, len(texts)):  # fixed texts stay put
            pos[i] = home[i].copy()
        for i in range(n_move):  # inside the axes
            pos[i][0] = min(max(pos[i][0], frame.x0 + half[i][0]), frame.x1 - half[i][0])
            pos[i][1] = min(max(pos[i][1], frame.y0 + half[i][1]), frame.y1 - half[i][1])
        if clean:
            break
    inv = ax.transData.inverted()
    for i in range(n_move, len(texts)):
        pos[i] = home[i]
    for t, h, p_, hw in list(zip(texts, home, pos, half))[:n_move]:
        if np.hypot(*(p_ - h)) < 0.5:
            continue
        moved = True
        t.set_position(inv.transform(p_))
        # from the true point to the edge of the glyph's box
        d = h - p_
        sc = min(hw[0] / abs(d[0]) if d[0] else np.inf, hw[1] / abs(d[1]) if d[1] else np.inf, 1.0)
        edge = p_ + d * sc
        if not mark_home:  # a profile: the glyph already sits beside its point, no dot or line
            continue
        if np.hypot(*(h - edge)) > 1.0:
            (x0, y0), (x1, y1) = inv.transform([h, edge])
            ax.plot([x0, x1], [y0, y1], color=INK, lw=0.5, zorder=t.get_zorder() - 0.5, solid_capstyle="round")
        ax.plot(*inv.transform(h), "o", ms=1.6, color=INK, zorder=t.get_zorder() - 0.4)
    return moved


def lift_clear(ax, texts, s: np.ndarray, F: np.ndarray, gap_pt: float = 1.0) -> None:
    """Raise each text until its ink clears the curve (s, F) by ``gap_pt`` (13 Nov 2026: the dagger over a barrier
    sat on the curve), widening the y limits if the text would leave the axes."""
    if not texts:
        return
    r = ax.figure.canvas.get_renderer()
    o = np.argsort(s)
    ss = np.linspace(np.nanmin(s), np.nanmax(s), 12 * len(s))
    curve = np.column_stack([ss, np.interp(ss, s[o], F[o])])
    pad = gap_pt * ax.figure.dpi / 72.0
    for t in texts:
        for _ in range(40):
            bb = t.get_window_extent(r).padded(pad)
            if not bb.count_contains(ax.transData.transform(curve)):
                break
            x, y = t.get_position()
            y0, y1 = ax.get_ylim()
            t.set_position((x, y + 0.03 * (y1 - y0)))
        top = ax.transData.inverted().transform([[0, t.get_window_extent(r).y1]])[0][1]
        y0, y1 = ax.get_ylim()
        if top > y1:
            ax.set_ylim(y0, top + 0.02 * (y1 - y0))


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
        # A saddle found on another method's surface carries that surface's zero. Where its value is far from the
        # drawn string at the same place (EF-Tu GppNHp, switch-I plane: 17.3 against 10.3 on the i.i.d. string), an
        # absolute number beside the states' values would overstate the barrier: only the two heights are shown.
        P, Fs = np.array(e["string_xy"], dtype=float), np.array(e["F"], dtype=float)
        here = float(Fs[int(np.argmin(np.hypot(P[:, 0] - ts["xy"][0], P[:, 1] - ts["xy"][1])))])
        if abs(float(ts["F"]) - here) > 2.0:
            return "ts", "", rf"$+{a:.1f}$ / $+{b:.1f}$"
        return "ts", "", rf"${ts['F']:.1f}$ ($+{a:.1f}$ / $+{b:.1f}$)"
    return "inter", "i", rf"${m['F']:.1f}$, flat land"


def mark_info_F(D: dict, k: str) -> float:
    """-ln p shown for a mark (consensus value of a state or transition state, -ln p of an intermediate)."""
    m, doc = D["marks"][k], D["doc"]
    if m["kind"] == "state":
        return float(next(s["F"] for s in doc["states"] if s["id"] == m["id"]))
    return float(m.get("F", 0.0))


def draw_inset(fig, box, stem: str, labels: dict | None = None, avoid=(), arrows: bool = True, labels_inside: bool = False):
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.patches import FancyArrowPatch

    d = json.loads((INS / f"{stem}.json").read_text())
    img = plt.imread(INS / d["png"])
    h, w = img.shape[:2]
    FW, FH = fig.get_size_inches()
    x, y, bw, bh = box
    from matplotlib.transforms import Bbox

    cell = Bbox.from_bounds(x * FW * fig.dpi, y * FH * fig.dpi, bw * FW * fig.dpi, bh * FH * fig.dpi)
    if (bh * FH) / (bw * FW) > h / w:
        nh = bw * FW * h / w / FH
        y, bh = y + (bh - nh) / 2, nh
    else:
        nw = bh * FH * w / h / FW
        x, bw = x + (bw - nw) / 2, nw
    ax = fig.add_axes([x, y, bw, bh])
    ax.imshow(img)
    ax.set_axis_off()
    M = MOTION

    def deg(s: str) -> str:
        return rf"${s[:-1]}^\circ$" if s.endswith("°") else tex(s)

    tkw = dict(fontsize=FS["inset"] + M["fs_add"], color=M["color"], path_effects=[pe.withStroke(linewidth=1.8, foreground="white")])

    pt_per_px = 72.0 * bw * FW / w  # printed points per pixel of this inset
    small = float(np.clip(bw * FW / 1.25, 0.55, 1.0)) if M["halo"] else 1.0  # a heavy arrow is lighter in a small inset

    def arrow(p0=None, p1=None, *, lw: float, head: float, rad: float = 0.0, z: float = 6, path=None, shrink: float | None = None):
        """An arrow of the motion style, over a white outline where the style has one; in the heavy style its weight
        follows the printed size of the inset and of the arrow (a short heavy arrow is a blot)."""
        k = small
        if M["halo"]:
            pts_ = np.asarray(path.vertices if path is not None else [p0, p1], dtype=float)
            length = float(np.hypot(*np.diff(pts_, axis=0).T).sum()) * pt_per_px
            k *= float(np.clip(length / 20.0, 0.5, 1.0))
        lw, head = lw * k, head * max(k, 0.65)
        kw = dict(arrowstyle="-|>", lw=lw, color=M["color"], mutation_scale=head, zorder=z)
        if shrink is not None:
            kw.update(shrinkA=shrink, shrinkB=shrink)
        patch = FancyArrowPatch(path=path, **kw) if path is not None else FancyArrowPatch(p0, p1, connectionstyle=f"arc3,rad={rad}", **kw)
        if M["halo"]:
            patch.set_path_effects([pe.withStroke(linewidth=lw + M["halo"] * k, foreground="white")])
        ax.add_patch(patch)

    for a in d["arrows"] if arrows else []:
        if a.get("kind") in ("axis", "spin"):  # a rotation axis: dashed, and in later panels a rotation symbol with the angle
            from matplotlib.path import Path as MPath

            ax.plot([a["from"][0], a["to"][0]], [a["from"][1], a["to"][1]], ls=(0, (2.5, 1.5)), lw=0.8 if not M["halo"] else 1.1, color=INK, zorder=5)
            if a["kind"] == "spin":
                f0, f1 = np.array(a["from"]), np.array(a["to"])
                u = (f1 - f0) / np.linalg.norm(f1 - f0)
                n = np.array([-u[1], u[0]])
                c = f0 + 0.72 * (f1 - f0)
                r1, r2 = 0.085 * w, 0.03 * w
                ts = np.radians(np.linspace(-160, 150, 60))
                arrow(path=MPath(np.stack([c + r1 * np.cos(tt) * n + r2 * np.sin(tt) * u for tt in ts])), lw=max(1.2, M["lw"]),
                      head=max(7, M["head"] - 2))
                ax.text(*(c - 1.7 * r1 * n), deg(a["label"]), ha="center", va="center", zorder=7, **tkw)
            continue
        if np.hypot(a["to"][0] - a["from"][0], a["to"][1] - a["from"][1]) < M["min_frac"] * w:
            continue  # too short to read at the printed size
        if a.get("kind") == "swing":  # a domain's swing: a curved arrow from its first position, the angle at its midpoint
            arrow(a["from"], a["to"], lw=M["swing_lw"], head=M["swing_head"], rad=a.get("rad", 0), z=7)
            mx, my = (a["from"][0] + a["to"][0]) / 2, (a["from"][1] + a["to"][1]) / 2
            if a.get("label_at") == "bow":
                # outside the bow, at its apex (18 Nov 2026: two arcs that end side by side, chignolin's rings); the
                # control point of matplotlib's arc3 lies at mid + rad * (-dy, dx) in pixel coordinates
                p0_, p1_ = np.array(a["from"], dtype=float), np.array(a["to"], dtype=float)
                d_ = p1_ - p0_
                n_ = np.array([-d_[1], d_[0]]) / max(np.linalg.norm(d_), 1e-9) * np.sign(a.get("rad", 0) or 1.0)
                # the point of the bow the label stands at (``label_t`` along the arrow, its middle by default) and the
                # outward normal there; the arrow is the quadratic curve through the control point c_
                c_ = 0.5 * (p0_ + p1_) + abs(a.get("rad", 0)) * np.linalg.norm(d_) * n_
                tt = float(a.get("label_t", 0.5))
                apex = (1 - tt) ** 2 * p0_ + 2 * (1 - tt) * tt * c_ + tt ** 2 * p1_
                tan_ = 2 * (1 - tt) * (c_ - p0_) + 2 * tt * (p1_ - c_)
                nn_ = np.array([-tan_[1], tan_[0]]) / max(np.linalg.norm(tan_), 1e-9)
                n_ = nn_ if nn_ @ n_ > 0 else -nn_
                # the label clears the shaft by its own half extent along the bow's normal, in points (the strip crops
                # the inset after this call, so an offset in pixels of the image would not hold)
                lab_ = a.get("label", "")
                fs_ = tkw["fontsize"]
                half = 0.5 * (abs(n_[0]) * 0.55 * fs_ * max(len(lab_), 2) + abs(n_[1]) * 0.80 * fs_) + 0.5 * M["swing_lw"] + 2.5
                ax.annotate(deg(lab_), xy=tuple(apex), xytext=(half * n_[0], -half * n_[1]), textcoords="offset points",
                            ha="center", va="center", zorder=8, annotation_clip=False, **tkw)
            elif not M["halo"]:
                ax.text(mx, my - 0.07 * h, deg(a.get("label", "")), ha="center", va="bottom", zorder=8, **tkw)
            else:  # the heavy arrow keeps its angle clear of its shaft: beyond the head, along the arrow
                p0_, p1_ = np.array(a["from"], dtype=float), np.array(a["to"], dtype=float)
                u = (p1_ - p0_) / max(np.linalg.norm(p1_ - p0_), 1e-9)
                ax.text(*(p1_ + 0.035 * w * u), deg(a.get("label", "")), ha="left" if u[0] >= 0 else "right",
                        va="center" if abs(u[1]) < 0.5 else ("bottom" if u[1] < 0 else "top"), zorder=8, **tkw)
            continue
        arrow(a["from"], a["to"], lw=M["lw"], head=M["head"], rad=a.get("rad", 0), z=5 if not M["halo"] else 7,
              shrink=None if not M["halo"] else 0.0)
        if a.get("label"):
            if not M["halo"]:
                ax.text(a["to"][0] + 6, a["to"][1] - 6, tex(a["label"]), fontsize=FS["inset"], color=ARROW, ha="left", va="bottom")
            else:  # beyond the head, along the arrow
                p0_, p1_ = np.array(a["from"], dtype=float), np.array(a["to"], dtype=float)
                u = (p1_ - p0_) / max(np.linalg.norm(p1_ - p0_), 1e-9)
                at = p1_ + 0.03 * w * u
                if not labels_inside or (0.10 * w <= at[0] <= 0.90 * w and 0.08 * h <= at[1] <= 0.92 * h):
                    ax.text(*at, deg(a["label"]), ha="left" if u[0] >= 0 else "right",
                            va="center" if abs(u[1]) < 0.5 else ("bottom" if u[1] < 0 else "top"), zorder=9, **tkw)
                else:  # a framed inset whose arrow ends at the frame: the label inside the bow of the arrow, at its middle
                    n_ = np.array([-u[1], u[0]])
                    bow = -np.sign(a.get("rad", 0) or 1.0)  # the side of the chord away from the arrow's bulge
                    ax.text(*(0.5 * (p0_ + p1_) + bow * 0.07 * w * n_), deg(a["label"]), ha="center", va="center", zorder=9, **tkw)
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
        arrow(path=MPath(pts), lw=max(1.3, M["lw"]), head=max(8, M["head"] - 1))
        mid = t1 + dt / 2
        ax.text(c[0] + 1.45 * r * math.cos(mid), c[1] + 1.45 * r * math.sin(mid), deg(a["label"]), ha="center", va="center", zorder=7, **tkw)
    hg = d.get("hinge")
    if hg:
        # a hinge axis seen end-on (17 Nov 2026): its mark, and the turn about it as one large arrow swept past the
        # far rim of the group that turns (``rim``), in the sense of the turn, with the angle of the best-fit rotation.
        # The arrow is a symbol: it is far longer than the rim's true path, which the grey first position shows.
        import math

        from matplotlib.path import Path as MPath

        c = np.array(hg["at"])
        ax.plot(*c, marker="o", ms=5.2, mfc="white", mec=INK, mew=0.9, zorder=8)
        ax.plot(*c, marker="o", ms=1.7, color=INK, zorder=9)
        v = np.array(hg["rim"]) - c
        R, a0 = float(np.hypot(*v)) * hg.get("r_frac", 1.06), math.atan2(v[1], v[0])
        half = math.radians(hg.get("half_span", 26.0))
        ts = np.linspace(a0 - half, a0 + half, 60) if hg.get("sense", 1.0) > 0 else np.linspace(a0 + half, a0 - half, 60)
        arrow(path=MPath(np.stack([c[0] + R * np.cos(ts), c[1] + R * np.sin(ts)], 1)), lw=M["swing_lw"] + 0.3, head=M["swing_head"] + 2, z=8)
        ax.text(c[0] + (R - 0.085 * w) * math.cos(ts[-1]), c[1] + (R - 0.085 * w) * math.sin(ts[-1]), deg(hg["label"]), ha="center",
                va="center", zorder=9, **{**tkw, "fontsize": tkw["fontsize"] + 1.0})
    place_labels(ax, img, d["anchors"], labels or {}, avoid, frame=cell)
    return ax, (x, y, bw, bh)


def place_labels(ax, img, anchors: dict, labels: dict, avoid=(), frame=None) -> None:
    """Residue labels of an inset, each at the free spot nearest its anchor (13 Nov 2026: labels clashed with the
    state headings and lay on the atoms). Candidates ring the anchor (or the hand-set offset of a ``(label, dx, dy)``
    entry); a spot costs the share of drawn pixels under the label, heavily any overlap with ``avoid`` (display boxes
    of the headings), with a label already placed or with the edge of the image, and a little its distance. A label
    moved well away from its anchor gets a thin leader to it."""
    from matplotlib import patheffects as pe

    if not labels:
        return
    fig = ax.figure
    r = fig.canvas.get_renderer()
    h, w = img.shape[:2]
    rgb = img[..., :3].astype(float)
    if rgb.max() > 1.0:
        rgb = rgb / 255.0
    drawn = rgb.min(axis=2) < 0.92
    if img.shape[2] == 4:
        drawn &= img[..., 3] > (0.2 if img.dtype.kind == "f" else 51)
    inv = ax.transData.inverted()
    pad = 1.2 * fig.dpi / 72.0  # points of clear space around a label
    taken = [b.padded(pad) for b in avoid]
    frame = frame if frame is not None else ax.get_window_extent(r)  # the cell: a label may sit beside the image
    for key, text in labels.items():
        if key not in anchors:
            continue
        ax0, ay0 = anchors[key]
        sx, sy = ax0, ay0
        if isinstance(text, tuple):  # (label, dx, dy): the preferred spot, in pixels of the inset
            text, dx, dy = text
            sx, sy = ax0 + dx, ay0 + dy
        t = ax.text(sx, sy, tex(text), fontsize=FS["inset"], ha="center", va="center", color=INK, zorder=6,
                    path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
        best = None
        for rad in (0.0, 0.05, 0.08, 0.11, 0.14, 0.18, 0.23, 0.28, 0.34, 0.40):
            for ang in (np.linspace(0, 2 * np.pi, 24, endpoint=False) if rad else [0.0]):
                px, py = sx + rad * w * np.cos(ang), sy + rad * w * np.sin(ang)
                t.set_position((px, py))
                bb = t.get_window_extent(r)
                (ix0, iy1), (ix1, iy0) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])  # image rows grow downward
                c0, c1 = int(max(0, np.floor(ix0))), int(min(w, np.ceil(ix1)))
                r0, r1 = int(max(0, np.floor(iy0))), int(min(h, np.ceil(iy1)))
                cover = drawn[r0:r1, c0:c1].sum() / max((ix1 - ix0) * (iy1 - iy0), 1.0)  # off the image is free
                outside = not (frame.x0 <= bb.x0 and bb.x1 <= frame.x1 and frame.y0 <= bb.y0 and bb.y1 <= frame.y1)
                clash = sum(bb.overlaps(o) for o in taken)
                cost = 2.0 * cover + 10.0 * clash + 10.0 * outside + 0.6 * rad
                if best is None or cost < best[0] - 1e-9:
                    best = (cost, px, py, bb)
            if best is not None and best[0] < 0.06 + 0.6 * rad:  # good enough: stop at the nearest ring
                break
        _c, px, py, bb = best
        t.set_position((px, py))
        taken.append(bb.padded(pad))
        (bx0, by1), (bx1, by0) = inv.transform([[bb.x0, bb.y0], [bb.x1, bb.y1]])
        on_label = bx0 <= ax0 <= bx1 and by0 <= ay0 <= by1
        if np.hypot(px - ax0, py - ay0) > 0.09 * w and not on_label:  # far from its residue: a leader from the label's edge
            cx = min(max(ax0, inv.transform([[bb.x0, 0]])[0][0]), inv.transform([[bb.x1, 0]])[0][0])
            ys = sorted(inv.transform([[0, bb.y0], [0, bb.y1]])[:, 1])
            cy = min(max(ay0, ys[0]), ys[1])
            ax.plot([cx, ax0], [cy, ay0], color=INK, lw=0.4, alpha=0.8, zorder=5, solid_capstyle="round")


#: The shallow hollows (too shallow to count as states) are no longer marked on the surfaces.
DRAW_HOLLOWS = False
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
        ax.set_ylabel(f"marginal {F_LABEL}", fontsize=FS["label"], labelpad=2)
        ax.tick_params(labelsize=FS["tick"])
        fit_label(ax, "x", ax.get_position().width * ax.figure.get_size_inches()[0] + 0.04)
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
    ax.set_ylabel(f"marginal {F_LABEL}", fontsize=FS["label"], labelpad=2)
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
P_W, P_RIGHT = 1.45, 0.10  # profile axes: width, right margin (room for the last tick label)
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
#: Offset (points) of the crystal's name from its star: Src's 2SRC goes above, clear of state 1 beside it.
CRYSTAL_LABEL_AT = {"kinase": (2, 7)}
ENTRY = 0.97  # where a leader enters its inset, as a fraction of the inset width (clear of the header text at the left)


def draw_row(fig, t: str, tag: str = "", y0: float = 0.0, title: str | None = None, extra_insets=(), single_stem: str | None = None,
             single_panel=None, single_note: str | None = None, extra_panel=None, p_w: float | None = None,
             single_cell_w: float = 1.15, only_keys=None, h: float | None = None, single_zoom: str | None = None,
             single_zoom_note: str | None = None, drop_marginal: bool = False, height_cap: float | None = None,
             locator: dict | None = None, single_zooms: list | None = None, lead_inset: str | None = None,
             extra_marks=(), ytick_step: float | None = None, grid_rows: int | None = None, stems: dict | None = None,
             inset_x: dict | None = None, inset_labels: dict | None = None, zoom_link: tuple | None = None,
             profile_path: int | None = None, p_x: float | None = None, profile_fs: float = 1.0,
             profile_row: bool = False, p_top: float = 0.20, skip_marks=(), add_marks=()) -> None:
    """One case in one row of ``fig`` starting y0 inches from the bottom: landscape (left), the structures in a grid fed
    by leader lines (middle), the profile along the string and the energetics (right).

    ``extra_insets``: (stem, caption) pairs appended to the structure grid without a mark or leader (an overlay on an
    experimental structure); ``single_stem``: the inset drawn for a one-state target instead of its path inset;
    ``single_panel``: a callable given axes to the right of that structure; ``single_note``: a line under it;
    ``extra_panel``: a callable given a third axes under the profile and energetics; ``only_keys``: the marks whose
    structures are drawn (all rendered ones when None); ``drop_marginal`` (one structure only): no marginal, and the
    right column holds the close-up ``single_zoom`` (stem) with its note ``single_zoom_note``.

    ``grid_rows``: the number of rows of the structure grid (default: two when the structures do not fit one row);
    ``stems``: mark -> the inset drawn for it instead of its path inset; ``inset_x``: mark -> the part of its cell's
    width the inset takes (fractions); ``inset_labels``: mark -> the labels of its inset; ``zoom_link``: (a, b), the
    inset of mark b is a framed close-up of the dashed box ``zoombox0`` in the inset of mark a (17 Nov 2026, the
    ternary complex: the whole complex over a close-up of domain I); ``profile_path``: the right column shows this
    independent path alone, on its own axis (the other paths of the route go to ``draw_branches``); ``p_x``: the left
    edge of the right column, inches (default: against the right margin); ``profile_fs``: the factor by which the
    labels and marks of the right column grow (a row whose profiles are drawn much taller than usual);
    ``profile_row``: the two profiles side by side, each ``p_w`` wide, in place of one over the other (a row kept low),
    with ``p_top`` their top margin in inches (0.30 matches the landscape's, which keeps the landscape as tall);
    ``skip_marks``: marks left off the landscape and out of the row (17 Nov 2026, the user on the hollow of the aurodox
    plane that lies on no path: "Can we skip 10 even in the FES?"); ``add_marks``: marks of the analysis that the route
    does not list, put on the landscape and on the profile all the same (17 Nov 2026: the transition states of the
    aurodox pose plane, whose route is thinned to its states, ``eftu_complexes.thin_route``)."""
    from matplotlib import patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.lines import Line2D

    W, Hf = fig.get_size_inches()
    P_W = p_w if p_w is not None else globals()["P_W"]  # the right column's width for this row
    D = load(t, tag)
    if add_marks:
        D = {**D, "route": {**D["route"], "order": D["route"]["order"] + [k for k in add_marks if k not in D["route"]["order"]]}}
    doc, S, route = D["doc"], D["S"], D["route"]
    idx = LS / f"{t}{tag}_insets.json"
    rendered = {r["key"] for r in json.loads(idx.read_text())} if idx.is_file() else set()
    allk = [k for k in route["order"] if k in D["marks"] and k not in set(skip_marks)]
    keys = [k for k in allk if k in rendered]
    if only_keys is not None:  # a chosen subset of the rendered structures (a crowded route: the rest stay in the supplement)
        keys = [k for k in keys if k in set(only_keys)]
    items = [(k, f"path_{t}{tag}_{k}", None) for k in keys] + [(None, stem, head) for stem, head in extra_insets]
    if lead_inset:
        # a view of the whole molecule as the first cell of the grid, with a dashed box that opens into the first
        # structure's inset (framed); the structures keep equal cells (user, 15 Nov 2026)
        items.insert(0, (None, lead_inset, None))
    n = len(items)
    rows = grid_rows or (2 if n > ONE_ROW_MAX else 1)
    H = h if h is not None else ROW_H[rows]  # ``h`` overrides the layout's row height (a shorter two-row grid)
    single = not route["steps"]
    path = None if single else route_path(D)
    ener = None if single else energetics_along(t, D, path)
    drag = [] if single else drag_along(t, tag, path)
    ppath, psteps = path, route["steps"]  # what the right column shows: the whole route, or one of its paths
    if profile_path is not None and not single:
        psteps = path_steps(route, profile_path)
        ppath = route_path({**D, "route": {**route, "steps": psteps}})
        ener, drag = None, drag_one(t, tag, profile_path, ppath)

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
    if height_cap is not None:  # the surface drawn to this height wherever the pooled estimate reaches it (Src, 15 Nov 2026)
        cap, main = height_cap, np.isfinite(Fd) & (Fd <= height_cap)
    xc, yc = 0.5 * (S["xe"][1:] + S["xe"][:-1]), 0.5 * (S["ye"][1:] + S["ye"][:-1])
    # filled contours at fine levels: a smooth surface at any zoom (bins show as blocks when an axis is enlarged)
    pcm = ax.contourf(xc, yc, np.where(main, np.minimum(Fd, cap), np.nan).T, levels=np.linspace(0, cap, 65), cmap=cmap,
                      vmin=0, vmax=cap, antialiased=True)
    pcm.set_rasterized(True)
    pcm.set_edgecolor("face")  # no hairline seams between the filled bands
    c_step = 2 if cap <= 20 else 3  # fewer contour lines on a taller scale
    ax.contour(xc, yc, np.where(main, Fd, np.nan).T, levels=np.arange(c_step, cap, c_step), colors="white", linewidths=0.3, alpha=0.7)
    if path is not None:
        draw_paths_on_plane(ax, path)
    # axes: the well-sampled part (-ln p <= CAP - 4), every mark and the strings, with a margin (stray far islands
    # of the biased cells do not stretch them)
    reach = main if (one or height_cap is not None) else np.isfinite(Fd) & ((Fd <= CAP - 4) | (D["iid_ess"] >= 1.0))  # or where i.i.d. draws went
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
        ax.annotate(name, (sx, sy), xytext=CRYSTAL_LABEL_AT.get(t, (4, 3)), textcoords="offset points", fontsize=FS["inset"], color=INK,
                    ha="left", va="bottom", zorder=12, path_effects=[pe.withStroke(linewidth=1.6, foreground="white")])
    if locator:
        # a small map of the whole plane: the sampled region and experimental structures that lie outside the landscape
        if locator.get("room_x"):  # room beside the surface, so that the map covers none of it
            x0_, x1_ = ax.get_xlim()
            ax.set_xlim(x0_, x1_ + locator["room_x"] * (x1_ - x0_))
        lax = ax.inset_axes(locator.get("box", [0.57, 0.60, 0.41, 0.38]))
        lx = [p_[0] for p_ in locator["stars"].values()] + [S["xe"][0], S["xe"][-1]]
        ly = [p_[1] for p_ in locator["stars"].values()] + [S["ye"][0], S["ye"][-1]]
        pad_ = locator.get("pad", 0.14)  # margin round the map's content, a fraction of its extent (labels need room)
        mx_, my_ = pad_ * (max(lx) - min(lx)), pad_ * (max(ly) - min(ly))
        lax.contourf(xc, yc, np.where(main, 1.0, np.nan).T, levels=[0.5, 1.5], colors=["#5f8fa8"])
        for name, (sx, sy) in locator["stars"].items():
            lax.plot(sx, sy, marker="*", ms=6, mfc="white", mec=INK, mew=0.6, ls="none", zorder=5)
            lax.annotate(name, (sx, sy), xytext=locator.get("label_at", {}).get(name, (3, 3)), textcoords="offset points",
                         fontsize=FS["tick"] - 1.5, color=INK, ha="left", va="bottom", zorder=6)
        if locator.get("line"):  # a dragged line across the plane (Src, 17 Nov 2026), dashed
            (qx0, qy0), (qx1, qy1) = locator["line"]
            lax.plot([qx0, qx1], [qy0, qy1], color=DRAG_STYLE["amber"]["color"], lw=0.7, ls=(0, (2.5, 1.6)), zorder=4)
        lax.set_xlim(min(lx) - mx_, max(lx) + mx_)
        lax.set_ylim(min(ly) - my_, max(ly) + my_)
        lax.set_xticks(locator.get("ticks", [0, 4, 8]))
        lax.set_yticks(locator.get("ticks", [0, 4, 8]))
        lax.tick_params(labelsize=FS["tick"] - 2.0, pad=1, length=1.5, width=0.4)
        lax.set_facecolor("white")
        for sp in lax.spines.values():
            sp.set_linewidth(0.5)
    if ytick_step:  # a tall landscape keeps round ticks (Src, 17 Nov 2026)
        from matplotlib.ticker import MultipleLocator

        ax.yaxis.set_major_locator(MultipleLocator(ytick_step))
    ax.set_xlabel(cv_label(doc["cv_x"]), fontsize=FS["label"], labelpad=1.5)
    ax.set_ylabel(cv_label(doc["cv_y"], short=ONE_ROW_MAX > 2), fontsize=FS["label"], labelpad=1.5)
    ax.tick_params(labelsize=FS["tick"], pad=1.5)
    # the x label may reach into the gutter as long as the leaders' columns can start right of it; wider, two lines
    fit_label(ax, "x", L_W + 2 * (GUTTER - 0.22))
    fit_label(ax, "y", H - 0.18 - (0.22 if FS["label"] > 8.0 else 0.0))  # centred on the axes, which sit 0.05 in above the row's middle
    lab_right = ax.xaxis.label.get_window_extent(fig.canvas.get_renderer()).x1 / fig.dpi
    cax = fig.add_axes(F(L_LEFT + L_W - CBAR_W - 0.15, H - 0.20, CBAR_W, 0.055))
    cb = fig.colorbar(pcm, cax=cax, orientation="horizontal")
    cb.ax.tick_params(labelsize=FS["cbar"], length=1.5, pad=1, top=True, bottom=False, labeltop=True, labelbottom=False)
    cb.set_ticks([0, cap / 2, cap])
    cb.outline.set_linewidth(0.4)
    fig.text(*P(L_LEFT + L_W - CBAR_W - 0.20, H - 0.172), F_LABEL, fontsize=FS["cbar"], ha="right", va="center")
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
    gl = {}  # the glyph of each mark on the landscape (moved off its point when marks crowd)
    for k in allk:
        kind, gtext, _ = mark_info(D, k)
        a_ = zax if k in zoomed else ax
        glyph(a_, *D["marks"][k]["xy"], kind, gtext,
              size=FS["glyph"] - 0.6 - (1.0 * (k in zoomed)) - (1.2 * (kind == "ts")))  # a smaller dagger between close states
        gl[k] = a_.texts[-1]
    declutter(ax, [gl[k] for k in allk if k not in zoomed])
    if zax is not None:
        declutter(zax, [gl[k] for k in allk if k in zoomed])
    for ex, ey, etext in extra_marks:  # minima kept off the route (resolved by one method only): dotted, no structure
        glyph(ax, ex, ey, "inter", etext, size=FS["glyph"] - 0.6)
    for h in (doc.get("shallow_hollows", []) if DRAW_HOLLOWS else []):
        if any(np.hypot((h["xy"][0] - st["xy"][0]) / (S["xe"][1] - S["xe"][0]),
                        (h["xy"][1] - st["xy"][1]) / (S["ye"][1] - S["ye"][0])) <= 3 for st in doc["states"]):
            continue  # another method's reading of a state's own basin
        ax.plot(*h["xy"], "o", ms=5.0, mfc="white", mec=INK, mew=0.6, ls="none", zorder=9, alpha=0.9)
        ax.plot(*h["xy"], "o", ms=1.5, color=INK, zorder=10)

    # --- the structure grid
    gx0 = L_LEFT + L_W + GUTTER
    gx1 = W - P_RIGHT - P_W - 0.42 * profile_fs  # leave the profile's y label its room
    # the top row holds the first half (rounded up) in path order, the bottom row the rest, each row's cells sharing
    # its width; for an odd count the bottom row's insets sit centred under the top row's
    per_row = [-(-n // rows), n // rows] if rows == 2 else [n]
    top_y, bot_y = H - 0.04 - BAND, 0.04 + BAND  # the grid between the two leader bands
    lead_ax = None
    cw = (gx1 - gx0) / max(per_row[0], 1)
    if single and not MARGINAL_POOLED:
        bot_y += LEG_H - BAND  # a strip under the one structure for the methods' legend (its leader comes from above)
    rh = (top_y - bot_y) / rows
    cells = {}
    inset_axes = {}
    for j, (k, stem, head_text) in enumerate(items):
        r, c = (0, j) if j < per_row[0] else (1, j - per_row[0])
        off = (per_row[0] - per_row[r]) * cw / 2
        cx0, cy0 = gx0 + off + c * cw, top_y - (r + 1) * rh
        if k is None:  # an overlay on an experimental structure (its caption at the outer edge, no mark, no leader)
            if callable(stem):  # or a small panel drawn into the cell
                stem(fig.add_axes(F(cx0 + 0.40, cy0 + 0.30, cw - 0.62, rh - 0.42)))
                continue
            _la, _lr = draw_inset(fig, F(cx0 + 0.03, cy0 + 0.03, cw - 0.06 - (0.16 if stem == lead_inset else 0.0), rh - 0.06), stem, None)
            if stem == lead_inset:  # the whole view: no heading; its dashed box is drawn with the first structure
                lead_ax = _la
                continue
            gx, gy = P(cx0 + 0.06, cy0 + (rh - 0.10 if not (rows == 2 and r == 1) else 0.10))
            fig.text(gx, gy, head_text, ha="left", va="center", fontsize=FS["head"] - 1.0, zorder=12,
                     path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
            continue
        # (18 Nov 2026: close-ups beside the whole view need its cell capped too, with or without a panel at their right)
        cell_w = min(cw, single_cell_w) if (single and (single_panel is not None or single_zooms)) else cw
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
        # the value inside the cell, against its outer edge (13 Nov 2026: a centred value of three lines reached into
        # the leader band); the mark beside the value's line nearest that edge
        gx, gy = P(cx0 + 0.11, cy0 + (rh - 0.03 if outer_top else 0.03))
        head = fig.text(gx + 0.105 / W, gy, value, ha="left", va="top" if outer_top else "bottom", fontsize=fs, zorder=12,
                        linespacing=1.05, path_effects=[pe.withStroke(linewidth=2.2, foreground="white")])
        # the value ends before the leader's entry into the cell (and so before the next cell's mark)
        room = (cw * ENTRY - 0.11 - 0.105 - 0.05) * fig.dpi
        wide = head.get_window_extent(fig.canvas.get_renderer()).width
        if wide > room:
            head.set_fontsize(max(fs * room / wide, fs - (1.5 if FS["head"] <= 8.0 else 3.0)))
        lh = 1.05 * head.get_fontsize() / 72.0 / Hf  # one line, in figure fractions
        gy_mark = gy - 0.52 * lh if outer_top else gy + 0.5 * lh
        glyph(fig, gx, gy_mark, kind, gtext, size=FS["glyph"], transform=fig.transFigure, z=12)
        # the heading first, so that the residue labels of the structure keep clear of it
        rr = fig.canvas.get_renderer()
        heads = []
        for a in fig.texts[-2:]:  # the mark's glyph (its circle) and the value
            if a.get_bbox_patch() is not None:
                a.update_bbox_position_size(rr)
                heads.append(a.get_bbox_patch().get_window_extent(rr))
            heads.append(a.get_window_extent(rr))
        # the structure keeps clear of its heading: the inset box ends where the heading's band begins
        from matplotlib.transforms import Bbox

        hb = Bbox.union(heads)
        h_lo, h_hi = hb.y0 / fig.dpi - y0, hb.y1 / fig.dpi - y0  # row inches
        ib0, ib1 = cy0 + 0.03, cy0 + rh - 0.03
        if outer_top:
            ib1 = min(ib1, h_lo - 0.02)
        else:
            ib0 = max(ib0, h_hi + 0.02)
        if single and single_note:  # the note under the structure (two lines) keeps clear of its inset
            ib0 = max(ib0, bot_y + 0.24)
        fx0_, fx1_ = (inset_x or {}).get(k, (0.0, 1.0))  # the part of the cell's width this inset takes
        _a, real = draw_inset(fig, F(cx0 + 0.03 + fx0_ * (cell_w - 0.06), ib0, (fx1_ - fx0_) * (cell_w - 0.06), ib1 - ib0),
                              single_stem if (single and single_stem) else (stems or {}).get(k, stem),
                              (inset_labels or {}).get(k, LABELS.get(t) if k == keys[0] else None), avoid=heads)
        inset_axes[k] = _a
        cells[k] = (r, real, hb.x1 / fig.dpi, cx0 + cell_w - 0.03)  # + the heading's right end, the cell's right edge
        if lead_inset and lead_ax is not None and k == keys[0]:
            # the first structure's inset is cut from the whole view: a dashed box there, two thin lines to its frame
            from matplotlib.patches import ConnectionPatch, Rectangle

            wj = json.loads((INS / f"{lead_inset}.json").read_text())["anchors"]
            cs = [wj[f"zoombox0:{q}"] for q in range(4)]
            bx0, bx1 = min(c_[0] for c_ in cs), max(c_[0] for c_ in cs)
            by0, by1 = min(c_[1] for c_ in cs), max(c_[1] for c_ in cs)
            lead_ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)),
                                        clip_on=False, zorder=20))
            _a.add_patch(Rectangle((0, 0), 1, 1, transform=_a.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
            for (qx, qy), (fx_, fy_) in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
                fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=lead_ax.transData, xyB=(fx_, fy_), coordsB=_a.transAxes,
                                               color=INK, lw=0.4, alpha=0.8, zorder=19))
            lead_ax = None
        if single and single_zooms:
            # framed close-ups beside the whole view, each cut from it: a dashed box in the whole view marks the
            # region, two thin lines join it to its frame (the close-ups keep the camera of the whole view)
            from matplotlib.patches import ConnectionPatch, Rectangle

            wj = json.loads((INS / f"{single_stem}.json").read_text())["anchors"]
            zx0, zx1, zgap = cx0 + cell_w + 0.24, gx1 + 0.30, 0.10
            z_top, z_bot = ib1, bot_y + 0.02
            zh_ = (z_top - z_bot - zgap * (len(single_zooms) - 1)) / len(single_zooms)
            for i_, zd in enumerate(single_zooms):
                za, _zr = draw_inset(fig, F(zx0, z_top - (i_ + 1) * zh_ - i_ * zgap, zx1 - zx0, zh_), zd["stem"], zd.get("labels"))
                za.add_patch(Rectangle((0, 0), 1, 1, transform=za.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
                cs = [wj[f"zoombox{zd['box']}:{q}"] for q in range(4)]
                bx0, bx1 = min(c_[0] for c_ in cs), max(c_[0] for c_ in cs)
                by0, by1 = min(c_[1] for c_ in cs), max(c_[1] for c_ in cs)
                _a.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)),
                                       clip_on=False, zorder=20))
                for (qx, qy), (fx_, fy_) in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
                    fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=_a.transData, xyB=(fx_, fy_), coordsB=za.transAxes,
                                                   color=INK, lw=0.4, alpha=0.8, zorder=19))
                if zd.get("label") and zd.get("label_above"):  # over the frame, where a narrow close-up has no room for it
                    za.text(0.0, 1.03, zd["label"], transform=za.transAxes, ha="left", va="bottom", fontsize=FS["legend"], zorder=21)
                elif zd.get("label"):  # in a corner of the frame, on white
                    za.text(0.03, 0.04, zd["label"], transform=za.transAxes, ha="left", va="bottom", fontsize=FS["legend"], zorder=21,
                            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none", alpha=0.85))
        elif single and single_panel is not None:
            single_panel(fig.add_axes(F(cx0 + cell_w + 0.42, bot_y + 0.40, gx1 - (cx0 + cell_w + 0.42) - 0.30, rh - 0.60)))
        if single and single_note:
            fig.text(*P(cx0 + 0.02, bot_y + 0.08), single_note, ha="left", va="center", fontsize=FS["legend"], zorder=12)

    if zoom_link and all(k_ in inset_axes for k_ in zoom_link):
        # the second inset is a close-up of the dashed box in the first: the box there, a frame here, two thin lines
        from matplotlib.patches import ConnectionPatch, Rectangle

        ka_, kb_ = zoom_link
        a_ax, b_ax = inset_axes[ka_], inset_axes[kb_]
        wj = json.loads((INS / f"{(stems or {}).get(ka_, f'path_{t}{tag}_{ka_}')}.json").read_text())["anchors"]
        cs = [wj[f"zoombox0:{q}"] for q in range(4)]
        bx0, bx1 = min(c_[0] for c_ in cs), max(c_[0] for c_ in cs)
        by0, by1 = min(c_[1] for c_ in cs), max(c_[1] for c_ in cs)
        a_ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)), clip_on=False, zorder=20))
        b_ax.add_patch(Rectangle((0, 0), 1, 1, transform=b_ax.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
        below = b_ax.get_position().y1 <= a_ax.get_position().y0 + 1e-6
        links = (((bx0, by1), (0, 1)), ((bx1, by1), (1, 1))) if below else (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0)))
        for (qx, qy), (fx_, fy_) in links:
            fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=a_ax.transData, xyB=(fx_, fy_), coordsB=b_ax.transAxes,
                                           color=INK, lw=0.4, alpha=0.8, zorder=19))

    # --- leaders: right from the mark to its gutter column, up/down to its level in the band, across, into the inset
    r_mark = 0.075  # in: the leader starts at the edge of the mark

    def from_top(r: int) -> bool:  # the top row of a two-row grid, and a one-state figure's inset (its legend is below)
        return (r == 0 and rows == 2) or single
    legs = []
    for k in keys:
        fx, fy = fig.transFigure.inverted().transform((zax if k in zoomed else ax).transData.transform(gl[k].get_position()))
        r, (bx_, by_, bw_, bh_), head_x1, cell_x1 = cells[k]
        # ``leader_via_y`` of a mark (data units): its leader leaves the mark vertically to that height and runs right
        # from there, clear of the glyphs and the string beside the mark
        via = D["marks"][k].get("leader_via_y")
        if via is not None:
            via = fig.transFigure.inverted().transform(ax.transData.transform((D["marks"][k]["xy"][0], via)))[1] * Hf - y0
        legs.append({"k": k, "fx": fx * W, "fy": fy * Hf - y0, "via": via, "tx": min(max((bx_ + bw_ * ENTRY) * W, head_x1 + 0.04), cell_x1),
                     "edge": (by_ + bh_) * Hf - y0 if from_top(r) else by_ * Hf - y0,
                     "band": "top" if from_top(r) else "bottom"})
    nl = len(legs)  # leaders: one per marked structure (an overlay inset has none)
    g_lo = max(L_LEFT + L_W, lab_right) + 0.05  # clear of the landscape's x label
    g_hi = L_LEFT + L_W + GUTTER - 0.05
    gcols = [g_lo + i * (g_hi - g_lo) / max(nl - 1, 1) for i in range(nl)]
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
    px = p_x if p_x is not None else W - P_RIGHT - P_W
    if title:
        fig.text(*P(0.02, H - 0.05), title, fontproperties=bold(FS["title"]), ha="left", va="top")
    if single and drop_marginal:
        # the marginal is dropped, so the methods' legend is drawn alone (no pooled entry: its line was the marginal's);
        # the free right column takes a close-up of the moving segments (``single_zoom``) at its top
        from matplotlib.lines import Line2D

        methods = D.get("surface_methods", sorted(k[2:] for k in D["S"] if k.startswith("F_")))
        seen, handles = set(), []
        for m in methods:
            b = m.removesuffix("_nofreeze")
            if b in seen:
                continue
            seen.add(b)
            handles.append(Line2D([], [], color=MCOL.get(b, INK), lw=0.9, label=MNAME.get(b, b)))
        if not MARGINAL_POOLED and not single_zooms:  # in the strip under the structure, as the methods' legend always was
            # (not with the framed close-ups: no line of that figure is drawn per method)
            fig.legend(handles=handles, fontsize=FS["legend"], frameon=False, loc="lower left",
                       bbox_to_anchor=P(gx0 + 0.02, 0.06), handlelength=1.8, ncol=3, columnspacing=1.0, borderaxespad=0,
                       labelspacing=0.25)
        if single_zooms and single_panel is not None:  # the close-ups sit beside the whole view: the panel takes the right column
            if callable(single_panel):
                single_panel(fig.add_axes(F(px + 0.50, 0.42, P_W - 0.50 - 0.36, H - 0.42 - 0.34)))
            else:  # two panels, one over the other (Src, 17 Nov 2026: the residue panel over the dragged energy)
                top_p, bot_p = single_panel
                free = H - 0.42 - 0.34 - 0.50  # the two axes' heights; 0.50 in between them for the upper x label
                bot_p(fig.add_axes(F(px + 0.50, 0.42, P_W - 0.50 - 0.36, 0.50 * free)))
                top_p(fig.add_axes(F(px + 0.50, 0.42 + 0.50 * free + 0.50, P_W - 0.50 - 0.36, 0.50 * free)))
        if single_zoom:
            zh = P_W * 0.95
            zy = H - 0.10 - zh
            draw_inset(fig, F(px, zy, P_W, zh), single_zoom, None)
            if single_zoom_note:
                fig.text(*P(px + P_W / 2, zy - 0.09), single_zoom_note, ha="center", va="center", fontsize=FS["legend"],
                         zorder=12)
        return
    if single:
        # one structure leaves the right of its cell free: the methods' legend goes there
        marginals(fig.add_axes(F(px, 0.40, P_W, H - 0.40 - 0.12)), D, MARGINAL_AXIS.get(t, "y"),
                  legend_at=None if MARGINAL_POOLED else P(gx0 + 0.02, 0.06))
        return
    fs_saved = dict(FS)
    if profile_fs != 1.0:  # the labels and marks of an enlarged right column grow with it (restored at the end)
        for k_ in FS:
            FS[k_] = FS[k_] * profile_fs
    have_e = bool(drag) or (ener is not None and np.isfinite(ener["med"]).sum() >= 5)  # the lower panel: dragged energy, else energetics
    if have_e and extra_panel is not None:  # a third panel under the energetics (per-residue comparison)
        # three stacked panels share the row height: 0.40 in under the lowest for its x label, 0.22 in between the
        # lower two for the energetics' x label, 0.14 in under the profile (its x tick labels are hidden), 0.14 at top
        avail = H - 0.14 - 0.40 - 0.22 - 0.14
        xh = min(0.36, max(0.30, 0.30 * avail))
        ax_x = fig.add_axes(F(px, 0.40, P_W, xh))
        ae = fig.add_axes(F(px, 0.40 + xh + 0.22, P_W, xh))
        ap = fig.add_axes(F(px, 0.40 + 2 * xh + 0.36, P_W, avail - 2 * xh))
        extra_panel(ax_x)
    elif have_e and profile_row:
        # ``p_top`` 0.30 gives the two profiles the landscape's own top margin, so the landscape is at least as tall as
        # they are (21 Nov 2026, the user on the GTP figure: "The height of the FES should at least be as much as the
        # string panels!!"); the default keeps the lower rows as they were
        ap = fig.add_axes(F(px, 0.40, P_W, H - 0.40 - p_top))
        ae = fig.add_axes(F(px + P_W + 0.66, 0.40, P_W, H - 0.40 - p_top))
    elif have_e:
        ap = fig.add_axes(F(px, 0.40 + (H - 0.52) * 0.45 + 0.06, P_W, (H - 0.52) * 0.55 - 0.06))
        ae = fig.add_axes(F(px, 0.40, P_W, (H - 0.52) * 0.45 - 0.06))
    else:
        ap, ae = fig.add_axes(F(px, 0.40, P_W, H - 0.52)), None
    for a, b, _f in ppath["plateaus"]:
        ap.axvspan(a, b, color=PLATEAU, lw=0, zorder=0)
    plot_along(ap, ppath, ppath["F"], color=INK, lw=1.0, zorder=2)
    mark_paths_on_profile(ap, ppath, *([] if ae is None else [ae]))
    fin = np.isfinite(ppath["F"])
    Fr = ppath["F"][fin]
    placed_glyphs: list[tuple[float, float]] = []
    daggers = []
    for k in allk:
        s_k = ppath["at"].get(k)
        if s_k is None:
            continue
        kind, gtext, _ = mark_info(D, k)
        yk = height_on_route(ppath, D["marks"][k]["xy"])
        if kind == "ts":  # the dagger sits just above the maximum it marks, the curve left whole
            yk += 0.05 * (Fr.max() - Fr.min() + 2.0)
        span_s, span_f = max(float(np.nanmax(ppath["s"]) - np.nanmin(ppath["s"])), 1.0), float(Fr.max() - Fr.min() + 2.0)
        if kind != "ts":  # states of overlaid branches keep apart; a state keeps its place beside a dagger
            while any(abs(s_k - a) < 0.06 * span_s and abs(yk - b) < 0.15 * span_f for a, b in placed_glyphs):
                yk += 0.16 * span_f
            placed_glyphs.append((s_k, yk))
        glyph(ap, s_k, yk, kind, gtext, size=FS["glyph"] - 0.8, box=False)
        if kind == "ts":
            daggers.append(ap.texts[-1])
    s_lo, s_hi = np.nanmin(ppath["s"]), np.nanmax(ppath["s"])
    ap.set_xlim(s_lo - 0.05 * (s_hi - s_lo), s_hi + 0.05 * (s_hi - s_lo))
    # the axis starts at the surface's zero, unless the whole route lies far above it (its zero is a state that no
    # string reaches: EF-Tu GppNHp on the switch-I plane): then it frames the route, the values staying absolute
    low = min(-1.0, Fr.min() - 1.0) if Fr.min() <= 3.0 else Fr.min() - max(0.8, 0.45 * (Fr.max() - Fr.min()))
    ap.set_ylim(low, Fr.max() + 0.12 * (Fr.max() - Fr.min()) + 1.0)
    lift_clear(ap, daggers, ppath["s"][fin], Fr)
    if declutter(ap, [t for t in ap.texts if t.get_transform() == ap.transData],
                 fixed=[t for t in ap.texts if t.get_transform() != ap.transData], mark_home=False):  # glyphs and ppath tags of a crowded profile, then the daggers clear the curve again
        lift_clear(ap, daggers, ppath["s"][fin], Fr)
    ap.set_ylabel(F_LABEL, fontsize=FS["label"], labelpad=1.5)
    # the methods whose surface the string was read on are no longer written into the profile (the user, 22 Nov 2026:
    # 'in many string profiles we denote from which methods it come from? Like "string: Comp. E, Comp. M"? Delete all
    # those labels'); a profile that shows one path of several still names that path
    if profile_path is not None:
        line = independent_paths(ppath)[0]  # the label sits against ppath 1: s rises along one ppath at a time
        string_label(ap, f"path {profile_path + 1}", ppath["s"][line], ppath["F"][line])
    ap.tick_params(labelsize=FS["tick"], pad=1.5)
    for sp in ("top", "right"):
        ap.spines[sp].set_visible(False)
    xlabel = "position along the string"
    if ae is not None and drag:
        ap.set_xticklabels([])
        for g in drag:
            st = DRAG_STYLE[g["backend"]]
            if "curves" in g:  # a branched route: each walk in the colour of its ppath, from the state where it starts
                ae.axhline(0.0, color="0.82", lw=0.5, zorder=0)
                several = len(g["curves"]) > 1  # a branched route: ppath 1 in ink, as on the profile above
                for c in g["curves"]:
                    col = (INK if several else st["color"]) if c["k"] == 0 else PATH_COLOURS[c["k"] % len(PATH_COLOURS)]
                    on = np.isfinite(c["s"])
                    ae.fill_between(c["s"][on], c["lo"][on], c["hi"][on], color=col, alpha=0.16, lw=0, zorder=2)
                    ae.plot(c["s"][on], c["med"][on], color=col, lw=1.0, zorder=3)
                continue
            ae.fill_between(ppath["s"], g["lo"], g["hi"], where=np.isfinite(g["med"]), color=st["color"], alpha=0.18, lw=0)
            plot_along(ae, ppath, g["med"], color=st["color"], lw=1.0, ls=st["ls"])
        ae.set_xlim(ap.get_xlim())
        short = ae.get_position().height * Hf < 0.34  # a short panel: the energy label on two lines
        ae.set_ylabel(r"$\Delta U$" + "\n(kcal/mol)" if short else r"$\Delta U$ (kcal/mol)", fontsize=FS["label"], labelpad=1.5)
        ae.set_xlabel(xlabel, fontsize=FS["label"], labelpad=1.5)
        ae.tick_params(labelsize=FS["tick"], pad=1.5)
        for sp in ("top", "right"):
            ae.spines[sp].set_visible(False)
    elif ae is not None:
        ap.set_xticklabels([])
        ok = np.isfinite(ener["med"])
        med, q1, q3, _ = zeroed_kcal(ppath["F"], ener["med"], ener["q1"], ener["q3"])
        ae.fill_between(ppath["s"], q1, q3, where=ok, color="#d9c9a0", alpha=0.7, lw=0)
        plot_along(ae, ppath, med, color=ARROW, lw=1.0)
        colour_paths_along(ae, ppath, med)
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
    if profile_row and ae is not None:  # side by side: the upper profile keeps its own x axis
        from matplotlib.ticker import ScalarFormatter

        ap.xaxis.set_major_formatter(ScalarFormatter())
        ap.set_xlabel(xlabel, fontsize=FS["label"], labelpad=1.5)
    if profile_fs != 1.0:  # in larger type the x label is wider than its panel: it ends at the panel's right edge
        for a_ in (ap, ae):
            if a_ is not None and a_.get_xlabel():
                a_.set_xlabel(a_.get_xlabel(), loc="right")
    FS.update(fs_saved)


def draw_branches(fig, t: str, tag: str = "", y0: float = 0.0, h: float = 3.7, paths=None, left: float = 0.47,
                  right: float = 0.10, gap: float = 0.33) -> None:
    """The branches of a route, each in a column of its own (17 Nov 2026; the user: "plot each branch separately rather
    than overlaying them"): its tag in the colour of its string on the landscape with the states it joins, the value of
    its last state, the structure of that state over the ligand of the state where the path starts (the path insets,
    rendered with ``prev_of``), a framed close-up of the ligand in the two states with its motion in numbers
    (``branch_<t>_<state>`` of ``eftu_branch_insets.py``, where it exists), the model's -ln p along the path from its
    first state and, under ``DRAG_PANEL``, the energy of the complex dragged along it. The stretch a branch shares with
    an earlier path is drawn in ink, its own stretch in its colour. ``paths``: the independent paths drawn (default: all
    after the first)."""
    from matplotlib.patches import ConnectionPatch, Rectangle

    W, Hf = fig.get_size_inches()
    D = load(t, tag)
    route = D["route"]
    ks = list(paths) if paths is not None else list(range(1, len(independent_paths(route_path(D)))))
    cw = (W - left - right - gap * (len(ks) - 1)) / len(ks)
    have_zoom = all((INS / f"branch_{t}{tag}_S{int(path_steps(route, k)[-1]['to'])}.json").is_file() for k in ks)
    lab_h, e_h, p_h, head_h, pad = 0.36, 0.50, 0.52, 0.36, 0.09
    num_h = 0.30  # the row of numbers under a close-up
    zoom_h = (cw / 1.25 + num_h + 0.12) if have_zoom else 0.0  # the close-up (5:4), its numbers, the gap for the lines from the box
    img_h = h - lab_h - e_h - p_h - head_h - 2 * pad - 0.04 - zoom_h
    fs_t = FS["tick"] - 0.5

    def F(x: float, y: float, w: float, hh: float) -> list:
        return [x / W, (y0 + y) / Hf, w / W, hh / Hf]

    orig: dict = {}
    ids: list = []
    for st in route["steps"]:
        if st.get("path", 1) not in ids:
            ids.append(st.get("path", 1))
        orig.setdefault(ids.index(st.get("path", 1)), st)
    # one reference for the whole route, as on the overlaid profile before: the energy of a branch continues from the
    # median of path 1 at the state where the branch starts (``drag_walks``: ``offset``)
    offset = {(g["backend"], c["k"]): float(c.get("offset", 0.0)) for g in drag_along(t, tag, route_path(D)) for c in g.get("curves", [])}
    for j, k in enumerate(ks):
        steps = path_steps(route, k)
        sub = route_path({**D, "route": {**route, "steps": steps}})
        colour = PATH_COLOURS[k % len(PATH_COLOURS)]
        x0 = left + j * (cw + gap)
        ka, kb = f"S{int(steps[0]['from'])}", f"S{int(steps[-1]['to'])}"
        (kind_a, g_a, _va), (kind_b, g_b, v_b) = mark_info(D, ka), mark_info(D, kb)
        # --- the heading: the path's tag and the two states it joins; under them the value of the last state
        yh = h - 0.09
        fig.text(x0 / W, (y0 + yh) / Hf, f"path {k + 1}", color=colour, ha="left", va="center", fontproperties=bold(FS["head"]))
        gx = x0 + 0.58
        glyph(fig, gx / W, (y0 + yh) / Hf, kind_a, g_a, size=FS["glyph"] - 0.6, transform=fig.transFigure, z=12)
        fig.text((gx + 0.16) / W, (y0 + yh) / Hf, r"$\rightarrow$", fontsize=FS["head"], ha="center", va="center", color=INK)
        glyph(fig, (gx + 0.32) / W, (y0 + yh) / Hf, kind_b, g_b, size=FS["glyph"] - 0.6, transform=fig.transFigure, z=12)
        fig.text(x0 / W, (y0 + yh - 0.19) / Hf, v_b, fontsize=FS["head"] - 1.0, ha="left", va="center", color=INK)
        # --- the last state's structure over the ligand of the first (grey)
        iy = lab_h + e_h + p_h + 2 * pad + zoom_h
        main_stem = f"path_{t}{tag}_{kb}"
        m_ax, _real = draw_inset(fig, F(x0 - 0.04, iy, cw + 0.04, img_h), main_stem, None, arrows=not have_zoom)
        if have_zoom:
            # --- the ligand alone in the two states (framed), cut from the dashed box above; its motion in numbers
            zstem = f"branch_{t}{tag}_{kb}"
            zy = lab_h + e_h + p_h + 2 * pad + num_h
            z_ax, _zr = draw_inset(fig, F(x0, zy, cw, cw / 1.25), zstem, None, labels_inside=True)
            z_ax.add_patch(Rectangle((0, 0), 1, 1, transform=z_ax.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
            wj = json.loads((INS / f"{main_stem}.json").read_text())["anchors"]
            if "zoombox0:0" in wj:
                cs = [wj[f"zoombox0:{q}"] for q in range(4)]
                bx0, bx1 = min(c_[0] for c_ in cs), max(c_[0] for c_ in cs)
                by0, by1 = min(c_[1] for c_ in cs), max(c_[1] for c_ in cs)
                m_ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)), clip_on=False, zorder=20))
                for (qx, qy), (fx_, fy_) in (((bx0, by1), (0, 1)), ((bx1, by1), (1, 1))):
                    fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=m_ax.transData, xyB=(fx_, fy_), coordsB=z_ax.transAxes,
                                                   color=INK, lw=0.4, alpha=0.8, zorder=19))
            mo = json.loads((INS / f"{zstem}.json").read_text())["notes"]["motion"]
            zr = z_ax.get_position()
            cells_ = [("shift", rf"${mo['shift_A']:.0f}\,$Å"), ("turn", rf"${mo['turn_deg']:.0f}^\circ$"), ("internal", rf"${mo['internal_A']:.1f}\,$Å")]
            for i_, (name, val) in enumerate(cells_):  # three pairs across the column: the name over its value
                tx = zr.x0 + (i_ + 0.5) * zr.width / 3
                fig.text(tx, zr.y0 - 0.045 / Hf, name, fontsize=FS["inset"] - 1.2, ha="center", va="top", color="#5b635d")
                fig.text(tx, zr.y0 - 0.145 / Hf, val, fontsize=FS["inset"], ha="center", va="top", color=INK)
        # --- -ln p along the path from its first state
        ax_l = x0 + 0.24
        ap = fig.add_axes(F(ax_l, lab_h + e_h + pad, cw - 0.24, p_h))
        for a_, b_, _f in sub["plateaus"]:
            ap.axvspan(a_, b_, color=PLATEAU, lw=0, zorder=0)
        ss, FF = np.asarray(sub["s"], dtype=float), np.asarray(sub["F"], dtype=float)
        fi = int(orig[k].get("first_image", 0))  # the images it shares with the path it leaves
        if fi:
            ap.plot(ss[:fi + 1], FF[:fi + 1], color=INK, lw=1.0, zorder=2)
        ap.plot(ss[fi:], FF[fi:], color=colour, lw=1.1, zorder=2.5)
        fin = np.isfinite(FF)
        lo_, hi_ = float(FF[fin].min()), float(FF[fin].max())
        ap.set_ylim(lo_ - 0.25 * (hi_ - lo_) - 0.3, hi_ + 0.25 * (hi_ - lo_) + 0.3)
        s_lo, s_hi = float(np.nanmin(ss)), float(np.nanmax(ss))
        ap.set_xlim(s_lo - 0.09 * (s_hi - s_lo), s_hi + 0.09 * (s_hi - s_lo))
        for km, s_k in sub["at"].items():
            kind, gtext, _v = mark_info(D, km)
            if kind == "ts":
                continue
            glyph(ap, s_k, height_on_route(sub, D["marks"][km]["xy"]), kind, gtext, size=FS["glyph"] - 1.6, box=False)
        ap.set_xticklabels([])
        ap.tick_params(labelsize=fs_t, pad=1.2, length=2.0)
        # --- the dragged energy along it
        ae = fig.add_axes(F(ax_l, lab_h, cw - 0.24, e_h))
        ae.axhline(0.0, color="0.82", lw=0.5, zorder=0)
        for g in drag_one(t, tag, k, sub):
            off = offset.get((g["backend"], k), 0.0)
            for c in g["curves"]:
                on = np.isfinite(c["s"])
                ae.fill_between(c["s"][on], c["lo"][on] + off, c["hi"][on] + off, color=colour, alpha=0.16, lw=0, zorder=2)
                ae.plot(c["s"][on], c["med"][on] + off, color=colour, lw=1.0, zorder=3)
        ae.set_xlim(ap.get_xlim())
        ae.tick_params(labelsize=fs_t, pad=1.2, length=2.0)
        ae.set_xlabel(f"position along path {k + 1}", fontsize=FS["label"] - 0.5, labelpad=1.5)
        for a in (ap, ae):
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)
        if j == 0:
            ap.set_ylabel(F_LABEL, fontsize=FS["label"] - 0.5, labelpad=1.5)
            ae.set_ylabel(r"$\Delta U$" + "\n(kcal/mol)", fontsize=FS["label"] - 0.5, labelpad=1.5)
            fig.align_ylabels([ap, ae])


def _content_box(stem: str, pad: int = 14) -> tuple[int, int, int, int]:
    """The pixel box (x0, y0, x1, y1) of what an inset draws: its opaque pixels and its arrows, with a margin."""
    import matplotlib.pyplot as plt

    d = json.loads((INS / f"{stem}.json").read_text())
    img = plt.imread(INS / d["png"])
    h, w = img.shape[:2]
    on = img[..., 3] > 0.04 if img.shape[2] == 4 else img[..., :3].min(axis=2) < 0.97
    ys, xs = np.nonzero(on)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    for a in d.get("arrows", []):
        for q in (a["from"], a["to"]):
            x0, x1, y0, y1 = min(x0, q[0]), max(x1, q[0]), min(y0, q[1]), max(y1, q[1])
    return int(max(0, x0 - pad)), int(max(0, y0 - pad)), int(min(w, x1 + pad)), int(min(h, y1 + pad))


def draw_strip(fig, t: str, tag: str = "", y0: float = 0.0, h: float | None = None, left: float = 0.12, right: float = 0.06,
               only_keys=None, gap: float = 0.10, head_h: float = 0.27, values: dict | None = None, stems: dict | None = None,
               ordered: bool = False, rows: int = 1, row_gap: float = 0.10, two_line: bool = False,
               inset_labels: dict | None = None, lead: str | None = None, lead_w: float = 1.1) -> float:
    """The structures of a route in one row across the whole figure, in path order (17 Nov 2026; the user on the
    nucleotide-free EF-Tu figure: "Structures look waay too small", then on the GDP one: "still a bit too small ...
    Minimze white sapce"). Each image is cut to what it draws (its own width, the height of the tallest), all at one
    scale, the largest at which the row fills the page width; each has its mark and value over it, as in the grid of
    ``draw_row``. The row replaces that grid (``draw_row(..., only_keys=[])`` draws the landscape and the profiles), so
    there are no leaders: the marks carry the numbers of the landscape and stand in the order of the string. Returns
    the height the row takes, inches (``h`` caps it). ``stems``: mark -> the inset drawn for it in place of its path inset;
    ``ordered``: the marks stand in the order of ``only_keys`` (a path that passes a state the route lists later), and
    a mark named in ``stems`` needs no entry in the route or in the plane's render index (the transition states of a
    thinned route); ``rows``: the marks in this many rows of equal count, in reading order, all at one scale (``h`` then
    caps one row), ``row_gap`` inches apart; ``two_line``: each value on two lines beside its mark, broken before its
    heights or its population as in a narrow cell of ``draw_row``, centred in the band ``head_h`` (18 Nov 2026: a
    figure drawn on a narrow canvas, whose cells are too narrow for a value on one line); ``inset_labels``: mark -> the
    labels of its inset (the first structure keeps the target's own, ``LABELS``); ``lead``: an inset drawn before the
    first structure, ``lead_w`` inches wide and without a heading: a view of the whole molecule whose dashed box
    ``zoombox0`` opens into the first structure, which is framed (as ``lead_inset`` of ``draw_row``)."""
    W, Hf = fig.get_size_inches()
    D = load(t, tag)
    idx = LS / f"{t}{tag}_insets.json"
    rendered = {r["key"] for r in json.loads(idx.read_text())} if idx.is_file() else set()
    keys = [k for k in D["route"]["order"] if k in D["marks"] and k in rendered and (only_keys is None or k in set(only_keys))]
    if ordered and only_keys is not None:
        keys = [k for k in only_keys if k in D["marks"] and (k in keys or k in (stems or {}))]
    stem_of = {k: (stems or {}).get(k, f"path_{t}{tag}_{k}") for k in keys}
    boxes = {k: _content_box(stem_of[k]) for k in keys}
    top_, bot_ = min(b[1] for b in boxes.values()), max(b[3] for b in boxes.values())
    widths = {k: boxes[k][2] - boxes[k][0] for k in keys}
    per = -(-len(keys) // rows)
    groups = [keys[i:i + per] for i in range(0, len(keys), per)]
    lead_room = (lead_w + gap) if lead else 0.0  # the first row holds the whole view too
    scale = min((W - left - right - (lead_room if i == 0 else 0.0) - gap * (len(g) - 1)) / sum(widths[k] for k in g)
                for i, g in enumerate(groups))  # inches per pixel
    if h is not None:
        scale = min(scale, (h - head_h) / (bot_ - top_))
    img_h = scale * (bot_ - top_)
    row_h = img_h + head_h
    total = len(groups) * row_h + row_gap * (len(groups) - 1)
    rr = fig.canvas.get_renderer()
    j = 0
    for r, g in enumerate(groups):
        yr = y0 + total - (r + 1) * row_h - r * row_gap  # the bottom of this row
        used = sum(widths[k] for k in g) * scale + gap * (len(g) - 1) + (lead_room if r == 0 else 0.0)
        x = left + 0.5 * (W - left - right - used)
        lead_ax = None
        if lead and r == 0:
            lead_ax, _lr = draw_inset(fig, [x / W, yr / Hf, lead_w / W, img_h / Hf], lead, None)
            x += lead_w + gap
        for k in g:
            cw = widths[k] * scale
            kind, gtext, value = mark_info(D, k)
            value = (values or {}).get(k, value)  # a shorter value where the usual one does not fit over its structure
            yh = row_h - 0.11
            if two_line:
                if "\n" not in value:
                    value = value.replace(" (", "\n(", 1) if " (" in value else value.replace(", ", "\n", 1)
                yh = row_h - head_h / 2
            glyph(fig, (x + 0.14) / W, (yr + yh) / Hf, kind, gtext, size=FS["glyph"], transform=fig.transFigure, z=12)
            head = fig.text((x + 0.27) / W, (yr + yh) / Hf, value, fontsize=FS["head"], ha="left", va="center", zorder=12,
                            linespacing=1.05)
            wide = head.get_window_extent(rr).width / fig.dpi
            if wide > cw + gap - 0.30:
                head.set_fontsize(max(FS["head"] * (cw + gap - 0.30) / wide, FS["head"] - 2.2))
            ax, _real = draw_inset(fig, [x / W, yr / Hf, cw / W, img_h / Hf], stem_of[k],
                                   (inset_labels or {}).get(k, LABELS.get(t) if j == 0 else None))
            ax.set_position([x / W, yr / Hf, cw / W, img_h / Hf])
            ax.set_xlim(boxes[k][0], boxes[k][2])
            ax.set_ylim(bot_, top_)
            if lead_ax is not None:
                # the first structure is cut from the whole view: a dashed box there, two thin lines to its frame
                from matplotlib.patches import ConnectionPatch, Rectangle

                wj = json.loads((INS / f"{lead}.json").read_text())["anchors"]
                cs = [wj[f"zoombox0:{q}"] for q in range(4)]
                bx0, bx1 = min(c_[0] for c_ in cs), max(c_[0] for c_ in cs)
                by0, by1 = min(c_[1] for c_ in cs), max(c_[1] for c_ in cs)
                lead_ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)),
                                            clip_on=False, zorder=20))
                ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
                for (qx, qy), (fx_, fy_) in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
                    fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=lead_ax.transData, xyB=(fx_, fy_), coordsB=ax.transAxes,
                                                   color=INK, lw=0.4, alpha=0.8, zorder=19))
                lead_ax = None
            x += cw + gap
            j += 1
    return total


def draw_zoom_pair(fig, t: str, tag: str = "", y0: float = 0.0, h: float = 2.4, keys=("S1", "S2"), stems: dict | None = None,
                   labels: dict | None = None, split: float = 0.62, left: float = 0.15, right: float = 0.10, gap: float = 0.34,
                   heads: dict | None = None) -> None:
    """Two structures across the whole figure (17 Nov 2026, the ternary complex as a panel of its own): the first in the
    left ``split`` of the width, the second, a framed close-up of the dashed box ``zoombox0`` of the first, at its
    right; each under its mark and value, or under the pieces of ``heads[key]``: (mark or None, text) pairs set
    side by side (a view that shows one state over another names both)."""
    from matplotlib.patches import ConnectionPatch, Rectangle

    W, Hf = fig.get_size_inches()
    D = load(t, tag)
    x_mid = left + split * (W - left - right)
    spans = {keys[0]: (left, x_mid - gap / 2), keys[1]: (x_mid + gap / 2, W - right)}
    axes = {}
    for k in keys:
        x0, x1 = spans[k]
        yh = h - 0.11
        rr = fig.canvas.get_renderer()
        xh = x0 + 0.02
        for mk, text in (heads or {}).get(k, [(k, mark_info(D, k)[2])]):
            if mk is not None:
                kind, gtext, _v = mark_info(D, mk)
                glyph(fig, (xh + 0.12) / W, (y0 + yh) / Hf, kind, gtext, size=FS["glyph"], transform=fig.transFigure, z=12)
                xh += 0.26
            tx_ = fig.text(xh / W, (y0 + yh) / Hf, text, fontsize=FS["head"], ha="left", va="center", zorder=12)
            xh += tx_.get_window_extent(rr).width / fig.dpi + 0.08
        axes[k], _real = draw_inset(fig, [x0 / W, (y0 + 0.03) / Hf, (x1 - x0) / W, (h - 0.30) / Hf],
                                    (stems or {}).get(k, f"path_{t}{tag}_{k}"), (labels or {}).get(k))
    a_ax, b_ax = axes[keys[0]], axes[keys[1]]
    wj = json.loads((INS / f"{(stems or {}).get(keys[0], f'path_{t}{tag}_{keys[0]}')}.json").read_text())["anchors"]
    cs = [wj[f"zoombox0:{q}"] for q in range(4)]
    bx0, bx1 = min(c_[0] for c_ in cs), max(c_[0] for c_ in cs)
    by0, by1 = min(c_[1] for c_ in cs), max(c_[1] for c_ in cs)
    a_ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)), clip_on=False, zorder=20))
    b_ax.add_patch(Rectangle((0, 0), 1, 1, transform=b_ax.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
    for (qx, qy), (fx_, fy_) in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
        fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=a_ax.transData, xyB=(fx_, fy_), coordsB=b_ax.transAxes,
                                       color=INK, lw=0.4, alpha=0.8, zorder=19))


def draw_branch_grid(fig, t: str, tag: str = "", y0: float = 0.0, h: float = 5.4, paths=None, ncols: int = 2, left: float = 0.20,
                     right: float = 0.10, gap: float = 0.36, bands: tuple = (0.26, 0.38, 0.36, 0.56), slack: float = 0.20,
                     add_marks=()) -> None:
    """The branches of a route in a grid of wide cells (17 Nov 2026; the user: "Enlarge overall width of panel B so as
    to make it somewhat bigger"), ``ncols`` to a row. A cell holds, under the path's tag, its two states and the value
    of the last: the structure of the last state over the ligand of the first (left); the framed close-up of the ligand
    in both states with its motion in numbers (right, ``branch_<t>_<state>`` of ``eftu_branch_insets.py``); and under
    them the model's -ln p and the dragged energy along the path, side by side. Data as in ``draw_branches``.
    ``add_marks``: transition states of the analysis that the route does not list (``draw_row``), marked on the -ln p
    of their path."""
    from matplotlib.patches import ConnectionPatch, Rectangle

    W, Hf = fig.get_size_inches()
    D = load(t, tag)
    if add_marks:
        D = {**D, "route": {**D["route"], "order": D["route"]["order"] + [k for k in add_marks if k not in D["route"]["order"]]}}
    route = D["route"]
    ks = list(paths) if paths is not None else list(range(1, len(independent_paths(route_path(D)))))
    nrows = -(-len(ks) // ncols)
    cw = (W - left - right - gap * (ncols - 1)) / ncols
    ch = h / nrows
    # the bands of a cell, inches: its heading, the numbers under the close-up, the axis labels of the profiles and the
    # profiles themselves (``bands``), with ``slack`` left between them; the images take the rest of the cell
    head_h, num_h, lab_h, p_h = bands
    img_h = ch - head_h - num_h - lab_h - p_h - slack
    fs_t = FS["tick"] - 0.5
    orig: dict = {}
    ids: list = []
    for st in route["steps"]:
        if st.get("path", 1) not in ids:
            ids.append(st.get("path", 1))
        orig.setdefault(ids.index(st.get("path", 1)), st)
    offset = {(g["backend"], c["k"]): float(c.get("offset", 0.0)) for g in drag_along(t, tag, route_path(D)) for c in g.get("curves", [])}
    for j, k in enumerate(ks):
        r_, c_i = divmod(j, ncols)
        x0, yb = left + c_i * (cw + gap), y0 + h - (r_ + 1) * ch

        def F(x: float, y: float, w: float, hh: float) -> list:
            return [(x0 + x) / W, (yb + y) / Hf, w / W, hh / Hf]

        steps = path_steps(route, k)
        sub = route_path({**D, "route": {**route, "steps": steps}})
        colour = PATH_COLOURS[k % len(PATH_COLOURS)]
        ka, kb = f"S{int(steps[0]['from'])}", f"S{int(steps[-1]['to'])}"
        (kind_a, g_a, _va), (kind_b, g_b, v_b) = mark_info(D, ka), mark_info(D, kb)
        yh = (yb + ch - 0.10) / Hf
        fig.text(x0 / W, yh, f"path {k + 1}", color=colour, ha="left", va="center", fontproperties=bold(FS["head"]))
        gx = x0 + 0.58
        glyph(fig, gx / W, yh, kind_a, g_a, size=FS["glyph"] - 0.6, transform=fig.transFigure, z=12)
        fig.text((gx + 0.16) / W, yh, r"$\rightarrow$", fontsize=FS["head"], ha="center", va="center", color=INK)
        glyph(fig, (gx + 0.32) / W, yh, kind_b, g_b, size=FS["glyph"] - 0.6, transform=fig.transFigure, z=12)
        fig.text((gx + 0.46) / W, yh, v_b, fontsize=FS["head"] - 1.0, ha="left", va="center", color=INK)
        # --- left, the last state's structure; right, the ligand alone in both states, framed, with its numbers
        iy = lab_h + p_h + 0.10 + num_h
        zw = min(img_h * 1.25, 0.47 * cw)
        mw = cw - zw - 0.16
        main_stem, zstem = f"path_{t}{tag}_{kb}", f"branch_{t}{tag}_{kb}"
        m_ax, _real = draw_inset(fig, F(0.0, iy, mw, img_h), main_stem, None, arrows=False)
        z_ax, _zr = draw_inset(fig, F(cw - zw, iy, zw, img_h), zstem, None, labels_inside=True)
        z_ax.add_patch(Rectangle((0, 0), 1, 1, transform=z_ax.transAxes, fill=False, ec=INK, lw=0.6, clip_on=False, zorder=20))
        wj = json.loads((INS / f"{main_stem}.json").read_text())["anchors"]
        if "zoombox0:0" in wj:
            cs = [wj[f"zoombox0:{q}"] for q in range(4)]
            bx0, bx1 = min(q_[0] for q_ in cs), max(q_[0] for q_ in cs)
            by0, by1 = min(q_[1] for q_ in cs), max(q_[1] for q_ in cs)
            m_ax.add_patch(Rectangle((bx0, by0), bx1 - bx0, by1 - by0, fill=False, ec=INK, lw=0.6, ls=(0, (3, 2)), clip_on=False, zorder=20))
            for (qx, qy), (fx_, fy_) in (((bx1, by0), (0, 1)), ((bx1, by1), (0, 0))):
                fig.add_artist(ConnectionPatch(xyA=(qx, qy), coordsA=m_ax.transData, xyB=(fx_, fy_), coordsB=z_ax.transAxes,
                                               color=INK, lw=0.4, alpha=0.8, zorder=19))
        mo = json.loads((INS / f"{zstem}.json").read_text())["notes"]["motion"]
        zr = z_ax.get_position()
        for i_, (name, val) in enumerate([("shift", rf"${mo['shift_A']:.0f}\,$Å"), ("turn", rf"${mo['turn_deg']:.0f}^\circ$"),
                                         ("internal", rf"${mo['internal_A']:.1f}\,$Å")]):
            tx = zr.x0 + (i_ + 0.5) * zr.width / 3
            fig.text(tx, zr.y0 - 0.045 / Hf, name, fontsize=FS["inset"] - 1.8, ha="center", va="top", color="#5b635d")
            fig.text(tx, zr.y0 - 0.175 / Hf, val, fontsize=FS["inset"], ha="center", va="top", color=INK)
        # --- under them, -ln p along the path from its first state and the dragged energy, side by side
        pw = (cw - 0.34 - 0.62) / 2
        ap = fig.add_axes(F(0.34, lab_h, pw, p_h))
        ae = fig.add_axes(F(0.34 + pw + 0.62, lab_h, pw, p_h))
        for a_, b_, _f in sub["plateaus"]:
            ap.axvspan(a_, b_, color=PLATEAU, lw=0, zorder=0)
        ss, FF = np.asarray(sub["s"], dtype=float), np.asarray(sub["F"], dtype=float)
        fi = int(orig[k].get("first_image", 0))
        if fi:
            ap.plot(ss[:fi + 1], FF[:fi + 1], color=INK, lw=1.0, zorder=2)
        ap.plot(ss[fi:], FF[fi:], color=colour, lw=1.1, zorder=2.5)
        fin = np.isfinite(FF)
        lo_, hi_ = float(FF[fin].min()), float(FF[fin].max())
        ap.set_ylim(lo_ - 0.25 * (hi_ - lo_) - 0.3, hi_ + 0.25 * (hi_ - lo_) + 0.3)
        s_lo, s_hi = float(np.nanmin(ss)), float(np.nanmax(ss))
        ap.set_xlim(s_lo - 0.09 * (s_hi - s_lo), s_hi + 0.09 * (s_hi - s_lo))
        for km, s_k in sub["at"].items():
            kind, gtext, _v = mark_info(D, km)
            if kind != "ts":
                glyph(ap, s_k, height_on_route(sub, D["marks"][km]["xy"]), kind, gtext, size=FS["glyph"] - 1.6, box=False)
            elif km in add_marks and D["marks"][km].get("edge") in [list(st["edge"]) for st in steps]:
                # the dagger just above the maximum it marks (a saddle of another path that lies near this string is not this path's)
                glyph(ap, s_k, height_on_route(sub, D["marks"][km]["xy"]) + 0.09 * (hi_ - lo_ + 2.0), kind, gtext,
                      size=FS["glyph"] - 2.2, box=False)
        ae.axhline(0.0, color="0.82", lw=0.5, zorder=0)
        for g in drag_one(t, tag, k, sub):
            off = offset.get((g["backend"], k), 0.0)
            for c in g["curves"]:
                on = np.isfinite(c["s"])
                ae.fill_between(c["s"][on], c["lo"][on] + off, c["hi"][on] + off, color=colour, alpha=0.16, lw=0, zorder=2)
                ae.plot(c["s"][on], c["med"][on] + off, color=colour, lw=1.0, zorder=3)
        ae.set_xlim(ap.get_xlim())
        ap.set_ylabel(F_LABEL, fontsize=FS["label"] - 0.5, labelpad=1.5)
        ae.set_ylabel(r"$\Delta U$ (kcal/mol)", fontsize=FS["label"] - 0.5, labelpad=1.5)
        for a in (ap, ae):
            a.tick_params(labelsize=fs_t, pad=1.2, length=2.0)
            a.set_xlabel(f"position along path {k + 1}", fontsize=FS["label"] - 0.5, labelpad=1.5)
            for sp in ("top", "right"):
                a.spines[sp].set_visible(False)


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

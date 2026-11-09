#!/usr/bin/env python
"""Main-text Results figures of the paper (the matrix itself goes to the appendix via ``paper_figures.py``).

    pixi run python -m scripts.progress_report.paper_results --build <progress out-dir> --out <paper>/figures [--preview]

Inputs (all produced by the scripts named):

``<build>/fes_full.json``, ``data.json``      progress build: full-range surfaces of every cell (MAP2K1 row)
``outputs/analysis/convergence_basins``      ``convergence_basins.py``: coverage and dF_k against rounds, n_eff
``outputs/analysis/basin_fes``               ``basin_fes_by_method.py``: each cell's surface on the basin map
``outputs/analysis/basin_structures``        ``basin_structures.py``: basin maps, images, geometry
``outputs/analysis/confornet_accuracy``      ``confornet_accuracy.py`` and ``render_confornet.py``

Writes:

``fig_agnostic.pdf``         Boltz-2 pooled over targets in units that do not depend on the system: coverage and
                             free-energy error against compute (median and interquartile range over targets), and
                             coverage against error at one budget, every cell a point, with the front of the medians
``fig_overview.pdf``         Boltz-2 at a glance: MAP2K1 by method on the full range; coverage and dF_2 against
                             rounds; exploration against precision with the Pareto front, i.i.d. as one point
``fig_boltz_targets.pdf``    the five matrix targets: best single surface on the basin map, and every basin's
                             representative structure
``fig_p38.pdf``              p38α with 4-FPP, with SB203580 in the ATP site, and without ligand
``fig_cn_accuracy.pdf``      ConforNet: RMSD of the basins to each reference state against the structural distance
                             d_TM from PF0708 (``confornet_dtm.py``), and the i.i.d. population of the basin nearest
                             each state; its numbers, with the target pages', go to confornet_dtm/cn_figure_numbers.json
``fig_cn_structures.pdf``    ConforNet: map with both references, the references superposed, and every basin on the
                             reference it is nearer to
``tab_cn_basins.tex``        per target and basin: d_TM, i.i.d. population and samples, RMSD to each state
``results_numbers.json``     every number quoted in the Results text
"""
from __future__ import annotations

import argparse
import json
import math
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.ticker  # noqa: E402
import numpy as np  # noqa: E402

from scripts.progress_report.paper_figures import (  # noqa: E402
    MCOL, METHODS, MNAME, _interp, _pareto, decode16, rgba_surface)

_REPO = Path(__file__).resolve().parents[2]
CONV = _REPO / "outputs/analysis/convergence_basins"
BFES = _REPO / "outputs/analysis/basin_fes"
BSTR = _REPO / "outputs/analysis/basin_structures"
CNACC = _REPO / "outputs/analysis/confornet_accuracy"
AGN = _REPO / "outputs/analysis/frontier_absolute"
#: Targets pooled in fig_agnostic, and the compute (i.i.d.-round equivalents) at which its last panel is read.
AGN_TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo")
AGN_BUDGET = 1000.0

plt.rcParams.update({"font.size": 7, "font.family": "serif", "axes.linewidth": 0.5,
                     "xtick.major.width": 0.5, "ytick.major.width": 0.5, "pdf.fonttype": 42})

#: CVs dumped in nm are drawn in Å.
NM = {"ligand_pocket_dist", "rmsd_to_state1", "rmsd_to_state2", "rmsd_to_dfg_in", "rmsd_to_dfg_out", "rmsd_to_apo", "rg",
      "rmsd_to_lipid_open", "rmsd_to_atp_holo", "rmsd_to_gdp_form", "rmsd_to_gtp_form"}
CV_LABEL = {
    "d_asp3n_gly7o": r"$d$(Asp3 N–Gly7 O) (Å)", "d_asp3n_thr8o": r"$d$(Asp3 N–Thr8 O) (Å)",
    "ligand_rmsd_xtal": "ligand RMSD to crystal (Å)", "ligand_pocket_dist": "ligand–pocket distance (Å)",
    "ligand_contacts": "ligand–pocket contacts",
    "rmsd_to_dfg_in": "RMSD to 2SRC, inactive (Å)", "rmsd_to_dfg_out": "RMSD to 1Y57, active-like (Å)",
    "rmsd_to_apo": "RMSD to apo 1EFC (Å)", "rg": r"$R_g$ (Å)",
    "ligand_rmsd_site2_xtal": "ligand RMSD to lipid-pocket pose (Å)",
    "rmsd_to_lipid_open": "lipid pocket: RMSD to holo (Å)",
    "rmsd_to_atp_holo": "ATP site: RMSD to holo (Å)",
    "rmsd_to_gdp_form": "RMSD to EF-Tu·GDP 1TUI (Å)", "rmsd_to_gtp_form": "RMSD to EF-Tu·GppNHp 1EXM (Å)",
    "rmsd_to_state1": "RMSD to inward-facing (Å)", "rmsd_to_state2": "RMSD to outward-facing (Å)",
}
TNAME = {"chignolin": "Chignolin", "mek1": "MAP2K1–FZC", "1a9u": "p38α–SB203580 (1a9u)", "kinase": "Src kinase",
         "cryptic": "EF-Tu", "p38_gg5": "p38α + 4-FPP", "p38_sb2_gg5": "p38α + SB203580 + 4-FPP",
         "p38_apo": "p38α, no ligand", "cryptic_swing": "EF-Tu, swing CVs",
         "PF0708": "PF0708", "OCC_13226": "OCC_13226", "TSIB_1728": "TSIB_1728", "TM_1701": "TM_1701",
         "mdfA": "mdfA", "ptsG": "ptsG"}
BCOL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]  # basin_structures.BASIN_COLORS, the renders' colours
CN_BCOL = ["#2a9d8f", "#7b4fa0", "#8a9a1b", "#5d6d7e"]
STATE_COL = {1: "#3b6fb6", 2: "#d1495b"}
#: What each basin is, read from its structures (basin_notes.json, compare_eftu_states.py, the renders).
BASIN_NAMES = {
    ("chignolin", 1): "folded hairpin",
    ("mek1", 1): "crystal pose", ("mek1", 2): "terminal ring flipped",
    ("1a9u", 1): "crystal pose",
    ("kinase", 1): "inactive, αC out (2SRC)", ("kinase", 2): "αC and A-loop shifted",
    ("cryptic", 1): "compact GTP-like form", ("cryptic", 2): "domain I in GDP shape, half open", ("cryptic", 3): "open GDP form (1TUI)",
    ("p38_gg5", 1): "4-FPP in ATP site", ("p38_gg5", 2): "4-FPP in lipid pocket",
    ("p38_sb2_gg5", 1): "4-FPP in lipid pocket", ("p38_sb2_gg5", 2): "ligands swapped",
    ("p38_apo", 1): "Tyr32 shape A", ("p38_apo", 2): "Tyr32 shape B",
}
MATRIX = ("chignolin", "mek1", "1a9u", "kinase", "cryptic")
OF3P_T = ("PF0708", "OCC_13226", "TSIB_1728", "TM_1701", "mdfA", "ptsG")
P38 = ("p38_gg5", "p38_sb2_gg5", "p38_apo")
#: Targets of the convergence rows of the overview, in order, and of the Pareto panels (an i.i.d. reference and
#: logged GPU-hours for every cell).
CONV_ROWS = ("mek1", "p38_apo", "cryptic", "p38_gg5")
PARETO = ("mek1", "cryptic", "p38_gg5")


def sc(cv: str) -> float:
    return 10.0 if cv in NM else 1.0


def lab(cv: str) -> str:
    return CV_LABEL.get(cv, cv.replace("_", " "))


def pct(p: float) -> str:
    if p >= 0.1:
        return f"{100 * p:.0f}%"
    if p >= 0.001:
        return f"{100 * p:.1f}%"
    e = int(math.floor(math.log10(p)))
    return f"$10^{{{e}}}$"


def arr(rows) -> np.ndarray:
    return np.array([[np.nan if v is None else v for v in r] for r in rows], dtype=float)


def load_conv() -> dict:
    return {f.stem: json.loads(f.read_text()) for f in sorted(CONV.glob("*.json")) if f.stem != "summary"}


# ------------------------------------------------------------------------------------------- overview
def fig_overview(build: Path, out: Path) -> dict:
    full = json.loads((build / "fes_full.json").read_text())
    data = json.loads((build / "data.json").read_text())
    conv = load_conv()
    rows = [t for t in CONV_ROWS if t in conv]
    fig = plt.figure(figsize=(6.75, 7.7))
    gs = fig.add_gridspec(4, 1, height_ratios=[1.05, 1.0, 1.0, 1.25], hspace=0.5)
    info: dict = {"mek1": {}, "conv": {}, "pareto": {}}
    # (a) MAP2K1 by method, full range
    cap = 30.0
    g0 = gs[0].subgridspec(1, 6, width_ratios=[1, 1, 1, 1, 1, 0.06], wspace=0.08)
    F = full["fes"]["mek1"]
    V = F["views"]["af3"]
    nb = int(data["fes"]["mek1"].get("nb", 88))
    sel = json.loads((BSTR / "selection.json").read_text())["mek1"]
    for j, m in enumerate(METHODS):
        ax = fig.add_subplot(g0[0, j])
        r = F["cells"]["af3"].get(m)
        sx, sy = sc(V["cv_x"]), sc(V["cv_y"])
        ext = [V["x"][0] * sx, V["x"][1] * sx, V["y"][0] * sy, V["y"][1] * sy]
        if r:
            f = decode16(r["f"], nb, 0.05)
            ax.imshow(rgba_surface(f, None, cap), origin="lower", interpolation="nearest", aspect="auto", extent=ext)
            sg, ne = decode16(r["s"], nb, 0.001), decode16(r["ne"], nb, 1.0)
            ok = np.isfinite(sg) & np.isfinite(f) & (2 * sg <= 1.0) & (ne >= 4)
            fmax = float(np.nanmax(np.where(ok, f, np.nan))) if ok.any() else None
            rr = (data["fes"]["mek1"]["cells"]["af3"].get(m) or {}).get("round")
            ax.text(0.04, 0.95, f"R {rr:,}\nto {fmax:.0f} $k_BT$", transform=ax.transAxes, va="top", fontsize=5,
                    bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.8))
            info["mek1"][m] = {"round": rr, "fmax2": fmax, "bins": int(np.isfinite(f).sum()), "bins2": int(ok.sum())}
        for k, b in enumerate(sel["basins"]):
            ax.plot(b["centre"][0] * sx, b["centre"][1] * sy, marker="o", ms=3.2, mfc="none", mec="white", mew=0.7)
        ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
        ax.set_title(MNAME[m], fontsize=6.2, color=MCOL[m], pad=2)
        ax.tick_params(labelsize=5, length=1.5)
        ax.set_xlabel(lab(V["cv_x"]), fontsize=5.4, labelpad=1)
        if j == 0:
            ax.set_ylabel(lab(V["cv_y"]), fontsize=5.4)
        else:
            ax.set_yticklabels([])
    cax = fig.add_subplot(g0[0, 5])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, cap)), cax=cax)
    cb.set_label(r"$F/k_BT$", fontsize=5.4); cb.ax.tick_params(labelsize=5, length=1.5)
    fig.text(0.01, 0.985, "a", fontsize=9, fontweight="bold", va="top")
    # (b) coverage and (c) dF_2 against rounds
    g1 = gs[1].subgridspec(1, len(rows), wspace=0.32)
    g2 = gs[2].subgridspec(1, len(rows), wspace=0.32)
    for i, t in enumerate(rows):
        D = conv[t]
        axc, axd = fig.add_subplot(g1[0, i]), fig.add_subplot(g2[0, i])
        ref = D["ref"].get("2")
        tinfo = {"ref": ref, "pop": D["pop"], "cells": {}}
        for m in METHODS:
            c = D["cells"].get(m)
            if c is None:
                continue
            x = c["rounds"]
            axc.plot(x, c["coverage"], color=MCOL[m], lw=0.9)
            fb = c["first_basin_round"][1] if len(c["first_basin_round"]) > 1 else None
            if fb is not None:
                axc.plot([fb], [0.0], marker="v", color=MCOL[m], ms=3.2, clip_on=False, zorder=5)
            y, lo, hi = c["dF"]["2"], c["dF_lo"]["2"], c["dF_hi"]["2"]
            ok = [k for k in range(len(x)) if y[k] is not None]
            if ok:
                axd.plot([x[k] for k in ok], [y[k] for k in ok], color=MCOL[m], lw=0.9)
                band = [k for k in ok if lo[k] is not None and hi[k] is not None]
                if band:
                    axd.fill_between([x[k] for k in band], [lo[k] for k in band], [hi[k] for k in band],
                                     color=MCOL[m], alpha=0.15, lw=0)
            tinfo["cells"][m] = {"round": c["round_now"], "coverage": c["coverage"][-1], "first_b2": fb,
                                 "dF2": y[-1], "dF2_lo": lo[-1], "dF2_hi": hi[-1], "basins": c["basins_found"][-1],
                                 "t_conv_rounds": _conv_rounds(c, ref), "n_eff2": (c["n_eff"] + [None])[1],
                                 "p2": c["p_now"][1], "p2_var": c.get("p_var", [None, None])[1], "n_basin2": c["n_basin_samples"][1],
                                 "gpu_h": c["gpu_hours_now"], "median_round_s": c["median_round_s"]}
        if ref:
            axd.axhspan(ref["dF"] - 0.5, ref["dF"] + 0.5, color="0.85", lw=0, zorder=0)
            axd.axhline(ref["dF"], color="0.35", lw=0.6, ls="--", zorder=0.5)
            top = max([ref["dF"] + 4.0] + [v["dF2"] + 2.0 for v in tinfo["cells"].values() if v["dF2"] is not None])
            axd.set_ylim(ref["dF"] - 3.0, top)
        else:
            axd.text(0.03, 0.95, "i.i.d. never visits basin 2", transform=axd.transAxes, fontsize=5, va="top")
        axc.set_ylim(0, 1.0)
        axc.set_title(TNAME[t], fontsize=6.4, pad=2)
        for a in (axc, axd):
            a.tick_params(labelsize=5.2, length=1.5)
            a.set_xlabel("sampling round", fontsize=5.6, labelpad=1)
        if i == 0:
            axc.set_ylabel("coverage of the basin map", fontsize=5.8)
            axd.set_ylabel(r"$\Delta F_2=-\ln(p_2/p_1)$ ($k_BT$)", fontsize=5.8)
        info["conv"][t] = tinfo
    fig.text(0.01, 0.735, "b", fontsize=9, fontweight="bold", va="top")
    fig.text(0.01, 0.51, "c", fontsize=9, fontweight="bold", va="top")
    # (d) exploration against accuracy-adjusted precision, at equal GPU-hours
    shown = [t for t in PARETO if t in conv and conv[t]["ref"].get("2")]
    g3 = gs[3].subgridspec(1, len(shown) + 1, wspace=0.45)
    rel: dict[str, list] = {m: [] for m in METHODS if m != "iid"}
    for i, t in enumerate(shown):
        ax = fig.add_subplot(g3[0, i])
        pts, budget = _pareto_points(conv[t])
        for cov, ne, m in pts:
            ax.scatter([cov], [ne], s=15, color=MCOL[m], zorder=3, lw=0)
        front = _pareto(pts)
        if len(front) > 1:
            ax.plot([a[0] for a in front], [a[1] for a in front], color="0.4", lw=0.7, zorder=2)
        for a in front:
            ax.scatter([a[0]], [a[1]], s=30, facecolors="none", edgecolors="0.2", lw=0.6, zorder=4)
        ax.set_yscale("log")
        ax.set_title(f"{TNAME[t]} · {budget:.0f} GPU-h", fontsize=6.0, pad=2)
        ax.tick_params(labelsize=5, length=1.5)
        ax.set_xlabel("coverage at equal GPU-hours", fontsize=5.6, labelpad=1)
        if i == 0:
            ax.set_ylabel(r"$n_{\mathrm{acc}}(p_2)$ per GPU-hour", fontsize=5.8)
        base = next((a for a in pts if a[2] == "iid"), None)
        if base:
            for cov, ne, m in pts:
                if m != "iid":
                    rel[m].append((t, cov - base[0], ne / base[1]))
        info["pareto"][t] = {"budget_gpu_h": budget, "points": pts, "front": [a[2] for a in front]}
    ax = fig.add_subplot(g3[0, len(shown)])
    for m, v in rel.items():
        if not v:
            continue
        _, x, y = zip(*v)
        ax.scatter(x, y, s=9, color=MCOL[m], lw=0, alpha=0.75)
        ax.scatter([np.median(x)], [np.median(y)], s=34, color=MCOL[m], marker="D", edgecolors="k", lw=0.5, zorder=4)
    ax.scatter([0], [1], s=34, color=MCOL["iid"], marker="D", edgecolors="k", lw=0.5, zorder=5)
    ax.axhline(1, color="0.6", lw=0.5, ls=":"); ax.axvline(0, color="0.6", lw=0.5, ls=":")
    ax.set_yscale("log")
    ax.set_title("relative to i.i.d. (◆ median)", fontsize=6.0, pad=2)
    ax.set_xlabel("coverage gain", fontsize=5.6, labelpad=1)
    ax.set_ylabel("precision rate / i.i.d.", fontsize=5.6)
    ax.tick_params(labelsize=5, length=1.5)
    info["relative_to_iid"] = {m: {"n": len(v), "points": v,
                                   "median_coverage_gain": float(np.median([b for _, b, _ in v])) if v else None,
                                   "median_precision_ratio": float(np.median([c for _, _, c in v])) if v else None}
                               for m, v in rel.items()}
    fig.text(0.01, 0.285, "d", fontsize=9, fontweight="bold", va="top")
    handles = [plt.Line2D([], [], color=MCOL[m], lw=1.2, label=MNAME[m]) for m in METHODS]
    handles.append(plt.Line2D([], [], marker="o", ls="-", color="0.4", mfc="none", mec="0.2", label="Pareto front", ms=5, lw=0.7))
    fig.legend(handles=handles, loc="lower center", ncol=6, fontsize=5.8, frameon=False, bbox_to_anchor=(0.5, 0.0))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.97, bottom=0.075)
    fig.savefig(out / "fig_overview.pdf", dpi=300); plt.close(fig)
    return info


def _agn_at(c: dict, key: str, grid: np.ndarray, log: bool = False) -> np.ndarray:
    """A cell's curve on a compute grid, interpolated in log compute; NaN outside the compute it has run."""
    pts = [(x, y) for x, y in zip(c["x"], c[key]) if x is not None and y is not None and x > 0]
    pts = [(x, y) for x, y in pts if not log or y > 0]
    if len(pts) < 2:
        return np.full(len(grid), np.nan)
    lx = np.log(np.array([a for a, _ in pts]))
    y = np.array([b for _, b in pts])
    y = np.log(y) if log else y
    v = np.interp(np.log(grid), lx, y, left=np.nan, right=np.nan)
    return np.exp(v) if log else v


#: coverage-law predictions per cell (scripts/paper/coverage_law_check.py, biased_coverage_law.py): drawn as the
#: dashed theory curves of fig_agnostic panels (a) and (b) when ``theory=True``
LAWS = _REPO / "outputs/analysis/scaling_laws"


def _theory_curves(D: dict, grid: np.ndarray) -> dict:
    """Per method, the median over targets of its coverage law on the compute grid (only i.i.d.'s is drawn on the
    figure; the biased ceilings are computed for the record)."""
    iid = json.loads((LAWS / "coverage_law.json").read_text())
    bia = json.loads((LAWS / "biased_coverage_law.json").read_text())
    cov: dict[str, np.ndarray] = {}
    for m in METHODS:
        rows = []
        for t, d in D.items():
            c = d["cells"].get(m)
            src = iid.get(t) if m == "iid" else bia.get(t, {}).get(m)
            if c is None or src is None:
                continue
            x = np.array([np.nan if v is None else v for v in c["x"]], dtype=float)
            law = np.array(src["predicted"] if m == "iid" else src["law_biased"], dtype=float)
            ok = np.isfinite(x) & (x > 0)
            rows.append(np.interp(np.log(grid), np.log(x[ok]), law[ok], left=np.nan, right=np.nan))
        if rows:
            Y = np.array(rows)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                cov[m] = np.where(np.isfinite(Y).all(0), np.nanmedian(Y, axis=0), np.nan)
    return {"coverage": cov}


def _clear_spot(grid: np.ndarray, bands: list[tuple[np.ndarray, np.ndarray]], candidates, log_y: bool,
                margin: float) -> tuple[float, float] | None:
    """The first candidate (x, y) whose vertical neighbourhood (y +/- margin, in the panel's scale) lies outside
    every band (lo, hi) at that x; bands are the methods' interquartile ranges on ``grid``."""
    for x, y in candidates:
        lo_y, hi_y = ((y / margin, y * margin) if log_y else (y - margin, y + margin))
        clear = True
        for lo, hi in bands:
            l, h = np.interp(np.log(x), np.log(grid), lo), np.interp(np.log(x), np.log(grid), hi)
            if not (np.isnan(l) or np.isnan(h)) and not (hi_y < l or lo_y > h):
                clear = False
                break
        if clear:
            return float(x), float(y)
    return None


def fig_agnostic(out: Path, letters: str = "abc", name: str = "fig_agnostic.pdf", font_scale: float = 1.0,
                 bold_font=None, height: float = 2.15, top: float = 0.86, theory: bool = False) -> dict:
    """Exploration and exploitation of every Boltz-2 cell, both on one support (``frontier_absolute.py``).

    The support of a target is the bins within 25 of the minimum of its pooled landscape -ln p. (a) the exploration
    curve, the share of the support a cell has visited, and (b) the exploitation curve, the RMS difference in -ln p
    against a reference pooled bin by bin from every other cell of the target (so no method, i.i.d. included, is scored
    against its own samples), on a domain shared by the methods and fixed over compute (the support bins every cell of
    the target holds at its frozen round), so the curve measures convergence on territory all methods have explored;
    both against compute in i.i.d.-round equivalents: per method the
    median over targets (line) and the interquartile range (band), drawn where every target has run that far. (c) every
    cell at one compute budget on the same two axes: targets (faded), per method a cloud coloured by log density with
    its contours and its median (diamond), and the staircase median front over the region it dominates.
    """
    from scripts.progress_report.frontier_absolute import THRESHOLD, draw_frontier

    D = {t: json.loads((AGN / f"{t}.json").read_text()) for t in AGN_TARGETS if (AGN / f"{t}.json").is_file()}
    grid = np.geomspace(1, 3000, 100)
    fig, axs = plt.subplots(1, 3, figsize=(6.9, height), gridspec_kw=dict(width_ratios=[1, 1, 1.12], wspace=0.38))
    info: dict = {"budget": AGN_BUDGET, "threshold": THRESHOLD, "targets": list(D), "curves": {}}
    th = _theory_curves(D, grid) if theory else None
    meds: dict[str, np.ndarray] = {}
    errs: dict[str, np.ndarray] = {}
    bands_c: list = []
    bands_e: list = []
    for key, ax, log in (("coverage", axs[0], False), ("error", axs[1], True)):
        for m in METHODS:
            Y = np.array([_agn_at(d["cells"][m], key, grid, log) for d in D.values() if m in d["cells"]])
            ok = np.isfinite(Y).all(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # all-NaN columns, outside the drawn range
                q1, med, q3 = (np.nanpercentile(Y, q, axis=0) for q in (25, 50, 75))
            ax.fill_between(grid[ok], q1[ok], q3[ok], color=MCOL[m], alpha=0.13, lw=0)
            ax.plot(grid[ok], med[ok], color=MCOL[m], lw=1.1)
            (meds if key == "coverage" else errs)[m] = np.where(ok, med, np.nan)
            (bands_c if key == "coverage" else bands_e).append((np.where(ok, q1, np.nan), np.where(ok, q3, np.nan)))
            if th is not None:
                # the theory: (a) the i.i.d. coverage law on the pooled landscape, dashed in its colour
                # on (a) only independent generation has a prediction (the law on the pooled landscape, within 3%);
                # the stationary law of a bias is a ceiling the biased curves approach late, not a prediction of
                # the curve, so it is shown in the supplement's log-log figure and not here
                if key == "coverage" and m == "iid" and m in th["coverage"]:
                    y = th["coverage"][m]
                    ax.plot(grid[ok], y[ok], color=MCOL[m], lw=1.6, ls=(0, (3, 1.5)), alpha=1.0, zorder=6)
                    # its form, which is not a power law: the (ln N)^{d_s/2} regime of the coverage law
                    iid_law = (grid[ok], y[ok])  # annotated after the loop, once every band is known

            info["curves"].setdefault(key, {})[m] = {
                f"{b:g}": [float(np.interp(np.log(b), np.log(grid[ok]), v[ok])) if ok.any() else None for v in (q1, med, q3)]
                for b in (30, 100, 300, 1000)}
        ax.set_xscale("log")
        ax.set_xlim(3, 2000)
        ax.set_xlabel("compute (i.i.d.-round equivalents)", fontsize=6.4, labelpad=1.5)
        ax.tick_params(labelsize=5.8, length=2)
        ax.axvline(AGN_BUDGET, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=0)
    # coverage on log-log axes: a power law is a straight line, the (ln N)^{d_s/2} law of independent generation bends
    axs[0].set_yscale("log")
    axs[0].set_ylim(0.03, 1.05)
    axs[0].set_yticks([0.05, 0.1, 0.2, 0.5, 1.0])
    axs[0].set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
    axs[0].yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
    axs[0].set_ylabel("coverage of the support", fontsize=6.6)
    if theory:
        # the i.i.d. law's form, placed below the i.i.d. band wherever that is clear of every band
        gx, gy = iid_law
        cands = [(x, float(np.interp(np.log(x), np.log(gx), gy)) * f) for f in (0.72, 0.62, 0.52) for x in (700, 500, 900, 350)]
        spot = _clear_spot(grid, bands_c, cands, log_y=True, margin=1.18)
        if spot is None:
            spot = (600.0, float(np.interp(np.log(600.0), np.log(gx), gy)) * 0.68)
        axs[0].text(spot[0], spot[1], r"$\boldsymbol{\propto(\ln N)^{d_s/2}}$", fontsize=7.2, color=MCOL["iid"], ha="center",
                    va="top", zorder=8, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
        # one universal curve through the biased methods' shared power-law regime (30-300 round equivalents,
        # median-curve exponents 0.46-0.61): C = a x^1/2 with a by least squares over the four biased medians;
        # i.i.d. keeps its own dashed law, a different form (it flattens as (ln N)^{d/2})
        xs_fit = grid[(grid >= 30) & (grid <= 300)]
        ys = [np.interp(np.log(xs_fit), np.log(grid), np.nan_to_num(meds[m], nan=np.nan)) for m in METHODS if m != "iid"]
        ys = np.array(ys); keep = np.isfinite(ys).all(0)
        # since 9 Nov 2026 the exponent is fitted too (least squares in log-log over the four biased medians), not
        # imposed as 1/2: the Results compare it with the exponent formula of the theory
        lx = np.tile(np.log(xs_fit[keep]), ys.shape[0]); ly = np.log(ys[:, keep]).ravel()
        p_fit, ln_a = np.polyfit(lx, ly, 1)
        a_fit = float(np.exp(ln_a)); p_fit = float(p_fit)
        info["coverage_fit"] = {"exponent": p_fit, "prefactor": a_fit, "window": [30, 300],
                                "per_method": {m: float(np.polyfit(np.log(xs_fit[keep]), np.log(y[keep]), 1)[0])
                                               for m, y in zip([m for m in METHODS if m != "iid"], ys)}}
        xs_draw = np.geomspace(20, 600, 60)
        axs[0].plot(xs_draw, a_fit * xs_draw ** p_fit, color="0.1", lw=1.6, ls=(0, (4, 2)), zorder=7)
        cands = [(x, a_fit * x ** p_fit * f) for f in (1.45, 1.7, 2.0) for x in (35, 50, 25, 70)]
        spot = _clear_spot(grid, bands_c, cands, log_y=True, margin=1.18)
        if spot is None:
            spot = (35.0, a_fit * 35.0 ** p_fit * 1.55)
        axs[0].text(spot[0], spot[1], rf"$\boldsymbol{{\propto N^{{{p_fit:.2f}}}}}$", fontsize=7.2, color="0.1", ha="right", va="bottom",
                    zorder=8, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
        # the theory's own curve for a biased cell: the stationary coverage C = E_b[1 - exp(-N q_b)] of the converged
        # OPES bias (biased_coverage_law.py; median over targets of the OPES Explore cells, no free parameter), a
        # ceiling the walkers approach late
        cm = "opes_explore"
        yc = th["coverage"].get(cm)
        if yc is not None and np.isfinite(yc).any():
            okc = np.isfinite(yc) & (grid >= 3) & (grid <= 2000)
            axs[0].plot(grid[okc], yc[okc], color=MCOL[cm], lw=1.6, ls=(0, (3, 1.5)), zorder=7)
            info["ceiling"] = {"method": cm, "curve": {f"{b:g}": float(np.interp(np.log(b), np.log(grid[okc]), yc[okc]))
                                                       for b in (10, 30, 100, 300, 1000)}}
            xl = 30.0
            axs[0].text(xl, float(np.interp(np.log(xl), np.log(grid[okc]), yc[okc])) * 1.12, r"$\boldsymbol{\mathbb{E}_b[1-e^{-Nq_b}]}$",
                        fontsize=7.2, color=MCOL[cm], ha="center", va="bottom", zorder=8,
                        path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    axs[0].set_title("exploration", fontsize=6.6, pad=2)
    axs[1].set_title("exploitation", fontsize=6.6, pad=2)
    axs[2].set_title("trade-off", fontsize=6.6, pad=2)
    axs[1].set_yscale("log")
    axs[1].set_ylim(0.003, 8)
    axs[1].set_ylabel(r"exploitation error (in $-\ln p$)", fontsize=6.6)
    if theory:
        # one universal curve: every method's error falls at the fixed-kernel rate N^-1/2 (eq. two-term-law), so
        # eps = b x^-1/2 with b by least squares over all five median curves for x >= 30
        xs_fit = grid[(grid >= 30) & (grid <= 2000)]
        ys = np.array([np.interp(np.log(xs_fit), np.log(grid), np.nan_to_num(errs[m], nan=np.nan)) for m in METHODS])
        keep = np.isfinite(ys).all(0) & (ys > 0).all(0)
        b_fit = float(np.exp(np.mean(np.log(ys[:, keep]) + 0.5 * np.log(xs_fit[keep]))))
        xs_draw = np.geomspace(5, 2000, 60)
        axs[1].plot(xs_draw, b_fit / np.sqrt(xs_draw), color="0.1", lw=1.6, ls=(0, (4, 2)), zorder=7)
        cands = [(x, b_fit / np.sqrt(x) * f) for f in (0.18, 0.12, 0.08) for x in (40, 25, 60)]
        spot = _clear_spot(grid, bands_e, cands, log_y=True, margin=1.6)
        if spot:
            axs[1].text(spot[0], spot[1], r"$\boldsymbol{\propto N^{-1/2}}$", fontsize=7.2, color="0.1", ha="left", va="top",
                        zorder=8, path_effects=[pe.withStroke(linewidth=2.0, foreground="white")])
    # (c) every cell at the budget on the same two axes, better up and to the right
    ax = axs[2]
    res = draw_frontier(ax, D, AGN_BUDGET, labels=False, fs=6.0)
    info["frontier"] = res
    info["front"] = res["front"]
    ax.set_xlabel(f"coverage of the support at {AGN_BUDGET:.0f}", fontsize=6.4, labelpad=1.5)
    ax.set_ylabel(r"exploitation error (in $-\ln p$)", fontsize=6.6)
    ax.annotate("better", xy=(0.98, 0.97), xytext=(0.8, 0.82), xycoords="axes fraction", fontsize=5.8, color="0.35",
                ha="center", va="center", arrowprops=dict(arrowstyle="-|>", color="0.45", lw=0.7))
    for a, l in zip(axs, letters):
        kw = {"fontproperties": bold_font} if bold_font is not None else {"fontsize": 9, "fontweight": "bold"}
        a.text(-0.2, 1.04, l, transform=a.transAxes, va="bottom", **kw)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
    handles = [plt.Line2D([], [], color=MCOL[m], lw=1.4, label=MNAME[m]) for m in METHODS]
    handles.append(plt.Line2D([], [], color="#26332a", lw=0.9, ls=(0, (3, 1.5)), label="Pareto front (medians)"))
    fig.legend(handles=handles, loc="upper center", ncol=6, fontsize=6.0, frameon=False, bbox_to_anchor=(0.5, 1.02),
               handlelength=1.6, columnspacing=1.2)
    fig.subplots_adjust(left=0.065, right=0.99, top=top, bottom=0.17 * 2.15 / height)
    if font_scale != 1.0:  # every label, tick label, title and legend entry (for a figure composed beside larger text)
        for t_ in fig.findobj(matplotlib.text.Text):
            t_.set_fontsize(t_.get_fontsize() * font_scale)
    fig.savefig(out / name, dpi=300); plt.close(fig)
    return info


def _conv_rounds(c: dict, ref: dict | None) -> int | None:
    if not ref:
        return None
    good = [s is not None and abs(s - ref["dF"]) <= 0.5 for s in c["dF"]["2"]]
    if not good or not good[-1]:
        return None
    i = len(good) - 1
    while i > 0 and good[i - 1]:
        i -= 1
    return int(c["rounds"][i])


def _pareto_points(D: dict) -> tuple[list, float]:
    """(coverage at the shortest cell's GPU-hours, accuracy-adjusted effective samples of p_2 per GPU-hour, method).

    n_acc = p_ref (1 - p_ref) / MSE with MSE = Var_boot(p_2) + (p_2 - p_ref)^2 and p_ref the i.i.d. population: the
    number of independent samples that would give the cell's mean-squared error. For the i.i.d. cell MSE = Var_boot.
    """
    ok = {m: c for m, c in D["cells"].items() if c.get("gpu_hours_now") and math.isfinite(c["gpu_hours_now"])}
    budget = min(c["gpu_hours"][-1] for c in ok.values())
    ref = D["cells"]["iid"]["p_now"][1]
    pts = []
    for m, c in ok.items():
        cov = _interp(c["gpu_hours"], c["coverage"], budget)
        p, var = c["p_now"][1], c["p_var"][1]
        mse = var + (0.0 if m == "iid" else (p - ref) ** 2)
        if cov is None or not mse > 0:
            continue
        pts.append((cov, ref * (1 - ref) / mse / c["gpu_hours_now"], m))
    return pts, budget


# ------------------------------------------------------------------------------- target-by-target figures
def _basin_panel(ax, t: str, cap: float = 12.0) -> dict:
    """Best single surface on the target's basin map, basin outlines and numbers."""
    B = json.loads((BFES / f"{t}.json").read_text())
    m = max(B["cells"], key=lambda k: (B["visited"][k], k == "iid", B["cells"][k]["ess"]))  # basin_fes_by_method's rule
    c = B["cells"][m]
    f = arr(c["f"])  # [iy][ix]
    lab_ = np.array(B["labels"]).T  # stored [ix][iy] -> [iy][ix]
    sx, sy = sc(B["cv_x"]), sc(B["cv_y"])
    ext = [B["x"][0] * sx, B["x"][1] * sx, B["y"][0] * sy, B["y"][1] * sy]
    ax.imshow(rgba_surface(f, None, cap), origin="lower", interpolation="nearest", aspect="auto", extent=ext)
    nb = int(B["nb"])
    xs = np.linspace(ext[0], ext[1], nb + 1); ys = np.linspace(ext[2], ext[3], nb + 1)
    xc, yc = 0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1])
    for k in range(1, len(B["basins"]) + 1):
        ax.contour(xc, yc, (lab_ == k).astype(float), levels=[0.5], colors=[BCOL[(k - 1) % 4]], linewidths=0.7)
    # zoom on what this surface and the basins cover
    fin = np.isfinite(f) | (lab_ > 0)
    jj, ii = np.nonzero(fin)
    x0, x1 = xs[max(ii.min() - 2, 0)], xs[min(ii.max() + 3, nb)]
    y0, y1 = ys[max(jj.min() - 2, 0)], ys[min(jj.max() + 3, nb)]
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
    for k, b in enumerate(B["basins"]):
        cx, cy = b["centre"][0] * sx, b["centre"][1] * sy
        # label offset toward the middle of the panel, so it stays inside
        dx = 0.08 * (x1 - x0) * (1 if cx < 0.5 * (x0 + x1) else -1)
        dy = 0.12 * (y1 - y0) * (1 if cy < 0.5 * (y0 + y1) else -1)
        ax.annotate(str(k + 1), (cx, cy), xytext=(cx + dx, cy + dy), color="white", fontsize=5.3,
                    ha="center", va="center", arrowprops=dict(arrowstyle="-", color=BCOL[k % 4], lw=0.6),
                    bbox=dict(boxstyle="circle,pad=0.12", fc=BCOL[k % 4], ec="white", lw=0.5))
    ax.set_xlabel(lab(B["cv_x"]), fontsize=5.2, labelpad=1)
    ax.set_ylabel(lab(B["cv_y"]), fontsize=5.2, labelpad=1)
    ax.tick_params(labelsize=4.8, length=1.5)
    ax.text(0.03, 0.96, f"{MNAME[m]}, R {c['round']:,}", transform=ax.transAxes, va="top", fontsize=4.9,
            color=MCOL[m], bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    return {"best": m, "round": c["round"], "ess": c["ess"], "visited": B["visited"],
            "pop_by_method": {mm: cc["pop"] for mm, cc in B["cells"].items()},
            "n_basin_by_method": {mm: cc["n_basin"] for mm, cc in B["cells"].items()},
            "pooled": [{"pop": b["pop"], "fmin": b["fmin"], "centre": [b["centre"][0] * sx, b["centre"][1] * sy],
                        "n": b["n_structures"]} for b in B["basins"]]}


def _pop_text(t: str, k: int, b: dict) -> str:
    """The i.i.d. population when the i.i.d. cell holds at least 20 samples in the basin, else its sample count."""
    B = json.loads((BFES / f"{t}.json").read_text())
    iid = B["cells"].get("iid")
    if iid and iid["n_basin"][k - 1] >= 20:
        return f"{pct(iid['pop'][k - 1])} (i.i.d.)"
    n = iid["n_basin"][k - 1] if iid else 0
    return f"{n} i.i.d. sample{'s' if n != 1 else ''}"


def _structure_panel(ax, t: str, k: int, b: dict, geo: dict, pocket: bool) -> None:
    ax.axis("off")
    img = BSTR / "images" / f"{t}_b{k}{'_pocket' if pocket else ''}.png"
    if not img.is_file():
        img = BSTR / "images" / f"{t}_b{k}.png"
    if img.is_file():
        ax.imshow(plt.imread(img))
    name = BASIN_NAMES.get((t, k))
    sub = f"{_pop_text(t, k, b)} · {b['n_structures']} str."
    ax.set_title(f"{k}: {name}\n{sub}" if name else f"basin {k}\n{sub}", fontsize=5.2, color=BCOL[(k - 1) % 4], pad=1.5)


#: An extra image column for a target: (path, title).
EXTRA_IMG = {"p38_apo": (_REPO / "outputs/analysis/twosite/images/apo_atp_two_shapes.png",
                         "ATP site: Tyr32 in shape A (blue)\nand shape B (orange)")}


def fig_targets(targets: tuple[str, ...], name: str, out: Path, pocket_targets: set[str]) -> dict:
    sel = json.loads((BSTR / "selection.json").read_text())
    geo = json.loads((BSTR / "geometry.json").read_text())
    ncol = 1 + max(len(sel[t]["basins"]) + (1 if t in EXTRA_IMG else 0) for t in targets)
    row_h, top_in, bot_in = 1.62, 0.12, 0.42
    H = row_h * len(targets) + top_in + bot_in
    fig, axes = plt.subplots(len(targets), ncol, figsize=(6.75, H), squeeze=False,
                             gridspec_kw={"width_ratios": [1.15] + [1] * (ncol - 1)})
    info = {}
    for i, t in enumerate(targets):
        info[t] = _basin_panel(axes[i][0], t)
        axes[i][0].set_title(TNAME[t], fontsize=6.6, pad=2, loc="left", fontweight="bold")
        nbas = len(sel[t]["basins"])
        for k in range(1, ncol):
            if k <= nbas:
                _structure_panel(axes[i][k], t, k, sel[t]["basins"][k - 1], geo.get(t, {}), t in pocket_targets)
            elif k == nbas + 1 and t in EXTRA_IMG:
                axes[i][k].axis("off")
                axes[i][k].imshow(plt.imread(EXTRA_IMG[t][0]))
                axes[i][k].set_title(EXTRA_IMG[t][1], fontsize=5.2, pad=1.5)
            else:
                axes[i][k].axis("off")
        info[t]["geo"] = geo.get(t, {})
    cax = fig.add_axes([0.02, 0.12 / H, 0.18, 0.06 / H])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, 12)), cax=cax, orientation="horizontal")
    cb.set_label(r"$F/k_BT$ (grey above 12)", fontsize=5, labelpad=1); cb.ax.tick_params(labelsize=4.6, length=1.2)
    fig.subplots_adjust(left=0.07, right=0.995, top=1 - top_in / H - 0.2 / H, bottom=bot_in / H + 0.12 / H, wspace=0.12,
                        hspace=0.5)
    fig.savefig(out / name, dpi=300); plt.close(fig)
    return info


# ------------------------------------------------------------------------------------------- ConforNet
DTM = _REPO / "outputs/analysis/confornet_dtm/dtm.json"
CN_NUMBERS = _REPO / "outputs/analysis/confornet_dtm/cn_figure_numbers.json"
#: ConforNet names on the figures and in the table ("ptsG" is bcMalT, the Bacillus cereus maltose EIIC).
CN_NAME = {"PF0708": "PF0708", "OCC_13226": "OCC_13226", "TSIB_1728": "TSIB_1728", "TM_1701": "TM_1701",
           "mdfA": "mdfA", "ptsG": "bcMalT (ptsG)"}
#: d_TM falls in two clusters (MATE orthologs <= 0.02; mdfA 0.55, bcMalT 0.65), so the axis of fig_cn_accuracy is
#: broken between these two segments; OCC_13226 and TSIB_1728 (0.006 and 0.005, within the seed-to-seed spread of
#: either) are drawn CN_DODGE apart about their own d_TM so that their markers do not overlap (each label gives d_TM).
CN_SEGMENTS = ((-0.0035, 0.0235), (0.52, 0.68))
CN_DODGE = {"TSIB_1728": -0.0018, "OCC_13226": 0.0018}
CN_MIN_IID = 20  # an i.i.d. population is quoted when its basin holds at least this many samples (else the count)


def _cn_iid(t: str, A_t: dict) -> dict:
    """The i.i.d. cell of ``t`` on the basin map, checked to be the map of accuracy.json (same basins)."""
    B = json.loads((BFES / f"{t}.json").read_text())
    assert len(B["basins"]) == len(A_t["basins"]) and all(
        abs(b["pop"] - a["pop"]) < 1e-3 for b, a in zip(B["basins"], A_t["basins"])), f"{t}: basin maps differ"
    return B


def fig_cn_accuracy(out: Path) -> dict:
    """RMSD of the nearest basin representative and of the closest sample to each reference state, and the i.i.d.
    population of that basin, against the structural distance d_TM of the target from PF0708 (broken axis)."""
    from matplotlib.lines import Line2D

    A = json.loads((CNACC / "accuracy.json").read_text())["targets"]
    D = json.loads(DTM.read_text())
    tau = 2.5
    fig = plt.figure(figsize=(3.3, 3.9))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.55, 1.0], height_ratios=[1.0, 1.0], wspace=0.06, hspace=0.1,
                          left=0.16, right=0.975, top=0.885, bottom=0.115)
    ax = [[fig.add_subplot(gs[i, j]) for j in range(2)] for i in range(2)]
    seg = lambda x: 0 if x < 0.3 else 1  # noqa: E731
    info = {}
    for t, T in A.items():
        d_tm = D[t]["d_tm"]
        j = seg(d_tm)
        x = d_tm + CN_DODGE.get(t, 0.0)
        w = CN_SEGMENTS[j][1] - CN_SEGMENTS[j][0]
        filled = not T["templated"]
        B = _cn_iid(t, T)
        iid = B["cells"]["iid"]
        info[t] = {"d_tm": d_tm, "x_drawn": x, "identity": D[t]["seq_identity"], "templated": T["templated"],
                   "sep": 10 * T["refs"]["separation"], "iid_round": iid["round"], "iid_n": iid["n"]}
        a1, a2 = ax[0][j], ax[1][j]
        for s, dx in ((1, -0.04 * w), (2, 0.04 * w)):
            col = STATE_COL[s]
            bb = T["best"][f"state{s}"]
            br = 10 * bb["basin_rmsd"]
            sr = 10 * min(c[f"min_rmsd{s}"] for c in T["cells"].values())  # closest recorded sample, any cell
            a1.plot([x + dx, x + dx], [sr, br], color=col, lw=0.6, alpha=0.6)
            a1.scatter([x + dx], [br], s=22, marker="o", color=col if filled else "white", edgecolors=col, lw=0.8, zorder=3)
            a1.scatter([x + dx], [sr], s=9, marker="_", color=col, lw=0.9, zorder=3)
            k = bb["basin"]
            pop, n = iid["pop"][k - 1], iid["n_basin"][k - 1]
            hit = br <= tau
            a2.scatter([x + dx], [pop], s=22, marker="o" if hit else "X", color=col if (filled or not hit) else "white",
                       edgecolors=col, lw=0.8, zorder=3)
            if n < CN_MIN_IID:  # a count, not a population
                a2.annotate(f"{n} i.i.d. sample{'s' if n != 1 else ''}", (x + dx, pop), xytext=(-4, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=4.6, color=col)
            info[t][f"state{s}"] = {"basin": k, "basin_rmsd": br, "closest_sample": sr,
                                    "saved_structure_rmsd": 10 * bb["structure_rmsd"], "basin_pop_iid": pop,
                                    "basin_n_iid": n, "basin_pop_map": T["basins"][k - 1]["pop"], "hit": hit,
                                    "min_sample_rmsd": {m: 10 * c[f"min_rmsd{s}"] for m, c in T["cells"].items()},
                                    "f": {m: c[f"f{s}"] for m, c in T["cells"].items()}}
        a1.text(x, 10.8, f"{CN_NAME[t]} ({d_tm:.3f})", rotation=90, fontsize=4.8, ha="center", va="top", color="0.3")
    for j in range(2):
        a1, a2 = ax[0][j], ax[1][j]
        a1.axhspan(0, tau, color="0.9", lw=0, zorder=0)
        a1.axhline(tau, color="0.4", lw=0.6, ls="--")
        a1.set_ylim(0, 11)
        a2.set_yscale("log"); a2.set_ylim(1e-5, 3.0)
        for a in (a1, a2):
            a.set_xlim(*CN_SEGMENTS[j])
            a.tick_params(labelsize=5.2, length=1.5)
        a1.tick_params(labelbottom=False)
        a1.xaxis.set_major_locator(plt.MultipleLocator(0.01 if j == 0 else 0.05))
        a2.xaxis.set_major_locator(plt.MultipleLocator(0.01 if j == 0 else 0.05))
        if j == 1:
            for a in (a1, a2):
                a.tick_params(labelleft=False)
    ax[0][1].text(0.96, 0.03, r"$\tau=2.5$ Å", transform=ax[0][1].transAxes, ha="right", va="bottom", fontsize=5)
    ax[0][0].set_ylabel("RMSD to reference state (Å)", fontsize=6)
    ax[1][0].set_ylabel("i.i.d. population of that basin", fontsize=6)
    for i in range(2):  # the break: inner spines hidden, slashes on the outer ones
        ax[i][0].spines["right"].set_visible(False)
        ax[i][1].spines["left"].set_visible(False)
        ax[i][1].tick_params(axis="y", which="both", left=False, labelleft=False)
        for j, xs_ in ((0, 1.0), (1, 0.0)):
            for ys_ in (0.0, 1.0):
                ax[i][j].plot([xs_ - 0.012 * (1.55 if j else 1.0), xs_ + 0.012 * (1.55 if j else 1.0)],
                              [ys_ - 0.025, ys_ + 0.025], transform=ax[i][j].transAxes, color="k", lw=0.5, clip_on=False)
    fig.text((0.16 + 0.975) / 2, 0.045, r"structural distance to PF0708, $d_{\mathrm{TM}}$", ha="center", fontsize=6)
    h = [Line2D([], [], marker="o", ls="", color=STATE_COL[1], ms=4, label="inward-facing (state 1)"),
         Line2D([], [], marker="o", ls="", color=STATE_COL[2], ms=4, label="outward-facing (state 2)"),
         Line2D([], [], marker="o", ls="", mfc="white", mec="0.3", ms=4, label="templated reference"),
         Line2D([], [], marker="_", ls="", color="0.3", ms=6, label="closest sample, any cell"),
         Line2D([], [], marker="X", ls="", color="0.3", ms=4, label="no basin within τ")]
    fig.legend(handles=h, fontsize=4.8, frameon=False, loc="upper center", bbox_to_anchor=(0.56, 1.005), ncol=2,
               handletextpad=0.3, columnspacing=1.2)
    fig.savefig(out / "fig_cn_accuracy.pdf"); plt.close(fig)
    return info


def fig_cn_structures(out: Path) -> dict:
    A = json.loads((CNACC / "accuracy.json").read_text())["targets"]
    img = CNACC / "images"
    ncol = 2 + max(len(T["basins"]) for T in A.values())
    fig, axes = plt.subplots(len(A), ncol, figsize=(6.75, 1.36 * len(A) + 0.3), squeeze=False,
                             gridspec_kw={"width_ratios": [1.25] + [0.82] * (ncol - 1)})
    for i, (t, T) in enumerate(A.items()):
        ax = axes[i][0]
        d12 = 10 * T["refs"]["separation"]
        hi = max(d12, 10 * T["x"][1], 10 * T["y"][1]) + 0.8
        ax.axvspan(0, 2.5, color=STATE_COL[1], alpha=0.12, lw=0)
        ax.axhspan(0, 2.5, color=STATE_COL[2], alpha=0.12, lw=0)
        f = arr(T["f"]).T  # x-major -> [iy][ix]
        ax.imshow(rgba_surface(f, None, 12.0), origin="lower", interpolation="nearest", aspect="auto",
                  extent=[10 * T["x"][0], 10 * T["x"][1], 10 * T["y"][0], 10 * T["y"][1]], zorder=2)
        ax.scatter([0], [d12], marker="*", s=40, color=STATE_COL[1], edgecolors="k", lw=0.4, zorder=4, clip_on=False)
        ax.scatter([d12], [0], marker="*", s=40, color=STATE_COL[2], edgecolors="k", lw=0.4, zorder=4, clip_on=False)
        for b in T["basins"]:
            k = b["k"]
            ax.text(10 * b["rep_cv"][0], 10 * b["rep_cv"][1], str(k), color="white", fontsize=5, ha="center", va="center", zorder=5,
                    bbox=dict(boxstyle="circle,pad=0.1", fc=CN_BCOL[(k - 1) % 4], ec="white", lw=0.4))
        ax.set_xlim(0, hi); ax.set_ylim(0, hi); ax.set_aspect("equal")
        ax.tick_params(labelsize=4.6, length=1.3)
        ax.set_xlabel("RMSD to inward-facing (Å)", fontsize=4.9, labelpad=0.5)
        ax.set_ylabel(f"{t}\nRMSD to outward (Å)", fontsize=4.9, labelpad=0.5)
        tag = "templated on PF0708" if T["templated"] else "crystal pair"
        ax.set_title(f"$d$ = {T['d']:.2f}, {tag}", fontsize=5.0, pad=1.5)
        ax = axes[i][1]
        ax.axis("off")
        p = img / f"{t}_refs.png"
        if p.is_file():
            ax.imshow(plt.imread(p))
        r1, r2 = T["refs"]["pdb"]
        ax.set_title(f"{r1} (IF) / {r2} (OF)\n{d12:.1f} Å apart", fontsize=5.0, pad=1.5)
        for k in range(1, ncol - 1):
            ax = axes[i][k + 1]
            ax.axis("off")
            if k > len(T["basins"]):
                continue
            b = T["basins"][k - 1]
            p = img / f"{t}_b{k}.png"
            if p.is_file():
                ax.imshow(plt.imread(p))
            near = 1 if b["rep_cv"][0] <= b["rep_cv"][1] else 2
            r = 10 * b["rep_cv"][near - 1]
            ax.set_title(f"basin {k}: {pct(b['pop'])}\n{r:.1f} Å to {'IF' if near == 1 else 'OF'}",
                         fontsize=5.0, color=CN_BCOL[(k - 1) % 4], pad=1.5)
    fig.subplots_adjust(left=0.07, right=0.995, top=0.975, bottom=0.03, wspace=0.08, hspace=0.42)
    fig.savefig(out / "fig_cn_structures.pdf", dpi=300); plt.close(fig)
    return {}


def fig_matrix(targets: tuple[str, ...], name: str, out: Path, cap: float = 12.0) -> dict:
    """Appendix matrix: every cell's own reweighted surface on its target's basin map, basin outlines drawn."""
    n_c = len(METHODS)
    fig, axes = plt.subplots(len(targets), n_c, figsize=(6.75, 1.22 * len(targets) + 0.55), squeeze=False)
    meta: dict = {}
    for i, t in enumerate(targets):
        B = json.loads((BFES / f"{t}.json").read_text())
        sx, sy = sc(B["cv_x"]), sc(B["cv_y"])
        ext = [B["x"][0] * sx, B["x"][1] * sx, B["y"][0] * sy, B["y"][1] * sy]
        nb = int(B["nb"])
        lab_ = np.array(B["labels"]).T
        xs = np.linspace(ext[0], ext[1], nb + 1); ys = np.linspace(ext[2], ext[3], nb + 1)
        xc, yc = 0.5 * (xs[1:] + xs[:-1]), 0.5 * (ys[1:] + ys[:-1])
        for j, m in enumerate(METHODS):
            ax = axes[i][j]
            ax.tick_params(labelsize=4.4, length=1.2, pad=1)
            c = B["cells"].get(m)
            if c:
                ax.imshow(rgba_surface(arr(c["f"]), None, cap), origin="lower", interpolation="nearest", aspect="auto", extent=ext)
                for k in range(1, len(B["basins"]) + 1):
                    ax.contour(xc, yc, (lab_ == k).astype(float), levels=[0.5], colors=[BCOL[(k - 1) % 4]], linewidths=0.5)
                ptxt = " / ".join(pct(v) if v > 0 else "0" for v in c["pop"]) if len(c["pop"]) > 1 else ""
                ax.text(0.03, 0.96, f"R {c['round']:,}" + (f"\n{ptxt}" if ptxt else ""), transform=ax.transAxes, va="top",
                        fontsize=4.2, bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
                meta[f"{t}/{m}"] = {"round": c["round"], "ess": c["ess"], "pop": c["pop"], "n_basin": c["n_basin"]}
            else:
                ax.set_facecolor("#f2f2f2")
                ax.text(0.5, 0.5, "no samples", transform=ax.transAxes, ha="center", va="center", fontsize=5, color="0.4")
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            if i == 0:
                ax.set_title(MNAME[m], fontsize=6.0, color=MCOL[m], pad=2)
            if j == 0:
                ax.set_ylabel(f"{TNAME[t]}\n{lab(B['cv_y'])}", fontsize=4.8, labelpad=1)
            else:
                ax.set_yticklabels([])
            if j == 2:
                ax.set_xlabel(lab(B["cv_x"]), fontsize=4.8, labelpad=0.5)
    cax = fig.add_axes([0.3, 0.012, 0.4, 0.008])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap="viridis", norm=plt.Normalize(0, cap)), cax=cax, orientation="horizontal")
    cb.set_label(r"$F/k_BT$ (grey above %d)" % cap, fontsize=5, labelpad=1); cb.ax.tick_params(labelsize=4.6, length=1.2)
    fig.subplots_adjust(left=0.1, right=0.99, top=1 - 0.25 / (1.22 * len(targets) + 0.55), bottom=0.5 / (1.22 * len(targets) + 0.55),
                        wspace=0.08, hspace=0.42)
    fig.savefig(out / name, dpi=300); plt.close(fig)
    return meta


def tab_convergence(out: Path) -> None:
    """Per Boltz-2 multi-basin target and cell: rounds, GPU-hours, coverage, basins visited, dF_2 and samples in basin 2."""
    conv = load_conv()
    fmt = lambda v, d=1: "--" if v is None or (isinstance(v, float) and not math.isfinite(v)) else f"{v:,.{d}f}"  # noqa: E731
    lines = [r"\begin{tabular}{@{}llrrrrrr@{}}", r"\toprule",
             r"Target & Method & Rounds & GPU-h & Coverage & Basins & $\Delta(-\ln p)_2$ & In basin 2 \\", r"\midrule"]
    for t in ("mek1", "p38_apo", "cryptic", "p38_gg5", "p38_sb2_gg5", "kinase", "cryptic_swing"):
        D = conv.get(t)
        if not D:
            continue
        first = True
        for m in METHODS:
            c = D["cells"].get(m)
            if c is None:
                continue
            y, lo, hi = c["dF"]["2"][-1], c["dF_lo"]["2"][-1], c["dF_hi"]["2"][-1]
            df = "--" if y is None else (f"{y:.2f}" + (f" [{lo:.2f}, {hi:.2f}]" if lo is not None and hi is not None else ""))
            tex = TNAME[t].replace("α", r"$\alpha$").replace("–", "--").replace("_", r"\_")
            lines.append(f"{tex if first else ''} & {MNAME[m]} & {c['round_now']:,} & {fmt(c['gpu_hours_now'])} & "
                         f"{c['coverage'][-1]:.2f} & {c['basins_found'][-1]}/{D['n_basins']} & {df} & {c['n_basin_samples'][1]:,} \\\\")
            first = False
        lines.append(r"\addlinespace[2pt]")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_convergence.tex").write_text("\n".join(lines) + "\n")


def tab_cn_basins(out: Path) -> None:
    """Per ConforNet target and basin: d_TM from PF0708, the i.i.d. population and sample count (a basin with fewer
    than CN_MIN_IID i.i.d. samples gets its count only, ``--`` as population), and the RMSD of the representative to
    each state (bold within tau = 2.5 A). References templated on PF0708 marked with a dagger."""
    A = json.loads((CNACC / "accuracy.json").read_text())["targets"]
    D = json.loads(DTM.read_text())
    lines = [r"\begin{tabular}{@{}lcrrrrr@{}}", r"\toprule",
             r"Target & $d_{\mathrm{TM}}$ & Basin & i.i.d.\ population & i.i.d.\ samples & IF (\AA) & OF (\AA) \\",
             r"\midrule"]
    for t, T in A.items():
        iid = _cn_iid(t, T)["cells"]["iid"]
        for j, b in enumerate(T["basins"]):
            nm = (CN_NAME[t].replace("_", r"\_") + (r"$^\dagger$" if T["templated"] else "")) if j == 0 else ""
            dd = f"{D[t]['d_tm']:.3f}" if j == 0 else ""
            p, n = iid["pop"][b["k"] - 1], iid["n_basin"][b["k"] - 1]
            ptxt = "--" if n < CN_MIN_IID else (f"{100 * p:.2f}\\%" if p >= 1e-3 else f"{100 * p:.3f}\\%")
            r1, r2 = 10 * b["rep_cv"][0], 10 * b["rep_cv"][1]
            c1 = rf"\textbf{{{r1:.1f}}}" if r1 <= 2.5 else f"{r1:.1f}"
            c2 = rf"\textbf{{{r2:.1f}}}" if r2 <= 2.5 else f"{r2:.1f}"
            lines.append(f"{nm} & {dd} & {b['k']} & {ptxt} & {n:,} & {c1} & {c2} \\\\")
        lines.append(r"\addlinespace[2pt]")
    lines[-1:] = [r"\bottomrule", r"\end{tabular}"]
    (out / "tab_cn_basins.tex").write_text("\n".join(lines) + "\n")


def cn_figure_numbers(acc: dict) -> dict:
    """Every number behind the ConforNet pages, the accuracy figure and the table, into ``CN_NUMBERS``: per target the
    identity and d_TM, per shown basin its populations (i.i.d., OPES MetaD, OPES Explore), the representative's RMSD to
    IF and OF, its state and the lobe gaps behind it (``paper_target_panels.cn_state``), and per reference state the
    accuracy figure's nearest-basin and closest-sample RMSD (``acc``, from fig_cn_accuracy)."""
    import datetime

    from scripts.progress_report.paper_target_panels import CN_ROWS, cn_shown, cn_state

    A = json.loads((CNACC / "accuracy.json").read_text())["targets"]
    D = json.loads(DTM.read_text())
    res: dict = {"written": datetime.datetime.now().isoformat(timespec="minutes"),
                 "sources": {"basin_fes": str(BFES), "accuracy": str(CNACC / "accuracy.json"), "dtm": str(DTM)},
                 "tau_A": 2.5, "min_iid_samples": CN_MIN_IID, "targets": {}}
    for t in OF3P_T:
        T = A[t]
        B = _cn_iid(t, T)
        cells = B["cells"]
        basins = {}
        for k in range(1, len(B["basins"]) + 1):
            b = T["basins"][k - 1]
            row = {"shown": k in cn_shown(t), "rep_rmsd_A": {"IF": 10 * b["rep_cv"][0], "OF": 10 * b["rep_cv"][1]},
                   "centre_rmsd_A": {"IF": 10 * B["basins"][k - 1]["centre"][0], "OF": 10 * B["basins"][k - 1]["centre"][1]},
                   "pop_map": B["basins"][k - 1]["pop"]}
            for m, c in cells.items():
                row[m] = {"pop": c["pop"][k - 1], "n": c["n_basin"][k - 1], "round": c["round"], "ess": c["ess"]}
            if row["shown"]:
                st = cn_state(t, k)
                row.update({kk: st[kk] for kk in ("class", "text", "nearer", "lobe_gap_A", "ref_lobe_gap_A", "openness",
                                                  "fraction_toward_other", "rep")})
                assert abs(st["rep_rmsd_A"]["IF"] - row["rep_rmsd_A"]["IF"]) < 0.05, (t, k, "inset is not this rep")
            basins[str(k)] = row
        res["targets"][t] = {"name": CN_NAME[t], "fold": CN_ROWS[t][1], "identity": D[t]["seq_identity"],
                             "d_tm": D[t]["d_tm"], "d_tm_seed_mean": D[t]["d_tm_seeds"]["mean"],
                             "d_tm_seed_sd": D[t]["d_tm_seeds"]["sd"], "templated": T["templated"],
                             "refs": T["refs"], "basins": basins, "accuracy": acc.get(t)}
    CN_NUMBERS.write_text(json.dumps(res, indent=1, default=str))
    return {"written": str(CN_NUMBERS)}


def main() -> None:
    global AGN, CONV, BFES
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--build", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--preview", action="store_true")
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--agnostic-dir", type=Path, default=None, help=f"convergence_agnostic output (default {AGN})")
    ap.add_argument("--convergence-dir", type=Path, default=None, help=f"convergence_basins output (default {CONV})")
    ap.add_argument("--bfes-dir", type=Path, default=None, help=f"basin_fes_by_method output (default {BFES})")
    a = ap.parse_args()
    AGN = a.agnostic_dir or AGN
    CONV = a.convergence_dir or CONV
    BFES = a.bfes_dir or BFES
    if a.preview:
        from matplotlib.figure import Figure

        _save = Figure.savefig

        def _with_png(self, fname, *args, **kw):
            _save(self, fname, *args, **kw)
            if str(fname).endswith(".pdf"):
                _save(self, str(fname)[:-4] + ".png", dpi=130)

        Figure.savefig = _with_png
    a.out.mkdir(parents=True, exist_ok=True)
    nums_path = a.out / "results_numbers.json"
    nums = json.loads(nums_path.read_text()) if nums_path.is_file() else {}
    jobs = {"agnostic": lambda: fig_agnostic(a.out),
            "overview": lambda: fig_overview(a.build, a.out),
            "targets": lambda: fig_targets(MATRIX, "fig_boltz_targets.pdf", a.out, {"mek1", "1a9u"}),
            "p38": lambda: fig_targets(P38, "fig_p38.pdf", a.out, {"p38_gg5", "p38_sb2_gg5"}),
            "cn_accuracy": lambda: fig_cn_accuracy(a.out),
            "cn_structures": lambda: fig_cn_structures(a.out),
            "matrix": lambda: {"boltz": fig_matrix(MATRIX, "fig_matrix_boltz.pdf", a.out),
                               "added": fig_matrix(P38 + ("cryptic_swing",), "fig_matrix_added.pdf", a.out),
                               "confornet": fig_matrix(OF3P_T, "fig_matrix_confornet.pdf", a.out)}}
    for k, fn in jobs.items():
        if a.only and k not in a.only:
            continue
        nums[k] = fn()
        if k == "cn_accuracy":
            cn_figure_numbers(nums[k])
        print("done", k, flush=True)
    if (CNACC / "accuracy.json").is_file():  # the ConforNet table (not in the Boltz-2 reproducibility package)
        tab_cn_basins(a.out)
    tab_convergence(a.out)
    nums_path.write_text(json.dumps(nums, indent=1, default=str))


if __name__ == "__main__":
    main()

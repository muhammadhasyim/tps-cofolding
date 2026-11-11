#!/usr/bin/env python
"""The main-text figures of the Cell Systems manuscript, drawn from the data in one style (Figure 1's: CMU Serif, bold
panel letters, tight axes, the paper's colours).

Every panel reads the analysis outputs, not a picture of them:

* case rows (landscape, structures with leader lines, profile along the string, energetics) are
  ``case_figure_draw.draw_row`` on the consensus of ``landscape_states``;
* per-residue motions against the crystals and distances to the training set are the accumulators of
  ``scripts.progress_report.experiment_figure`` (i.i.d. cells);
* the rest read their own outputs, named at each function.

    python -m scripts.paper.cell_figures eftu            # one figure
    python -m scripts.paper.cell_figures all --out <paper>/figures

Figures are 6.75 in wide (the text width) and as tall as their content needs.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper import case_figure_draw as C

REPO = Path(__file__).resolve().parents[2]
OUT_DIR = REPO / "outputs/analysis/cell_figures"
W = C.PAGE_W
FS = C.FS
INK, OCHRE, BLUE, PURPLE, GREEN, RED = C.INK, "#b57a00", "#2f6f9f", "#5b2a86", "#1f9d63", "#c0392b"
GOLD, SAGE = "#d9a441", "#8dba8f"  # the insets' moving group and the rest of the protein
GREY = "#a3a8a0"


# ------------------------------------------------------------------------------------------------ helpers
def begin(height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    C.style(plt)
    return plt.figure(figsize=(W, height))


def axin(fig, height: float, x: float, y: float, w: float, h: float, **kw):
    """Axes at inches (x, y) from the bottom left, w by h."""
    return fig.add_axes([x / W, y / height, w / W, h / height], **kw)


def letter(fig, height: float, x: float, y_top: float, text: str) -> None:
    fig.text(x / W, 1 - y_top / height, text, fontproperties=C.bold(FS["title"]), ha="left", va="top")


def tidy(ax, xl: str = "", yl: str = "", right: bool = False) -> None:
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(right and sp == "right")
    ax.tick_params(labelsize=FS["tick"], pad=1.5)
    if xl:
        ax.set_xlabel(xl, fontsize=FS["label"], labelpad=1.5)
    if yl:
        ax.set_ylabel(yl, fontsize=FS["label"], labelpad=1.5)


def save(fig, name: str, out: Path | None) -> Path:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / f"fig_cell_{name}.pdf"
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=200)
    if out is not None:
        out.mkdir(parents=True, exist_ok=True)
        fig.savefig(out / path.name, dpi=300)
    import matplotlib.pyplot as plt

    plt.close(fig)
    return path


# ------------------------------------------------------------------------------------------------ panels
def per_residue(ax, p: dict, *, crystal_label: str, model_label: str | None = None, shade=None, domains=None,
                rmsf_label: str = "RMSF (Å)", rmsf_text: str = "model RMSF (right)", xl: str = "",
                ymax: float | None = None, rmsf_frac: float = 0.45, label_top: float = 0.97) -> None:
    """C-alpha displacement between the two crystal states (ink) and between the model's two states (ochre) after the
    core superposition, with the model's RMSF on the right axis (blue); optional shaded residue ranges and a domain
    ribbon above the axes. Lines are labelled in place."""
    r = p["resn"]
    if shade:
        for a, b in shade:
            ax.axvspan(a, b, color="#eef0ec", lw=0, zorder=0)
    ax.plot(r, p["crystal"], color=INK, lw=0.9, zorder=3)
    if "model" in p:
        ax.plot(r, p["model"], color=OCHRE, lw=0.9, zorder=3)
    ax.set_xlim(r.min(), r.max())
    top = np.nanmax(p["crystal"]) if ymax is None else ymax
    ax.set_ylim(0, top * 1.12)
    tidy(ax, xl, "Cα displacement (Å)")
    ax2 = ax.twinx()
    ax2.plot(r, p["rmsf"], color=BLUE, lw=0.7, zorder=2)
    ax2.set_ylim(0, np.nanmax(p["rmsf"]) / rmsf_frac)
    ax2.set_ylabel(rmsf_label, fontsize=FS["label"], color=BLUE, labelpad=1.5)
    ax2.tick_params(axis="y", colors=BLUE, labelsize=FS["tick"], pad=1.5)
    for sp in ("top", "left"):
        ax2.spines[sp].set_visible(False)
    ax2.spines["right"].set_color(BLUE)
    # in-place labels, stacked at the upper right
    xs = ax.transAxes
    ax.text(0.99, label_top, crystal_label, transform=xs, ha="right", va="top", fontsize=FS["legend"], color=INK)
    if model_label:
        ax.text(0.99, label_top - 0.13, model_label, transform=xs, ha="right", va="top", fontsize=FS["legend"], color=OCHRE)
    ax.text(0.99, label_top - (0.26 if model_label else 0.13), rmsf_text, transform=xs, ha="right", va="top",
            fontsize=FS["legend"], color=BLUE)
    if domains:
        for name, a, b, col in domains:
            ax.add_patch(__import__("matplotlib.patches", fromlist=["Rectangle"]).Rectangle(
                (a, 1.015), b - a, 0.045, transform=ax.get_xaxis_transform(), color=col, lw=0, clip_on=False))
            ax.text((a + b) / 2, 1.075, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                    fontsize=FS["legend"], color=INK)


def training_strip(ax, points: list[dict], order: list[tuple[str, str, str]], xmax: float = 17.0) -> None:
    """Per protein state: the C-alpha RMSD of its i.i.d. structures to the nearest pre-cutoff training chain (ochre) and
    to the crystal of the state (blue; hollow grey where the state has no crystal), median with the 10--90 % range."""
    byname = {p["label"]: p for p in points}
    ax.axvspan(0, 3.0, color="#eef0ec", lw=0, zorder=0)
    ax.axvline(3.0, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    for i, (key, name, sub) in enumerate(order):
        p = byname[key]
        for off, vals, col, filled in ((-0.17, p["train"], OCHRE, True),
                                        (0.17, p["crystal"], BLUE if p["has_crystal"] else GREY, p["has_crystal"])):
            lo, md, hi = vals
            ax.plot([lo, hi], [i + off] * 2, color=col, lw=1.8, solid_capstyle="round", zorder=3)
            ax.plot(md, i + off, "o", ms=3.6, mfc=col if filled else "white", mec=col, mew=0.8, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([name for _k, name, _sub in order], fontsize=FS["tick"])
    ax.set_ylim(len(order) - 0.45, -0.55)
    ax.set_xlim(0, xmax)
    tidy(ax, "Cα RMSD (Å)")
    ax.text(3.0, -0.62, "3 Å", fontsize=FS["legend"], ha="center", va="bottom", color="#6b7169")
    ax.plot([], [], "o", color=OCHRE, ms=3.6, label="training")
    ax.plot([], [], "o", color=BLUE, ms=3.6, label="crystal")
    ax.legend(loc="upper right", fontsize=FS["legend"], frameon=False, handletextpad=0.1, borderaxespad=0.0,
              labelspacing=0.15, handlelength=0.6, bbox_to_anchor=(1.0, 1.06))


# ------------------------------------------------------------------------------------------------ figures
def fig_eftu(out: Path | None = None) -> Path:
    from scripts.progress_report import experiment_figure as E

    h_a, h_b = C.row_height("cryptic"), 1.62
    H = h_a + h_b
    fig = begin(H)
    C.draw_row(fig, "cryptic", y0=h_b, title="A")
    letter(fig, H, 0.02, h_a + 0.05, "B")
    ef = E.profile("cryptic", ("region_compact", "region_open"))
    off = E.OFFSET["cryptic"]
    dom = [("I", 1 + off, 210 + off, GOLD), ("II", 211 + off, 310 + off, SAGE), ("III", 311 + off, 403 + off, SAGE)]
    ax_b = axin(fig, H, 0.62, 0.42, 3.80, 0.88)
    per_residue(ax_b, ef, crystal_label="crystals, 1EXM → 1TUI", model_label="model, compact → open",
                shade=None, domains=dom, xl="residue (Thermus EF-Tu numbering)")
    letter(fig, H, 4.98, h_a + 0.05, "C")
    ax_c = axin(fig, H, 5.62, 0.42, 1.10, 0.98)
    training_strip(ax_c, E.state_points(), [("EF-Tu compact", "compact", "n = 400"), ("EF-Tu half-open", "half-open", "n = 91"),
                                            ("EF-Tu open", "open", "n = 15")])
    return save(fig, "eftu", out)


def populations(ax) -> None:
    """Alternative-state penalty (kT) from the model's independent counts against the measured or conditional estimate
    of each equilibrium (``fig1_realdata.THERMO``; appendix 'Measured equilibria'); an arrow where the experiment is a
    bound. Different constructs, temperatures and state definitions: central values, no error bars."""
    from scripts.paper.fig1_realdata import THERMO

    rows = list(THERMO)
    names = ["chignolin", "Src SH3–SH2", "Src SH3", "p38α DFG", "EF-Tu·GDP open"]
    for i, (_lab, meas, model, bound) in enumerate(rows):
        lo, hi = meas if isinstance(meas, tuple) else (meas, meas)
        meas = hi
        ax.plot([meas, model], [i, i], color=GREY, lw=1.0, zorder=1)
        if hi > lo:  # two measurements: a bar between them
            ax.plot([lo, hi], [i, i], color=BLUE, lw=1.6, zorder=2)
            ax.plot(lo, i, "o", color=BLUE, ms=4.2, zorder=3)
        ax.plot(meas, i, "o", color=BLUE, ms=4.2, zorder=3)
        ax.plot(model, i, "s", color=OCHRE, ms=4.2, zorder=3)
        if bound:
            sgn = 1 if bound == "lower" else -1
            ax.annotate("", (meas + sgn * 1.0, i), (meas, i), arrowprops={"arrowstyle": "-|>", "lw": 0.7, "color": BLUE,
                                                                             "shrinkA": 2.5, "shrinkB": 0})
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels(names, fontsize=FS["tick"])
    ax.set_ylim(len(rows) - 0.4, -0.7)
    ax.set_xlim(0, 13.5)
    tidy(ax, "penalty ($k_{\\mathrm{B}}T$)")
    ax.plot([], [], "o", color=BLUE, ms=4.2, label="experiment")
    ax.plot([], [], "s", color=OCHRE, ms=4.2, label="model")
    ax.legend(loc="lower right", bbox_to_anchor=(1.02, 0.99), ncol=2, fontsize=FS["legend"], frameon=False,
              handletextpad=0.1, columnspacing=0.6, borderaxespad=0.0)


def fig_chignolin_src(out: Path | None = None) -> Path:
    from scripts.progress_report import experiment_figure as E

    h1, h2, h3 = C.row_height("chignolin"), C.row_height("kinase"), 1.55
    H = h1 + h2 + h3
    fig = begin(H)
    C.draw_row(fig, "chignolin", y0=h2 + h3, title="A")
    C.draw_row(fig, "kinase", y0=h3, title="B")
    sr = E.profile("kinase", None)
    letter(fig, H, 0.02, h1 + h2 + 0.05, "C")
    ax_c = axin(fig, H, 0.62, 0.42, 3.75, 0.88)
    per_residue(ax_c, sr, crystal_label="crystals, 2SRC → 1Y57", xl="residue (chicken c-Src numbering)", rmsf_frac=0.45)
    letter(fig, H, 4.78, h1 + h2 + 0.05, "D")
    ax_d = axin(fig, H, 5.62, 0.42, 1.10, 0.98)
    populations(ax_d)
    return save(fig, "chignolin_src", out)


def mode_heating(ax) -> None:
    """Relative temperature of the resolved principal modes (variance over the base replica's) against the score shift
    of the tilt, with the harmonic law (matrix freeze ``tempering_numbers.json``; appendix 'Mode variance')."""
    d = json.loads((REPO / "outputs/analysis/matrix_freeze_20261020/tempering_numbers.json").read_text())["modes"]
    for key, name, col in (("chignolin", "chignolin", PURPLE), ("mek1_fzc", "MAP2K1–FZC", OCHRE)):
        m = [r["shift"] for r in d[key]]
        ax.plot(m, [r["median_t_rel"] for r in d[key]], "o-", color=col, lw=1.0, ms=3.6, label=name, zorder=3)
        ax.plot(m, [r["median_law"] for r in d[key]], color=col, lw=0.7, ls=(0, (2, 1.5)), zorder=2)
    ax.axhline(1.0, color=GREY, lw=0.5, zorder=1)
    ax.axvline(-0.2, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    ax.invert_xaxis()
    ax.set_ylim(0.9, 1.5)
    tidy(ax, "score shift $m$", "median $T_{\\mathrm{rel}}$ of the modes")
    ax.legend(loc="upper left", fontsize=FS["legend"], frameon=False, handletextpad=0.2, borderaxespad=0.1,
              labelspacing=0.2)
    ax.text(0.99, 0.04, "dashed: harmonic law", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS["legend"],
            color="#6b7169")


def training_site(ax) -> None:
    """MEK1 structures from before the training cutoff in which a polar atom lies within 1 Å of the amine of each of the
    model's two poses, by ligand class (``experiment_check/training/mek1.json``)."""
    s = json.loads((REPO / "outputs/analysis/experiment_check/training/mek1.json").read_text())["summary"]
    groups = [("nucleotide", "nucleotide-bound"), ("inhibitor", "inhibitor-bound")]
    w = 0.36
    for i, (g, _name) in enumerate(groups):
        for j, (basin, col) in enumerate((("basin1", PURPLE), ("basin2", OCHRE))):
            e = s[f"{basin}_{g}"]
            n, k = e["n_ligands"], e["n_within_1A_polar"]
            x = i + (j - 0.5) * (w + 0.04)
            ax.bar(x, k, width=w, color=col, lw=0)
            ax.text(x, k + 1.2, f"{k}/{n}", ha="center", va="bottom", fontsize=FS["legend"] + 0.5, color=INK)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([n for _g, n in groups], fontsize=FS["tick"])
    ax.set_ylim(0, 47)
    tidy(ax, "", "structures with a polar atom\nwithin 1 Å of the amine")
    from matplotlib.patches import Patch

    ax.legend(handles=[Patch(color=PURPLE, label="state 1 amine site"), Patch(color=OCHRE, label="state 2 amine site")],
              loc="upper right", fontsize=FS["legend"], frameon=False, handlelength=0.9, handletextpad=0.3,
              borderaxespad=0.0, labelspacing=0.2)


def fig_mek1(out: Path | None = None) -> Path:
    h1, h2 = C.row_height("mek1"), 1.68
    H = h1 + h2
    fig = begin(H)
    C.draw_row(fig, "mek1", y0=h2, title="A")
    letter(fig, H, 0.02, h1 + 0.05, "B")
    training_site(axin(fig, H, 1.00, 0.30, 3.20, 1.12))
    return save(fig, "mek1", out)


def fig_p38(out: Path | None = None) -> Path:
    from scripts.progress_report import experiment_figure as E

    h1, h2, h3 = C.row_height("p38_gg5"), C.row_height("p38_apo"), 1.55
    H = h1 + h2 + h3
    fig = begin(H)
    C.draw_row(fig, "p38_gg5", y0=h2 + h3, title="A")
    C.draw_row(fig, "p38_apo", y0=h3, title="B")
    p3 = E.profile("p38_gg5", ("basin1", "basin2"), rmsf_target="p38_sb2_gg5")
    lip = [(a + 3, b + 3) for a, b in E.TARGETS["p38_gg5"]["measure"]]
    letter(fig, H, 0.02, h1 + h2 + 0.05, "C")
    ax = axin(fig, H, 0.62, 0.42, 5.55, 0.88)
    per_residue(ax, p3, crystal_label="crystals, 1A9U → 3HVC", model_label="model, 4-FPP ATP site → lipid pocket",
                shade=lip, xl="residue (UniProt p38α numbering)", rmsf_label="RMSF (Å)",
                rmsf_text="model RMSF, SB203580 + 4-FPP (right)", rmsf_frac=0.7)
    return save(fig, "p38", out)


def fig_double_well(out: Path | None = None) -> Path:
    """The two double wells in one figure: the MAP2K1-FZC row over the ligand-free p38alpha gate row (compact rows)."""
    C.set_layout("compact")
    try:
        h1, h2 = C.row_height("mek1"), C.row_height("p38_apo")
        H = h1 + h2
        fig = begin(H)
        C.draw_row(fig, "mek1", y0=h2, title="A")
        C.draw_row(fig, "p38_apo", y0=0.0, title="B")
        return save(fig, "double_well", out)
    finally:
        C.set_layout("default")


def crystal_note(fig, height: float, x: float, y: float, text: str) -> None:
    """One short line under an overlay naming each experimental structure, its colour and its distance to state 1."""
    fig.text(x / W, y / height, text, fontsize=FS["legend"], ha="left", va="center")


def chignolin_per_residue() -> dict:
    """Per-residue C-alpha statistics of chignolin: the spread (RMSF) of the 1UAO NMR ensemble over its 18 models, the
    model's RMSF over the independent draws of its two last dumped rounds (296 structures), and the displacement from
    state 1 to the frayed state 2 (medoids) after superposing the hairpin core, residues 3-8. Cached as JSON."""
    import gemmi

    cache = OUT_DIR / "chignolin_per_residue.json"
    if cache.is_file():
        d = json.loads(cache.read_text())
        return {k: np.array(v) for k, v in d.items()}

    def ca(path) -> np.ndarray:  # (models, residues, 3)
        st = gemmi.read_structure(str(path))
        out = []
        for m in st:
            ch = m[0]
            out.append([[a.pos.x, a.pos.y, a.pos.z] for r in ch for a in r if a.name == "CA"])
        return np.array(out, float)

    def fit(P, Q, idx):  # P onto Q over the rows idx
        pc, qc = P[idx].mean(0), Q[idx].mean(0)
        U, _S, Vt = np.linalg.svd((P[idx] - pc).T @ (Q[idx] - qc))
        R = U @ np.diag([1.0, 1.0, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        return (P - pc) @ R + qc

    def rmsf(X, idx):  # iterative superposition on the mean over idx
        ref = X[0]
        for _ in range(6):
            Y = np.array([fit(x, ref, idx) for x in X])
            ref = Y.mean(0)
        return np.sqrt(((Y - ref) ** 2).sum(2).mean(0))

    core = np.arange(2, 8)  # residues 3-8
    allres = np.arange(10)
    nmr = ca(C.LS / "structures/experimental/1UAO.cif")
    dumps = sorted(REPO.glob("outputs/ablation_5x11_af3/chignolin/iid/checkpoints/step_*/structures/r000_w*.cif"))
    draws = np.array([ca(f)[0] for f in dumps])
    s1, s2 = ca(C.LS / "structures/chignolin_S1.cif")[0], ca(C.LS / "structures/chignolin_S2.cif")[0]
    d = {"resn": np.arange(1, 11), "crystal": rmsf(nmr, allres), "rmsf": rmsf(draws, allres),
         "model": np.linalg.norm(fit(s2, s1, core) - s1, axis=1), "n_draws": np.array([len(draws)]), "n_nmr": np.array([len(nmr)])}
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps({k: v.tolist() for k, v in d.items()}, indent=1))
    return d


def chignolin_panel(ax, pc: dict) -> None:
    """Per-residue chignolin on one logarithmic axis: the C-alpha displacement from state 1 to the frayed state 2
    (ochre), the model's RMSF over its independent draws (blue) and the spread of the 1UAO NMR ensemble (ink)."""
    r = pc["resn"]
    ax.plot(r, pc["model"], color=OCHRE, lw=0.9, zorder=3)
    ax.plot(r, pc["crystal"], color=INK, lw=0.9, zorder=2)
    ax.plot(r, pc["rmsf"], color=BLUE, lw=0.8, zorder=2)
    ax.set_yscale("log")
    ax.set_xlim(1, 10)
    ax.set_ylim(0.04, 80)
    ax.set_xticks([1, 5, 10])
    ax.set_yticks([0.1, 1, 10])
    ax.set_yticklabels(["0.1", "1", "10"])
    tidy(ax, "residue", "Cα (Å)")
    xs = ax.transAxes
    ax.text(0.03, 0.90, "state 1 → 2", transform=xs, ha="left", va="top", fontsize=FS["legend"], color=OCHRE)
    ax.text(0.97, 0.90, "1UAO spread", transform=xs, ha="right", va="top", fontsize=FS["legend"], color=INK)
    ax.text(0.97, 0.05, "model RMSF", transform=xs, ha="right", va="bottom", fontsize=FS["legend"], color=BLUE)


def fig_single_funnel(out: Path | None = None) -> Path:
    """Chignolin and Src in compact rows, each with its experimental comparison inside the row: the experimental
    structure drawn into state 1 (chignolin) or as the structure itself (Src), and the per-residue comparison under
    the energetics (chignolin) or beside the structure (Src)."""
    from scripts.progress_report import experiment_figure as E

    C.set_layout("compact")
    C.MARGINAL_POOLED = True  # the pooled marginal as a line over the band of the methods, as the paper read it
    try:
        h1, h2 = C.row_height("chignolin"), C.row_height("kinase")
        H = h1 + h2
        fig = begin(H)
        pc = chignolin_per_residue()
        C.draw_row(fig, "chignolin", y0=h2, title="A", extra_panel=lambda ax: chignolin_panel(ax, pc))
        sx, sy = C.load("kinase")["marks"]["S1"]["xy"]  # the CVs of state 1: RMSD to 2SRC and to 1Y57
        C.draw_row(fig, "kinase", y0=0.0, title="B", single_stem="xtal_kinase", p_w=1.15, single_cell_w=0.95,
                   single_note=f"1 vs 2SRC (slate) {sx:.1f} \u00c5; 1Y57 (dark) {sy:.1f} \u00c5",
                   single_panel=lambda ax: per_residue(ax, E.profile("kinase", None), crystal_label="2SRC \u2192 1Y57",
                                                       rmsf_text="model RMSF", xl="residue (c-Src numbering)",
                                                       rmsf_frac=0.45, label_top=0.66))
        return save(fig, "single_funnel", out)
    finally:
        C.set_layout("default")
        C.MARGINAL_POOLED = False


#: Row height (in) of chignolin in Figure 4: its four structures keep their two-row grid, drawn at the thumbnail size
#: of the three-structure rows; the right column holds the profile and the energetics, as in the other rows.
CASES_CHIGNOLIN_H = 1.8


def fig_cases(out: Path | None = None) -> Path:
    """The four case studies in one figure (5 Nov 2026, seven main figures): the single-funnel rows of chignolin (A) and
    Src (B) over the double-well rows of MAP2K1-FZC (C) and ligand-free p38alpha (D), each drawn exactly as in
    ``fig_single_funnel`` and ``fig_double_well``."""
    from scripts.progress_report import experiment_figure as E

    C.set_layout("compact")
    try:
        hk, hm, hp = (C.row_height(t) for t in ("kinase", "mek1", "p38_apo"))
        hc = CASES_CHIGNOLIN_H  # the two-row grid of chignolin, shorter than the layout's 2.1 in (8 Nov 2026)
        H = hc + hk + hm + hp
        fig = begin(H)
        C.MARGINAL_POOLED = True  # the pooled marginal as a line over the band of the methods, as the paper read it
        # tag "_mis": the pooled analysis plus the reference mark m at the misfolded hairpin of MD simulations, which the
        # model generates but which is not a state of its pooled surface (10 Nov 2026; chignolin_state2_20261110)
        C.draw_row(fig, "chignolin", tag="_mis", y0=hk + hm + hp, title="A", h=hc)  # no per-residue panel (user, 8 Nov 2026)
        sx, sy = C.load("kinase")["marks"]["S1"]["xy"]
        C.draw_row(fig, "kinase", y0=hm + hp, title="B", single_stem="xtal_kinase", p_w=1.15, single_cell_w=0.95,
                   single_note=f"1 vs 2SRC (slate) {sx:.1f} \u00c5; 1Y57 (dark) {sy:.1f} \u00c5",
                   single_panel=lambda ax: per_residue(ax, E.profile("kinase", None), crystal_label="2SRC \u2192 1Y57",
                                                       rmsf_text="model RMSF", xl="residue (c-Src numbering)",
                                                       rmsf_frac=0.45, label_top=0.66))
        C.MARGINAL_POOLED = False
        C.draw_row(fig, "mek1", y0=hp, title="C")
        C.draw_row(fig, "p38_apo", y0=0.0, title="D")
        return save(fig, "cases", out)
    finally:
        C.set_layout("default")
        C.MARGINAL_POOLED = False


FIGURES = {"eftu": fig_eftu, "chignolin_src": fig_chignolin_src, "mek1": fig_mek1, "p38": fig_p38,
           "double_well": fig_double_well, "single_funnel": fig_single_funnel, "cases": fig_cases}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("which", nargs="+", help="figure names or 'all'")
    ap.add_argument("--out", type=Path, default=None, help="also write the PDFs here (the paper's figures folder)")
    a = ap.parse_args()
    for name in (FIGURES if "all" in a.which else a.which):
        print("wrote", FIGURES[name](a.out), flush=True)


if __name__ == "__main__":
    main()

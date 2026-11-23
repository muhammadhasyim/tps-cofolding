#!/usr/bin/env python
"""The equilibrium measurements as a single-column figure, and the ladder temperature as its own figure (15 Nov 2026).

User, 15 Nov 2026: the equilibrium statistics are discussed inside the case studies instead of in a section of their
own, and "all of the temperature measurements and 'penalty of the state' stuff can be added as ... a single-column
figure". So the full-width figure of ``equilibrium_figure.py`` (A ladder, B AMARO, C ledger) is split:

    fig_equilibrium_column.pdf    one column (3.25 in): (A) AMARO temperature of each cell against the training range of
                                  the potential (``equilibrium_amaro``), (B) the state ledger (``equilibrium_ledger``)
    fig_ladder_temperature.pdf    Supplemental Material: noise-shell temperature along the tilt ladders against the
                                  harmonic theory (``equilibrium_ladder``), the former panel A

Since 22 Nov 2026 the Supplementary Information is set in one column with a text width of 6.5 in, and the user
asked for stacked panels side by side and for the main-text conventions ("make labels as legible as possible and
lines are not super thin"). ``fig_equilibrium_column.pdf`` is therefore drawn 6.5 in wide by default (``--layout
wide``): A beside B, text at 9-10.4 pt and lines 1.4 times heavier. The two panels are still drawn by the shared
modules; their size table is raised for the call and put back, and their lines are restyled afterwards, so neither
module changes. ``--layout column`` draws the former one-column figure.

    source /scratch/mh7373/texlive/env.sh
    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.equilibrium_column_figure --out <dir> [--layout wide|column]
"""
from __future__ import annotations

import argparse
from pathlib import Path

COL_W = 3.25  # in, one column of the paper (text width 6.75 in, column separation 0.25 in)


def _begin(width: float, height: float):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.paper import case_figure_draw as C

    C.style(plt)
    fig = plt.figure(figsize=(width, height))
    return fig, (lambda x, y, w, h: fig.add_axes([x / width, y / height, w / width, h / height]))


def _letter(fig, width: float, height: float, y_top: float, text: str) -> None:
    from scripts.paper import case_figure_draw as C
    from scripts.paper.cell_figures import FS

    fig.text(0.02 / width, 1 - y_top / height, text, fontproperties=C.bold(FS["title"]), ha="left", va="top")


def _save(fig, out: Path, name: str) -> Path:
    import matplotlib.pyplot as plt

    out.mkdir(parents=True, exist_ok=True)
    path = out / name
    fig.savefig(path, dpi=300)
    fig.savefig(path.with_suffix(".png"), dpi=220)
    plt.close(fig)
    return path


SI_W = 6.5  # in, the text width of the one-column Supplementary Information
#: printed sizes (pt) of the wide layout, as keys of the shared size table; notes inside the panels print 0.5-0.8 pt
#: under the legend size, so 9.0-9.3 pt
WIDE_FS = {"tick": 9.6, "label": 10.4, "legend": 9.8, "title": 11.0}
#: how much heavier the lines and markers of the wide layout are than those the shared modules draw (their sizes were
#: chosen for 7 pt text), and the least widths (pt) of a line and of a guide line
WIDE_K, WIDE_LINE, WIDE_GUIDE = 1.4, 1.3, 0.9
#: inches of the wide layout: label margin and axes width of A and of B, right margin; legend band, axes height, and
#: the band of the ticks and the axis label
WIDE_GEO = {"left_a": 0.84, "w_a": 1.74, "left_b": 0.98, "w_b": 2.82, "right": 0.12, "top": 0.48, "h": 1.72, "bottom": 0.52}


def _heavier(ax) -> None:
    """The lines, markers, arrows and frame of a panel a shared module drew, at the weight of the wide layout."""
    for ln in ax.lines:
        lw = ln.get_linewidth()
        if lw:
            ln.set_linewidth(max(lw * WIDE_K, WIDE_GUIDE if lw < 0.7 else WIDE_LINE))
        ln.set_markersize(ln.get_markersize() * 1.5)
        ln.set_markeredgewidth(max(ln.get_markeredgewidth() * WIDE_K, 1.2) if ln.get_markerfacecolor() == "white" else ln.get_markeredgewidth())
    for t in ax.texts:
        if getattr(t, "arrow_patch", None) is not None:
            t.arrow_patch.set_linewidth(1.3)
            t.arrow_patch.set_mutation_scale(9.0)
    for sp in ax.spines.values():
        sp.set_linewidth(0.7)
    ax.tick_params(width=0.7, length=3.2, pad=2.5)


def _fig_wide(out: Path) -> Path:
    """A (AMARO temperature) beside B (state ledger) on a canvas of 6.5 in."""
    from matplotlib.lines import Line2D

    from scripts.paper import case_figure_draw as C
    from scripts.paper import equilibrium_amaro, equilibrium_ledger

    g = WIDE_GEO
    assert abs(g["left_a"] + g["w_a"] + g["left_b"] + g["w_b"] + g["right"] - SI_W) < 1e-6
    H = g["top"] + g["h"] + g["bottom"]
    fig, ax = _begin(SI_W, H)
    saved = dict(C.FS)
    C.FS.update(WIDE_FS)  # cell_figures.FS is this dict: both shared modules read their sizes from it at draw time
    try:
        xb = g["left_a"] + g["w_a"]
        for x_letter, text in ((0.02, "A"), (xb + 0.10, "B")):
            fig.text(x_letter / SI_W, 1 - 0.04 / H, text, fontproperties=C.bold(WIDE_FS["title"]), ha="left", va="top")
        a = ax(g["left_a"], g["bottom"], g["w_a"], g["h"])
        equilibrium_amaro.draw(a)
        b = ax(xb + g["left_b"], g["bottom"], g["w_b"], g["h"])
        equilibrium_ledger.draw(b)
        for p in (a, b):
            _heavier(p)
            p.xaxis.labelpad = 3
        # At this text size the note centred on the EF-Tu diamond touches "observed state" to its left: it starts
        # 1.3 units left of the diamond instead, which leaves a gap and keeps the note over its mark.
        for t in b.texts:
            if t.get_text() == "closed switch" and t.get_ha() == "center":
                t.set_ha("left")
                t.set_x(t.get_position()[0] - 1.3)
        # the keys again, with the heavier markers; B's key in two rows, since one row is wider than its panel
        kw = dict(fontsize=WIDE_FS["legend"], frameon=False, handletextpad=0.2, columnspacing=0.9, borderaxespad=0.0,
                  labelspacing=0.2, loc="lower right")
        a.legend(bbox_to_anchor=(1.02, 1.02), ncol=2, **kw)
        old = b.get_legend()
        hs = [Line2D([], [], marker=h.get_marker(), color=h.get_color(), mfc=h.get_markerfacecolor(), mec=h.get_markeredgecolor(),
                     mew=1.2 if h.get_markerfacecolor() == "white" else h.get_markeredgewidth(), ls="",
                     ms=h.get_markersize() * 1.5, label=t.get_text().replace("chance", "probability")) for h, t in zip(old.legend_handles, old.get_texts())]
        old.remove()
        b.legend(handles=hs, bbox_to_anchor=(1.01, 1.02), ncol=2, **kw)
    finally:
        C.FS.clear()
        C.FS.update(saved)
    return _save(fig, out, "fig_equilibrium_column.pdf")


def fig_column(out: Path, layout: str = "wide") -> Path:
    from scripts.paper import equilibrium_amaro, equilibrium_ledger

    if layout == "wide":
        return _fig_wide(out)
    H = 3.42
    fig, ax = _begin(COL_W, H)
    _letter(fig, COL_W, H, 0.04, "A")
    equilibrium_amaro.draw(ax(0.86, 2.18, 2.26, 1.02))
    _letter(fig, COL_W, H, 1.62, "B")
    equilibrium_ledger.draw(ax(0.86, 0.40, 2.26, 1.22))
    return _save(fig, out, "fig_equilibrium_column.pdf")


def fig_ladder(out: Path) -> Path:
    from scripts.paper import equilibrium_ladder
    from scripts.paper.cell_figures import FS

    H = 2.25
    fig, ax = _begin(COL_W, H)
    a = ax(0.58, 0.42, 2.52, 1.60)
    print(equilibrium_ladder.draw(a))
    a.set_ylim(0.98, 1.25)
    a.set_yticks([1.00, 1.05, 1.10, 1.15, 1.20])
    a.legend(loc="upper left", bbox_to_anchor=(0.02, 1.08), fontsize=FS["legend"] - 0.3, frameon=False, handletextpad=0.3,
             handlelength=1.25, borderaxespad=0.0, labelspacing=0.16)
    return _save(fig, out, "fig_ladder_temperature.pdf")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True, help="where the figures are written")
    ap.add_argument("--layout", choices=("wide", "column"), default="wide",
                    help="fig_equilibrium_column: wide = 6.5 in, A beside B (one-column SI); column = 3.25 in, A over B")
    ap.add_argument("--no-ladder", action="store_true", help="skip fig_ladder_temperature.pdf")
    a = ap.parse_args()
    print(fig_column(a.out, a.layout))
    if not a.no_ladder:
        print(fig_ladder(a.out))

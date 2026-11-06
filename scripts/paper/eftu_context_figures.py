#!/usr/bin/env python
"""Main-text EF-Tu context figures (3 Nov 2026): one row per molecular input on the plane that resolves its states, in
the compact row style of Figures 4-6 (``case_figure_draw.draw_row``), from the 1 Nov analysis directory
(``eftu_biochemical_figure.DEFAULT_EXPANDED_DIR``). The domain-swing rows of every input, the apo projections and the
full-assembly AMBER panels stay in the supplement (one float per plane).

* ``fig_cell_eftu_gtp.pdf`` (the GTP branch): (A) the ensembles of the five inputs summarised by the domain-I and
  switch-I RMSD to compact 1EXM of their independent draws (median, 10-90 % range; ticks, the biased methods'
  medians); (B) GppNHp.Mg2+ on the switch-I plane; (C) the ternary complex on the domain-I versus tRNA plane.
* ``fig_cell_eftu_gdp.pdf`` (the GDP branch): (A) GDP.Mg2+ on the domain-I versus switch-I plane; (B) the aurodox
  complex on the aurodox pose plane.

    PYTHONPATH=src:. python -m scripts.paper.eftu_context_figures --out <paper>/figures
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
PAPER = REPO / "outputs/analysis/fig1_realdata/paper"
CONTEXT_JSON = PAPER / "reproduce/eftu_context_20261030.json"

#: Rows of each figure: the plane and the marks whose structures are drawn (None: every rendered one). Flat-land
#: intermediates and the trivial saddle between the two GDP hairpin basins (-ln p 1.3) are left to the supplement.
GTP_ROWS = [("gnp-switch", ["S1", "S2", "T2-3-0", "S3"]), ("ternary-trna", None)]
GDP_ROWS = [("gdp-couple", ["S3", "S1", "S2", "T2-4-0", "S4"]),
            ("aurodox-antibiotic", ["S2", "S3", "S1", "S6", "S7", "S9"])]
HEAD = {"gnp-switch": r"EF-Tu$\cdot$GppNHp$\cdot$Mg$^{2+}$ on the switch-I plane",
        "ternary-trna": r"EF-Tu$\cdot$GppNHp$\cdot$Mg$^{2+}\cdot$Phe-tRNA on the domain-I versus tRNA plane",
        "gdp-couple": r"EF-Tu$\cdot$GDP$\cdot$Mg$^{2+}$ on the domain-I versus switch-I plane",
        "aurodox-antibiotic": r"EF-Tu$\cdot$GDP$\cdot$Mg$^{2+}\cdot$aurodox on the aurodox pose plane"}
SUMMARY_H = 1.22
HEAD_H = 0.17  # the band above each row that carries its letter and heading
INPUTS = [("eftu_apo", "protein only"), ("eftu_gnp", r"GppNHp$\cdot$Mg$^{2+}$"), ("eftu_ternary", "+ Phe-tRNA"),
          ("eftu_gdp", r"GDP$\cdot$Mg$^{2+}$"), ("eftu_aurodox", r"GDP$\cdot$Mg$^{2+}\cdot$aurodox")]


def setup():
    """Point every case-study module at the 1 Nov analysis directory and install the EF-Tu adapters."""
    from scripts.paper import eftu_biochemical_figure as B
    from scripts.paper import eftu_complexes as E
    from scripts.paper.energy_zero import zeroed_kcal

    E.point_out(out_dir=B.DEFAULT_EXPANDED_DIR)
    draw = E.setup_draw()
    orig_energetics = draw.energetics_along

    def _zeroed_energetics_along(t: str, D: dict, path: dict):
        ener = orig_energetics(t, D, path)
        if ener is not None and "F" in path:
            med, q1, q3, _ = zeroed_kcal(path["F"], ener["med"], ener["q1"], ener["q3"], from_kj=False)
            ener = {**ener, "med": med, "q1": q1, "q3": q3}
        return ener

    draw.energetics_along = _zeroed_energetics_along
    draw.set_layout("compact")
    return draw


def context_summary(fig, H: float, y0: float, *, axes_geom=None, xlabels=None, legend: bool = True, fs=None) -> None:
    """Panel A of the GTP figure: domain-I and switch-I RMSD to 1EXM of the independent draws of the five inputs.

    ``axes_geom`` (two (x, width) pairs in inches), ``xlabels``, ``legend`` and ``fs`` (tick/label sizes) let the
    one-row Figure 5 variant fit the same summary into a narrow block; the defaults are the original page-wide layout."""
    from scripts.paper import cell_figures as CF
    from scripts.paper import case_figure_draw as C

    d = json.loads(CONTEXT_JSON.read_text())
    panels = [("dom_1exm", r"domain I C$\alpha$ RMSD to 1EXM (Å)", 6.4), ("sw1_1exm", r"switch I C$\alpha$ RMSD to 1EXM (Å)", 12.4)]
    if xlabels:
        panels = [(cv, xl, xmax) for (cv, _, xmax), xl in zip(panels, xlabels)]
    geom = axes_geom or [(1.62, 2.0), (4.34, 2.0)]
    for j, (cv, xl, xmax) in enumerate(panels):
        ax = CF.axin(fig, H, geom[j][0], y0 + 0.34, geom[j][1], 0.72)
        for i, (t, _name) in enumerate(INPUTS):
            q10, q50, q90 = d["iid_local"][t]["all_cv_quantiles"][cv]
            y = len(INPUTS) - 1 - i
            ax.plot([q10, q90], [y, y], color=C.INK, lw=0.9, solid_capstyle="butt", zorder=2)
            ax.plot(q50, y, "o", ms=3.4, color=C.INK, zorder=4)
            if cv == "dom_1exm":
                for m, c in d["cells"][t].items():
                    if m != "iid":
                        ax.plot(c["domain_compact_rmsd_A_q10_q50_q90"][1], y, "|", ms=6, color=CF.OCHRE, mew=1.0, zorder=3)
        ax.set_yticks(range(len(INPUTS)))
        ax.set_yticklabels([n for _, n in INPUTS][::-1] if j == 0 else [])
        ax.set_xlim(0, xmax)
        ax.set_ylim(-0.6, len(INPUTS) - 0.4)
        ax.axvline(1.0, color=CF.GREY, lw=0.5, ls=":", zorder=1)
        CF.tidy(ax, xl)
        ax.tick_params(axis="y", length=0)
        if fs:
            ax.tick_params(labelsize=fs)
            ax.xaxis.label.set_fontsize(fs)
    if legend:
        fig.text(0.98, (y0 + SUMMARY_H - 0.05) / H, "dot and line: independent median and 10–90% range;  ticks: biased-method medians",
                 fontsize=C.FS["legend"], ha="right", va="top", color=C.INK)


def _rows_figure(rows, name: str, out: Path | None, summary: bool) -> Path:
    from scripts.paper import cell_figures as CF
    from scripts.paper import case_figure_draw as C

    hs = [C.ROW_H[2 if len(keys or [r["key"] for r in json.loads((C.LS / f"{t}_insets.json").read_text())]) > C.ONE_ROW_MAX
                   else 1] for t, keys in rows]
    H = (SUMMARY_H if summary else 0.0) + sum(hs) + HEAD_H * len(rows)
    fig = CF.begin(H)
    y = H
    letters = iter("ABCDEF")

    def heading(y_top: float, text: str) -> None:  # letter and heading in the band whose top is y_top inches from the bottom
        L = next(letters)
        fig.text(0.02 / CF.W, (y_top - 0.03) / H, L, fontproperties=C.bold(C.FS["title"]), ha="left", va="top")
        fig.text(0.30 / CF.W, (y_top - 0.045) / H, text, fontsize=C.FS["title"] - 1, ha="left", va="top")

    if summary:
        y -= SUMMARY_H
        heading(H, "Independent ensembles of the five inputs")
        context_summary(fig, H, y)
    for (t, keys), h in zip(rows, hs):
        y -= HEAD_H + h
        heading(y + h + HEAD_H, HEAD[t])
        C.draw_row(fig, t, y0=y, title=None, only_keys=keys)
    return CF.save(fig, name, out)


def fig_gtp(out: Path | None = None) -> Path:
    return _rows_figure(GTP_ROWS, "eftu_gtp", out, summary=True)


def fig_gdp(out: Path | None = None) -> Path:
    return _rows_figure(GDP_ROWS, "eftu_gdp", out, summary=False)


def fig_contexts(out: Path | None = None) -> Path:
    """The four liganded inputs on one page (``fig_cell_eftu_contexts.pdf``, 5 Nov 2026): the GTP rows over the GDP rows,
    A-D, without the ensemble summary (panel E of ``fig_cell_eftu.pdf``)."""
    return _rows_figure(GTP_ROWS + GDP_ROWS, "eftu_contexts", out, summary=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="also copy the PDFs here (the paper's figures directory)")
    ap.add_argument("--list", action="store_true", help="print the marks of every row and exit")
    ap.add_argument("--contexts-only", action="store_true", help="write only fig_cell_eftu_contexts.pdf")
    a = ap.parse_args()
    draw = setup()
    from scripts.paper import case_figure_draw as C

    if a.list:
        for t, keys in GTP_ROWS + GDP_ROWS:
            D = C.load(t)
            print("==", t, "| cv", D["doc"]["cv_x"], D["doc"]["cv_y"])
            for k in D["route"]["order"]:
                if k in D["marks"]:
                    kind, g, val = C.mark_info(D, k)
                    print(f"   {k:8s} {kind:6s} glyph={g:3s} {val:40s} drawn={'y' if keys is None or k in keys else 'n'}")
        return
    try:
        if not a.contexts_only:
            print(fig_gtp(a.out))
            print(fig_gdp(a.out))
        print(fig_contexts(a.out))
    finally:
        C.set_layout("default")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Equilibrium penalty panel: model alternative-state penalty (-ln p relative to the crystal-like state, in k_B T)
against experimentally derived or conditional equilibrium penalties across all population comparisons in the paper.
"""
from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from scripts.paper import case_figure_draw as C
from scripts.paper.cell_figures import BLUE, FS, GREY, INK, OCHRE, PURPLE, begin, tidy
from scripts.paper.fig1_realdata import THERMO
SCRATCH_DIR = Path(
    "/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/"
    "5eff30a5-8e78-4279-a746-18c2060de944/scratchpad/agy_pen"
)

#: Short y-axis labels paired with ``fig1_realdata.THERMO`` (same order and values as ``cell_figures.populations``).
ROW_SPEC = [
    ("chignolin unfolding", "chignolin", "CD two-state fit, 300 K (Kuhrova et al. 2012)"),
    ("Src SH3–SH2 release (SAXS)", "Src SH3–SH2", "Hck SAXS (Yang et al. 2010, 10 °C; Huang et al. 2020)"),
    ("Src SH3 release (binding cycle)", "Src SH3", "VSL12 activation cycle, 25 °C (Moroco et al. 2014)"),
    ("p38α DFG flip", "p38α DFG", "DFG-out association rate ratio >30 (Sullivan et al. 2005)"),
    ("EF-Tu·GDP open form", "EF-Tu·GDP open", "smFRET population at the open-form distance (Johansen et al. 2018)"),
]


def _ensure_cmu_fonts() -> None:
    from matplotlib import font_manager

    cmu_dir = Path.home() / ".local/share/fonts/cmu"
    if cmu_dir.is_dir():
        for font_path in sorted(cmu_dir.glob("cmun*.otf")):
            font_manager.fontManager.addfont(str(font_path))


def load_rows() -> list[dict]:
    """Return the population penalty comparisons verified against ``fig1_realdata.THERMO``."""
    thermo = list(THERMO)
    if len(thermo) != len(ROW_SPEC):
        raise AssertionError(f"Expected {len(ROW_SPEC)} comparisons in THERMO, found {len(thermo)}")
    rows: list[dict] = []
    for (label, meas, model, bound), (exp_label, short_name, source_note) in zip(thermo, ROW_SPEC):
        if label != exp_label:
            raise AssertionError(f"THERMO label mismatch: {label!r} != {exp_label!r}")
        lo, hi = (float(meas[0]), float(meas[1])) if isinstance(meas, tuple) else (float(meas), float(meas))
        rows.append(
            {
                "label": label,
                "name": short_name,
                "experiment_kbt": hi,
                "experiment_range_kbt": [lo, hi],
                "model_kbt": float(model),
                "gap_kbt": float(model) - hi,
                "bound": bound,
                "source_note": source_note,
            }
        )
    return rows


def draw(ax) -> list[dict]:
    """Draw the horizontal dumbbell plot of alternative-state penalties (k_B T) into ``ax``."""
    import matplotlib.pyplot as plt

    _ensure_cmu_fonts()
    C.style(plt)

    rows = load_rows()
    arrow_dx = 1.05

    # Zero-penalty reference line (equal population of alternative and crystal-like state)
    ax.axvline(0.0, color=GREY, lw=0.6, ls=(0, (2, 2)), zorder=0)

    for i, r in enumerate(rows):
        meas = r["experiment_kbt"]
        lo, hi = r["experiment_range_kbt"]
        model = r["model_kbt"]
        bound = r["bound"]

        line_x0 = meas + arrow_dx if bound == "lower" else meas
        ax.plot([line_x0, model], [i, i], color=GREY, lw=1.0, solid_capstyle="round", zorder=1)
        if hi > lo:  # two measurements: a bar between them
            ax.plot([lo, hi], [i, i], color=BLUE, lw=1.6, solid_capstyle="round", zorder=2)
            ax.plot(lo, i, "o", color=BLUE, ms=4.2, zorder=3)
        ax.plot(meas, i, "o", color=BLUE, ms=4.2, zorder=3)
        ax.plot(model, i, "s", color=OCHRE, ms=4.2, zorder=3)

        if bound:
            sgn = 1.0 if bound == "lower" else -1.0
            ax.annotate(
                "",
                xy=(meas + sgn * arrow_dx, i),
                xytext=(meas, i),
                arrowprops={
                    "arrowstyle": "-|>",
                    "lw": 0.75,
                    "color": BLUE,
                    "mutation_scale": 6.5,
                    "shrinkA": 2.2,
                    "shrinkB": 0.0,
                },
                zorder=4,
            )

    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r["name"] for r in rows], fontsize=FS["tick"])
    ax.set_ylim(len(rows) - 0.42, -0.62)
    ax.set_xlim(-0.6, 13.2)
    ax.set_xticks([0, 4, 8, 12])
    tidy(ax)
    ax.set_xlabel("penalty of the alternative state ($k_B T$)", fontsize=FS["label"], labelpad=1.5, loc="right")

    ax.plot([], [], "o", color=BLUE, ms=4.2, label="experiment")
    ax.plot([], [], "s", color=OCHRE, ms=4.2, label="model")
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1.02, 0.99),
        ncol=2,
        fontsize=FS["legend"],
        frameon=False,
        handletextpad=0.15,
        columnspacing=0.6,
        borderaxespad=0.0,
    )
    return rows


if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    SCRATCH_DIR.mkdir(parents=True, exist_ok=True)
    _ensure_cmu_fonts()
    C.style(plt)

    # Standalone 2.3 x 1.6 in preview
    fig, ax = plt.subplots(figsize=(2.3, 1.6))
    fig.subplots_adjust(left=0.33, right=0.97, bottom=0.24, top=0.86)
    drawn = draw(ax)
    pdf_path = SCRATCH_DIR / "equilibrium_penalties_preview.pdf"
    png_path = SCRATCH_DIR / "equilibrium_penalties_preview.png"
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=200)
    plt.close(fig)

    # 3-panel row context preview (6.75 x 1.6 in)
    fig_row = begin(1.6)
    ax_c = fig_row.add_axes([5.15 / 6.75, 0.38 / 1.6, 1.52 / 6.75, 0.98 / 1.6])
    draw(ax_c)
    row_pdf = SCRATCH_DIR / "equilibrium_penalties_row_preview.pdf"
    fig_row.savefig(row_pdf, dpi=300)
    plt.close(fig_row)

    for r in drawn:
        b_str = f" ({r['bound']} bound)" if r["bound"] else ""
        print(
            f"{r['name']:12s}: experiment = {r['experiment_kbt']:5.2f} k_BT{b_str}, "
            f"model = {r['model_kbt']:5.1f} k_BT, gap = {r['gap_kbt']:+5.2f} k_BT"
        )
    print(f"Saved preview to {pdf_path}")

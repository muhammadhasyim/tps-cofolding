#!/usr/bin/env python
"""Parts of the one-page EF-Tu figure (Figure 6 since 5 Nov 2026; Cell Systems allows seven main figures, so the
GTP- and GDP-branch figures folded into it): the five-input ensemble summary (panel E, ``eftu_ensembles.pdf``) and one
landscape-only row per liganded input on the plane that resolves its states (panels F-I, ``eftu_plane_<key>.pdf``,
cropped to the landscape by the paper's stacker with the box recorded in ``eftu_onepage.json``). The structure
galleries and string profiles of those planes stay in the supplement (``fig_cell_eftu_gtp.pdf``,
``fig_cell_eftu_gdp.pdf`` from ``eftu_context_figures``). The paper's ``scripts/cell_systems/onepage_eftu.py``
stacks these parts under the translation cycle and the nucleotide-free panels.

    PYTHONPATH=src:. python -m scripts.paper.eftu_onepage --out <paper>/figures/source
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts.paper import eftu_context_figures as X

#: Panels F-I: key, analysis target, heading (short: the heading band is as wide as the cropped landscape).
PLANES = [("gnp", "gnp-switch", r"GppNHp$\cdot$Mg$^{2+}$"),  # the plane is named by the axes and the caption
          ("ternary", "ternary-trna", "ternary complex"),
          ("gdp", "gdp-couple", r"GDP$\cdot$Mg$^{2+}$"),
          ("aurodox", "aurodox-antibiotic", r"GDP$\cdot$Mg$^{2+}\cdot$aurodox")]
#: Two-line axis labels: the cropped landscape is then no wider than its axes and y label, and four fit the page.
AXIS_LABELS = {"gnp": ("switch I RMSD\nto 1TUI (\u00c5)", "switch I RMSD\nto 1EXM (\u00c5)"),
               "ternary": ("domain I RMSD\nto 1EXM (\u00c5)", "tRNA P RMSD\nto 1TTT (\u00c5)"),
               "gdp": ("domain I RMSD\nto 1EXM (\u00c5)", "switch I RMSD\nto 1EXM (\u00c5)"),
               "aurodox": ("pocket RMSD\nto holo (\u00c5)", "aurodox RMSD\nto 1HA3 pose (\u00c5)")}
CROP_PAD = 0.11  # in, right of the landscape axes (the last tick label's overhang)


def _heading(fig, H: float, y_top: float, text: str) -> None:
    """The heading of a row in its band (the panel letter is typeset by the paper's stacker at the left)."""
    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    fig.text(0.30 / CF.W, (y_top - 0.045) / H, text, fontsize=C.FS["title"] - 1, ha="left", va="top")


def fig_ensembles(out: Path | None) -> Path:
    """Panel E: the domain-I and switch-I RMSD summary of the five inputs' independent draws (Figure 7A until 5 Nov)."""
    from scripts.paper import cell_figures as CF

    H = X.SUMMARY_H
    fig = CF.begin(H)
    _heading(fig, H, H, "Independent ensembles of the five inputs")
    X.context_summary(fig, H, 0.0)
    return CF.save(fig, "eftu_ensembles", out)


def fig_planes(out: Path | None) -> dict:
    """Panels F-I: one row per liganded input with its landscape only (states, saddles, strings; no structure gallery);
    returns the crop box (points from the top-left) of each row's landscape with its labels."""
    from scripts.paper import case_figure_draw as C
    from scripts.paper import cell_figures as CF

    meta = {}
    for key, t, head in PLANES:
        H = X.HEAD_H + C.ROW_H[1]
        fig = CF.begin(H)
        _heading(fig, H, H, head)
        n_axes = len(fig.axes)
        C.draw_row(fig, t, y0=0.0, title=None, only_keys=[])
        land = fig.axes[n_axes]  # the landscape axes: the first one draw_row adds
        xl, yl = AXIS_LABELS[key]
        land.set_xlabel(xl, fontsize=C.FS["label"], labelpad=1.5, linespacing=1.0)
        land.set_ylabel(yl, fontsize=C.FS["label"], labelpad=1.5, linespacing=1.0)
        fig.canvas.draw()
        r = fig.canvas.get_renderer()
        right = land.get_window_extent(r).x1 / fig.dpi  # the two-line labels are no wider than the axes
        path = CF.save(fig, f"eftu_plane_{key}", out)
        meta[key] = {"pdf": path.name, "target": t, "heading": head, "size_in": [CF.W, H],
                     "crop_pt": [0.0, 0.0, 72.0 * (right + CROP_PAD), 72.0 * H]}
        print(f"  {key}: landscape crop {right + CROP_PAD:.2f} in wide of {CF.W} in", flush=True)
    return meta


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=None, help="also copy the PDFs here (the paper's figures/source)")
    a = ap.parse_args()
    X.setup()
    ens = fig_ensembles(a.out)
    meta = {"ensembles": {"pdf": ens.name, "size_in": [6.75, X.SUMMARY_H]}, "planes": fig_planes(a.out)}
    for d in ([a.out] if a.out else []) + [ens.parent]:
        (d / "eftu_onepage.json").write_text(json.dumps(meta, indent=1) + "\n")
    print(ens)


if __name__ == "__main__":
    main()

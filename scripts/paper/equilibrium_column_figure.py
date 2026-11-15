#!/usr/bin/env python
"""The equilibrium measurements as a single-column figure, and the ladder temperature as its own figure (15 Nov 2026).

User, 15 Nov 2026: the equilibrium statistics are discussed inside the case studies instead of in a section of their
own, and "all of the temperature measurements and 'penalty of the state' stuff can be added as ... a single-column
figure". So the full-width figure of ``equilibrium_figure.py`` (A ladder, B AMARO, C ledger) is split:

    fig_equilibrium_column.pdf    one column (3.25 in): (A) AMARO temperature of each cell against the training range of
                                  the potential (``equilibrium_amaro``), (B) the state ledger (``equilibrium_ledger``)
    fig_ladder_temperature.pdf    Supplemental Material: noise-shell temperature along the tilt ladders against the
                                  harmonic theory (``equilibrium_ladder``), the former panel A

    source /scratch/mh7373/texlive/env.sh
    PYTHONPATH=src:. .pixi/envs/default/bin/python -m scripts.paper.equilibrium_column_figure --out <paper>/figures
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


def fig_column(out: Path) -> Path:
    from scripts.paper import equilibrium_amaro, equilibrium_ledger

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
    ap.add_argument("--out", type=Path, required=True, help="the paper's figures directory")
    a = ap.parse_args()
    print(fig_column(a.out))
    print(fig_ladder(a.out))

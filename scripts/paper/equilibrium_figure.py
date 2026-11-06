#!/usr/bin/env python
"""Figure of the 'Equilibrium statistics' section (Figure 7A-C): (A) noise-shell temperature along the tilt ladders of
all 19 composite cells against the target and the harmonic theory (``equilibrium_ladder``; until 6 Nov 2026 the pilot
mode temperatures, ``cell_figures.mode_heating``, now only in the appendix's fig:tempering), (B) AMARO readings of the
base replica and hottest band against the potential's training range (``equilibrium_amaro``), (C) model against
the state ledger of the measured equilibria (``equilibrium_ledger``; until 6 Nov 2026 the penalty chart
``equilibrium_penalties``).

    python -m scripts.paper.equilibrium_figure --out <paper>/figures
"""
from __future__ import annotations

import argparse
from pathlib import Path

from scripts.paper import equilibrium_amaro, equilibrium_ladder, equilibrium_ledger
from scripts.paper.cell_figures import FS, axin, begin, letter, save

H = 1.95


def fig_equilibrium(out: Path | None = None) -> Path:
    fig = begin(H)
    letter(fig, H, 0.02, 0.05, "A")
    print(equilibrium_ladder.draw(axin(fig, H, 0.50, 0.42, 1.28, 1.35)))
    letter(fig, H, 1.84, 0.05, "B")
    equilibrium_amaro.draw(axin(fig, H, 2.46, 0.42, 1.06, 1.35))
    letter(fig, H, 3.62, 0.05, "C")
    equilibrium_ledger.draw(axin(fig, H, 4.42, 0.42, 2.28, 1.35))
    return save(fig, "equilibrium", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    print(fig_equilibrium(ap.parse_args().out))

#!/usr/bin/env python
"""Figure 7A (6 Nov 2026): the noise-shell temperature of every replica along the tilt ladder of all composite
campaign cells, against the target of the tilt and the harmonic theory of Algorithm 18 for a soft (10 Å², 3 Å rms)
and a stiff (0.01 Å², 0.1 Å rms) mode. The target curve is the soft-mode prediction (the tilt is designed on it).
Data: the per-replica thermometer of the 20 October matrix freeze (``build/fes_rungs.json`` -> cells -> therm), the
same readings as the supplement's ``fig_temperature.pdf`` and Table S tab:temperature.
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.paper.cell_figures import FS, GREY, INK, OCHRE, PURPLE, tidy

REPO = Path(__file__).resolve().parents[2]
RUNGS = REPO / "outputs/analysis/matrix_freeze_20261020/build/fes_rungs.json"
HIGHLIGHT = ("mek1", "composite_explore", "MAP2K1–FZC")


def ladders() -> list[dict]:
    """One entry per composite cell with a thermometer: shift, target, measured shell and the two theory curves."""
    cells = json.loads(RUNGS.read_text())["cells"]
    out = []
    for t, ms in cells.items():
        for m, r in ms.items():
            th = r.get("therm")
            if not th:
                continue
            out.append({"target": t, "method": m, "n_replicas": len(th),
                        "shift": [x["shift"] for x in th], "goal": [x["target_temperature"] for x in th],
                        "shell": [x["shell_temperature"] for x in th],
                        "soft": [x["theory_soft_mode_temperature"] for x in th],
                        "stiff": [x["theory_stiff_mode_temperature"] for x in th]})
    return out


def draw(ax) -> dict:
    lad = ladders()
    rep = next(L for L in lad if (L["target"], L["method"]) == HIGHLIGHT[:2])
    for L in lad:
        if L is rep:
            continue
        ax.plot(L["shift"], L["shell"], color=GREY, lw=0.55, zorder=2)
    ax.plot([], [], color=GREY, lw=0.55, label=f"measured, {len(lad)} cells")
    ax.plot(rep["shift"], rep["shell"], color=PURPLE, lw=1.0, zorder=4, label=f"measured, {HIGHLIGHT[2]}")
    ax.plot(rep["shift"], rep["soft"], color=INK, lw=0.8, zorder=3, label="target (theory, 3 Å mode)")
    ax.plot(rep["shift"], rep["stiff"], color=OCHRE, lw=0.8, ls=(0, (2, 1.5)), zorder=3, label="theory, 0.1 Å mode")
    ax.axhline(1.0, color=GREY, lw=0.5, zorder=1)
    ax.invert_xaxis()
    ax.set_xlim(0.004, -0.204)
    ax.set_ylim(0.98, 1.21)
    tidy(ax, "score shift $m$ of the replica", "noise-shell $T/T_0$")
    ax.legend(loc="upper left", fontsize=FS["legend"], frameon=False, handletextpad=0.4, handlelength=1.6,
              borderaxespad=0.1, labelspacing=0.2)
    hot = [L["shell"][-1] for L in lad]
    return {"n_cells": len(lad), "hot_shell_range": [min(hot), max(hot)], "hot_target": rep["goal"][-1],
            "hot_soft": rep["soft"][-1], "hot_stiff": rep["stiff"][-1]}

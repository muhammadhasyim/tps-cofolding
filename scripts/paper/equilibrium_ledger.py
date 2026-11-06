#!/usr/bin/env python
"""Figure 7C since 6 Nov 2026: a state ledger instead of a penalty chart. For each state that experiment populates,
three readings on one axis: the measured penalty (blue; a dot, a bar between two measurements, a bound arrow, or a
dot at zero when that state is the observed ground state), the model's independent draws in the region that contains
the state (ochre open square with a lower-bound arrow: -ln of the count fraction bounds the population of any state
inside the region, it is not a free-energy difference), and the model's own resolved rare state on the same input
(purple diamond with its -ln p relative to the dominant state; "no second state" where the landscape is one funnel).

Sources (STAR Methods 'Measured equilibria', Table tab:equilibria):
  chignolin  CD two-state fit 0.21 kT (Kuhrova 2012); 50 of 1,480,000 draws leave the hairpin basin (10.3);
             frayed state 12.1 on the independent estimate (results, case study A)
  Src        Hck SAXS 1.5 (Yang 2010) and 1.1 (Huang 2020); experiment_check/src_clamp.json (>5 Å); one funnel
  p38alpha   rate bound >= 3.4 (Sullivan 2005); experiment_check/p38_dfg.json (Phe169-Lys53 < 12 Å);
             DFG-out basin of the ligand-free DFG OPES MetaD cell, experiment_check/p38_dfg_cell.json
  EF-Tu.GDP  smFRET: the open form is the observed state (Johansen 2018); experiment_check/eftu_gdp_states.json
"""
from __future__ import annotations

import json
from pathlib import Path

from scripts.paper.cell_figures import BLUE, FS, GREY, OCHRE, PURPLE, tidy

REPO = Path(__file__).resolve().parents[2]
CHECK = REPO / "outputs/analysis/experiment_check"
P38_CELL_CUT = "cut_out0.45_in0.45"  # DFG-out: motif RMSD to 1KV2 < 4.5 Å; DFG-in: to 1A9U < 4.5 Å (watershed ~5 Å)
P38_CELL_ESTIMATOR = "unfrozen"  # epoch MBAR (the OPES bias moves after burn-in); 'frozen' is SNIS on the final bias


def _fmt_n(n: int) -> str:
    return f"{n / 1e6:.2f}M" if n >= 1e6 else f"{n / 1e3:.0f}k"


def rows() -> list[dict]:
    src = json.loads((CHECK / "src_clamp.json").read_text())
    p38 = json.loads((CHECK / "p38_dfg.json").read_text())["targets"]["p38_apo"]
    p38c = json.loads((CHECK / "p38_dfg_cell.json").read_text())[P38_CELL_ESTIMATOR]
    gdp = json.loads((CHECK / "eftu_gdp_states.json").read_text())
    s5 = src["displaced"][">5A"]
    return [
        {"name": "chignolin\nunfolded", "experiment": ("dot", 0.21), "region": (10.3, 50, 1_480_000, "leave the hairpin"),
         "own": (12.1, "frayed hairpin")},
        {"name": "Src clamp\nreleased", "experiment": ("bar", 1.1, 1.5),
         "region": (s5["dF_kT"], s5["n"], src["n_structures"], "beyond 5 Å"), "own": (None, "no second state")},
        {"name": "p38α\nDFG-out", "experiment": ("lower", 3.4),
         "region": (p38["dF_kT"], p38["n_dfg_out"], p38["n"], "within 12 Å"),
         "own": (p38c[P38_CELL_CUT]["dlnp_out_vs_in"], "DFG-out basin")},
        {"name": "EF-Tu·GDP\nopen form", "experiment": ("ground",),
         "region": (gdp["open_form"]["minus_ln_p"], gdp["open_form"]["n"], gdp["n_draws"], "within 10 Å"),
         "own": (gdp["closed_switch"]["minus_ln_p_vs_hairpin_state_1"], "closed switch")},
    ]


def draw(ax) -> list[dict]:
    R = rows()
    ys = list(range(len(R)))[::-1]
    arrow = dict(arrowstyle="-|>", lw=0.9, mutation_scale=6)
    for y, r in zip(ys, R):
        ax.axhline(y, color="#e4e6e2", lw=0.5, zorder=0)
        e = r["experiment"]
        if e[0] == "dot":
            ax.plot(e[1], y, "o", color=BLUE, ms=4.2, zorder=4)
        elif e[0] == "bar":
            ax.plot([e[1], e[2]], [y, y], color=BLUE, lw=1.6, solid_capstyle="round", zorder=4)
            ax.plot(e[1], y, "o", color=BLUE, ms=3.2, zorder=4)
        elif e[0] == "lower":
            ax.plot(e[1], y, "o", color=BLUE, ms=4.2, zorder=4)
            ax.annotate("", (e[1] + 1.1, y), (e[1], y), arrowprops=dict(color=BLUE, **arrow), zorder=4)
        elif e[0] == "ground":
            ax.plot(0, y, "o", color=BLUE, ms=4.2, zorder=4)
            ax.text(0.35, y + 0.14, "observed state", color=BLUE, fontsize=FS["legend"] - 0.5, ha="left", va="bottom")
        v, n, N, what = r["region"]
        ax.plot(v, y, "s", mfc="white", mec=OCHRE, mew=1.0, ms=4.2, zorder=4)
        ax.annotate("", (v + 1.1, y), (v, y), arrowprops=dict(color=OCHRE, **arrow), zorder=4)
        ax.text(v, y - 0.17, f"{n:,} of {_fmt_n(N)} {what}", color=OCHRE, fontsize=FS["legend"] - 0.8, ha="center",
                va="top")
        v2, nm = r["own"]
        if v2 is None:
            ax.text(13.6, y, nm, color=PURPLE, fontsize=FS["legend"] - 0.5, ha="right", va="center", style="italic")
        else:
            ax.plot(v2, y, "D", color=PURPLE, ms=3.6, zorder=5)
            right = v2 >= 11
            ax.text(v2 + (-0.3 if right else 0.3), y + 0.14, nm, color=PURPLE, fontsize=FS["legend"] - 0.5,
                    ha="right" if right else "left", va="bottom")
    ax.set_yticks(ys)
    ax.set_yticklabels([r["name"] for r in R], fontsize=FS["tick"], linespacing=0.95)
    ax.set_xlim(-0.4, 14.2)
    ax.set_ylim(-0.6, len(R) - 0.3)
    ax.axvline(0, color=GREY, lw=0.5, ls=(0, (2, 2)), zorder=1)
    tidy(ax, r"penalty of the state ($k_{\mathrm{B}}T$) / $-\ln p$", "")
    from matplotlib.lines import Line2D

    hs = [Line2D([], [], marker="o", color=BLUE, ls="", ms=4, label="experiment"),
          Line2D([], [], marker="s", mfc="white", mec=OCHRE, color=OCHRE, ls="", ms=4, label="model: draws in the region"),
          Line2D([], [], marker="D", color=PURPLE, ls="", ms=3.5, label="model: own state")]
    ax.legend(handles=hs, loc="lower right", bbox_to_anchor=(1.0, 1.0), ncol=3, fontsize=FS["legend"] - 0.5,
              frameon=False, handletextpad=0.3, columnspacing=1.0, borderaxespad=0.1)
    return R

#!/usr/bin/env python
"""Summary figure and table of the linkage (energetics plan, part 2; preliminary).

(a) p38alpha: the shift of -ln(p_A/p_B) against the protein alone sampled i.i.d., for DFG (A = out-like) and the Tyr35
gate (A = open), per condition and method (``p38_linkage.json``). (b) EF-Tu: the shift of Delta F_switch =
-ln[P(GDP form)/P(GTP form)] against EF-Tu alone with the same method (``eftu/switch.json`` from
``eftu_switch_summary``). Read through a thermodynamic cycle, each shift is the difference in binding free energy of the
condition's ligand(s) to state A against state B.

    PYTHONPATH=src:. python -m scripts.energetics.linkage_figure
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
OUT = _REPO / "outputs/analysis/energetics/linkage"
P38_ORDER = ("p38_gg5", "p38_sb2_gg5", "1a9u")
P38_NAME = {"p38_gg5": "4-FPP", "p38_sb2_gg5": "SB203580\n+ 4-FPP", "1a9u": "SB203580"}
EFTU_ORDER = ("eftu_gnp", "eftu_gdp", "eftu_ternary", "eftu_aurodox")
EFTU_NAME = {"eftu_gnp": "GppNHp", "eftu_gdp": "GDP", "eftu_ternary": "GppNHp\n+ Phe-tRNA", "eftu_aurodox": "GDP\n+ aurodox"}


def eftu_linkage(sw: dict) -> dict:
    """Shift of Delta F_switch against EF-Tu alone, per condition and method, with a range from the two cells' ranges
    combined in quadrature (independent cells)."""
    cells = sw["cells"]
    out: dict = {}
    for t in EFTU_ORDER:
        for m, r in cells.get(t, {}).items():
            a = cells.get("eftu_apo", {}).get(m)
            if a is None or r["dF"] is None or a["dF"] is None:
                continue
            half = lambda c: 0.5 * (c["hi"] - c["lo"]) if c.get("hi") is not None and c.get("lo") is not None else np.nan  # noqa: E731
            out.setdefault(t, {})[m] = {"ddelta": r["dF"] - a["dF"], "pm": float(np.hypot(half(r), half(a))),
                                        "bound": bool(r["lower_bound"] or a["lower_bound"]),
                                        "dF": r["dF"], "dF_apo": a["dF"]}
    return out


def main() -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from scripts.progress_report.paper_figures import MCOL, MNAME

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 7})
    P = json.loads((OUT / "p38_linkage.json").read_text())
    swp = OUT / "eftu" / "switch.json"
    E = eftu_linkage(json.loads(swp.read_text())) if swp.is_file() else {}
    summary = {"p38": P["linkage"], "p38_cells": P["cells"], "eftu": E}
    (OUT / "linkage_summary.json").write_text(json.dumps(summary, indent=1))

    fig, axs = plt.subplots(1, 4, figsize=(6.9, 2.3), gridspec_kw=dict(wspace=0.55))
    methods = list(MNAME)
    off = {m: (i - (len(methods) - 1) / 2) * 0.13 for i, m in enumerate(methods)}
    for ax, key, title in ((axs[0], "dfg", "p38α DFG-out-like\n(Phe169–Lys53 < 12 Å)"),
                           (axs[1], "dfg_l74", "p38α DFG-out\n(Phe169–Leu74 > 10 Å)"),
                           (axs[2], "tyr35", "p38α Tyr35\nopen vs closed")):
        for i, t in enumerate(P38_ORDER):
            for m, v in P["linkage"].get(t, {}).items():
                if key not in v or not np.isfinite(v[key]["ddelta"]):
                    continue
                y = v[key]["ddelta"]
                lo, hi = v[key]["range"]
                ax.errorbar([i + off[m]], [y], yerr=[[max(y - lo, 0)], [max(hi - y, 0)]], fmt="o" if m == "iid" else "s",
                            ms=4 if m == "iid" else 2.6, color=MCOL[m], lw=0.7, capsize=0)
        ax.axhline(0, color="0.6", lw=0.5)
        ax.set_xticks(range(len(P38_ORDER)))
        ax.set_xticklabels([P38_NAME[t] for t in P38_ORDER], fontsize=6)
        ax.set_title(title, fontsize=7)
    axs[0].set_ylabel(r"shift of $-\ln(p_A/p_B)$ from no ligand", fontsize=6.4)
    # EF-Tu: Delta F_switch itself per condition (a shift against EF-Tu alone is defined only where both cells hold a
    # point estimate); open triangles are lower bounds (no weight in the GDP form)
    ax = axs[3]
    sw = json.loads(swp.read_text())["cells"] if swp.is_file() else {}
    order = ("eftu_apo",) + EFTU_ORDER
    for i, t in enumerate(order):
        for m, r in sw.get(t, {}).items():
            if r["dF"] is None:
                continue
            lo = r["dF"] - r["lo"] if r.get("lo") is not None else 0.0
            hi = r["hi"] - r["dF"] if r.get("hi") is not None else 0.0
            ax.errorbar([i + off[m]], [r["dF"]], yerr=[[lo], [hi]], fmt="^" if r["lower_bound"] else "s",
                        ms=3.2, color=MCOL[m], mfc="none" if r["lower_bound"] else MCOL[m], lw=0.7, capsize=0)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(["none", "GNP", "GDP", "GNP\n+ tRNA", "GDP\n+ aur."], fontsize=5.6)
    ax.set_ylim(0, 33)
    ax.set_title("EF-Tu GDP form\nvs GTP form (open: bound)", fontsize=7)
    ax.set_ylabel(r"$-\ln(p_{\mathrm{GDP}}/p_{\mathrm{GTP}})$", fontsize=6.4)
    for a, l in zip(axs, "abcd"):
        a.text(-0.22, 1.04, l, transform=a.transAxes, fontsize=9, fontweight="bold", va="bottom")
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)
        a.tick_params(labelsize=6, length=2)
    handles = [plt.Line2D([], [], marker="o" if m == "iid" else "s", ls="", color=MCOL[m], label=MNAME[m])
               for m in methods]
    fig.legend(handles=handles, loc="upper center", ncol=5, fontsize=6, frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.82, bottom=0.2)
    fig.savefig(OUT / "fig_linkage.png", dpi=240, bbox_inches="tight")
    print("wrote", OUT / "fig_linkage.png", OUT / "linkage_summary.json")


if __name__ == "__main__":
    main()

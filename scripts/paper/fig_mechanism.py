#!/usr/bin/env python
"""Mechanism figure: each case study's path between its states on the model's landscape, the saddle where it is
clear, and the order of structural events along the path.

Columns: chignolin, MAP2K1-FZC, EF-Tu. Rows: (1) representatives along the path (``render_saddles.py``); (2) -ln p
along the lowest path on each method's surface (``landscape_saddles.py``), the saddle marked only where it is clear
(``consensus``); (3) descriptors of the structures along the path (``saddle_structures.py``): medians (lines) and
interquartile ranges (bands) of the draws at each point, the 3.5 A hydrogen-bond distance dotted. Writes
``figures/fig_mechanism.pdf`` under ``--out`` (default ``outputs/analysis/landscape_saddles``).

    PYTHONPATH=src:. python -m scripts.paper.fig_mechanism [--out DIR]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from scripts.paper.landscape_saddles import OUT as MECH

CASES = [("chignolin", "Chignolin"), ("mek1", "MAP2K1–FZC"), ("cryptic", "EF-Tu"), ("p38_apo", "p38α, no ligand")]
#: Descriptors drawn per case: (key in the mechanism json, label, colour, axis 'l' or 'r')
DESC = {
    "p38_apo": [],
    "chignolin": [("Asp3 O–Gly7 N", "Asp3 O–Gly7 N (turn)", "#c0392b", "l"),
                  ("Asp3 N–Thr8 O", "Asp3 N–Thr8 O (cross-strand)", "#2c6e9b", "l"),
                  ("Tyr2–Trp9 rings", "Tyr2–Trp9 rings", "#7a7f78", "l")],
    "mek1": [("N24–Asn195 OD1", "N24–Asn195", "#c0392b", "l"), ("N24–Ser194 O", "N24–Ser194 O", "#e08e45", "l"),
             ("N24–Ser150 OG", "N24–Ser150", "#2c6e9b", "l"), ("N24–Asp152 OD", "N24–Asp152", "#3f8f6b", "l")],
    "cryptic": [("domain I rotation vs 1EXM (°)", "domain I rotation (°)", "#b8860b", "l"),
                ("switch-I hairpin H-bonds", "switch-I hairpin H-bonds", "#2c6e9b", "r")],
}
#: The steps shown: only those whose path is resolved (MAP2K1's basin 2 to 3 rests on a handful of structures and
#: its path wanders between poses, so it is left out).
SHOWN = {"chignolin": [("b1", "frayed")], "mek1": [("b1", "b2")], "cryptic": [("b1", "half"), ("half", "open")],
         "p38_apo": [("b1", "b2")]}
#: Frame labels as printed (line breaks for the narrow columns).
LABEL = {"turn H-bond broken": "turn H-bond\nbroken", "frayed minimum": "frayed\nminimum",
         "switch-I hairpin formed": "switch I\nrefolded", "half-open": "half-\nopen"}
YLAB = {"chignolin": "distance (Å)", "mek1": "amine N24 to partner (Å)", "cryptic": "domain I rotation (°)",
        "p38_apo": "share of structures"}
#: Tyr35 chi1 ranges stacked along the gate's path (key in ``chi1_share``, label, colour)
CHI1 = [("g+ (30..120)", r"$\chi_1$ near $+60^\circ$ (closed)", "#2c6e9b"), ("trans (120..240)", r"$\chi_1$ near $180^\circ$", "#e08e45"),
        ("near 0 (eclipsed, -30..30)", r"$\chi_1$ near $0^\circ$", "#7a7f78"),
        ("g- (240..330)", r"$\chi_1$ near $-55^\circ$ (open)", "#c0392b")]


def span(a: float, b: float) -> str:
    return f"{a:.1f}" if f"{a:.1f}" == f"{b:.1f}" else f"{a:.1f}–{b:.1f}"


def steps_of(t: str) -> list[dict]:
    return [st for st in json.loads((MECH / f"{t}_mechanism.json").read_text())["steps"]
            if (st["from"], st["to"]) in SHOWN[t]]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=MECH)
    args = ap.parse_args()
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    from scripts.progress_report.paper_figures import MCOL, MNAME

    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    plt.rcParams.update({"font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm",
                         "axes.formatter.use_mathtext": True, "font.size": 6.5})
    bold = font_manager.FontProperties(fname=str(Path.home() / ".local/share/fonts/cmu/cmunbx.otf"), size=9)
    ink = "#26332a"
    R = json.loads((MECH / "renders" / "renders.json").read_text())
    fig = plt.figure(figsize=(7.0, 5.0))
    gs = fig.add_gridspec(3, 4, height_ratios=[0.75, 0.85, 0.95], width_ratios=[1.0, 1.0, 1.3, 0.9], hspace=0.42,
                          wspace=0.68, left=0.06, right=0.955,
                          top=0.95, bottom=0.07)
    for j, (t, title) in enumerate(CASES):
        S = json.loads((MECH / f"{t}.json").read_text())
        clear = {(c["from"], c["to"]): c for c in S["consensus"]}
        steps = steps_of(t)
        keys = [steps[0]["from"]] + [s["to"] for s in steps]
        # (1) the frames, left to right
        box = gs[0, j].get_position(fig)
        n = len(R[t])
        w = box.width / n
        for k, fr in enumerate(R[t]):
            a = fig.add_axes([box.x0 + k * w, box.y0 + 0.02, w, box.height - 0.05])
            a.imshow(plt.imread(MECH / "renders" / f"{t}_{k}.png"))
            a.set_anchor("S")
            a.axis("off")
            lab = fr["label"]
            a.text(0.5, 1.0, LABEL.get(lab, lab), transform=a.transAxes, ha="center", va="bottom",
                   fontsize=5.4 if lab != "‡" else 9, color="#c0392b" if lab == "‡" else ink, linespacing=0.95)
            a.text(0.5, -0.02, f"{fr['f']:.1f}", transform=a.transAxes, ha="center", va="top", fontsize=5.0,
                   color="#6b7169")
        fig.text(box.x0 + 0.5 * box.width, box.y1 + 0.005, title, ha="center", va="top", fontsize=7.5, color=ink)
        # (2) -ln p along the path, every method's surface
        ax = fig.add_subplot(gs[1, j])
        for m, D in S["methods"].items():
            for i, st in enumerate(x for x in D["steps"] if (x["from"], x["to"]) in SHOWN[t]):
                if st["connected"]:
                    ax.plot(np.array(st["s"]) + i, st["f"], color=MCOL[m], lw=1.1 if m == S["panel_method"] else 0.7,
                            alpha=1.0 if m == S["panel_method"] else 0.75, label=MNAME[m] if i == 0 else None)
        for i, st in enumerate(steps):
            c = clear.get((st["from"], st["to"]))
            if c and c.get("clear_lnp") and not c["clear"]:
                # a barrier on the plane with no structure across it (its draws mix the two states)
                ax.text(st["saddle"]["s"] + i, max(c["saddle_f"]) + 0.4,
                        f"barrier {span(*c['barrier_forward'])},\nno transition structure", ha="center", va="bottom", fontsize=4.8, color="#6b7169",
                        linespacing=1.0)
            if c and c["clear"]:
                ax.text(st["saddle"]["s"] + i, max(c["saddle_f"]) + 0.2, "‡", ha="center", va="bottom", fontsize=9,
                        color="#c0392b")
                ax.text(0.03, 0.98, f"barriers {span(*c['barrier_forward'])} forward,\n"
                        f"{span(*c['barrier_back'])} back ({c['n_methods']} surfaces)", transform=ax.transAxes,
                        ha="left", va="top", fontsize=4.8, color="#c0392b", linespacing=1.0)
        ax.set_xticks(range(len(keys)))
        names = {"p38_apo": {"b1": "closed", "b2": "open"},
                 "chignolin": {"b1": "folded", "frayed": "frayed minimum"},
                 "mek1": {"b1": "basin 1", "b2": "basin 2"},
                 "cryptic": {"b1": "compact", "half": "half-open", "open": "open"}}[t]
        ax.set_xticklabels([names.get(k, k) for k in keys], fontsize=5.6)
        ax.set_xlim(0, len(keys) - 1)
        ax.set_ylim(0, {"mek1": 6.5, "p38_apo": 6.5}.get(t, 30))
        ax.set_ylabel(r"$-\ln p$ along the path", fontsize=6)
        ax.tick_params(labelsize=5.4, length=2)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.legend(fontsize=4.8, frameon=False, loc="upper left", handlelength=1.2)
        # (3) the descriptors along the path
        ax3 = fig.add_subplot(gs[2, j])
        if t == "p38_apo":
            xs = [p["s"] for p in steps[0]["points"]]
            ys = [[p["chi1_share"][k] for p in steps[0]["points"]] for k, _l, _c in CHI1]
            ax3.stackplot(xs, ys, colors=[c for _k, _l, c in CHI1], labels=[lab for _k, lab, _c in CHI1], alpha=0.75,
                          lw=0)
            ax3.axvline(steps[0]["saddle"]["s"], color="#6b7169", lw=0.6, ls=(0, (3, 2)))
            ax3.set_ylim(0, 1)
        axr = ax3.twinx() if any(d[3] == "r" for d in DESC[t]) else None
        for key, lab, col, side in DESC[t]:
            a_ = axr if side == "r" else ax3
            xs, q1, q2, q3 = [], [], [], []
            for i, st in enumerate(steps):
                for p in st["points"]:
                    if key in p["desc"]:
                        xs.append(p["s"] + i)
                        q1.append(p["desc"][key][0]); q2.append(p["desc"][key][1]); q3.append(p["desc"][key][2])
            o = np.argsort(xs)
            xs, q1, q2, q3 = (np.asarray(v)[o] for v in (xs, q1, q2, q3))
            a_.fill_between(xs, q1, q3, color=col, alpha=0.15, lw=0)
            a_.plot(xs, q2, color=col, lw=1.1, label=lab, ls="--" if side == "r" else "-")
        if t in ("chignolin", "mek1"):
            ax3.axhline(3.5, color="#a3a8a0", lw=0.5, ls=(0, (1, 1.5)))
        for i, st in enumerate(steps):
            c = clear.get((st["from"], st["to"]))
            if c and c["clear"]:
                ax3.axvline(st["saddle"]["s"] + i, color="#c0392b", lw=0.6, ls=(0, (3, 2)))
                ax3.text(st["saddle"]["s"] + i, 1.0, "‡", transform=ax3.get_xaxis_transform(), ha="center",
                         va="bottom", fontsize=8, color="#c0392b")
        ax3.set_xticks(range(len(keys)))
        ax3.set_xticklabels(ax.get_xticklabels(), fontsize=5.6)
        ax3.set_xlim(0, len(keys) - 1)
        ax3.set_ylabel(YLAB[t], fontsize=6)
        ax3.tick_params(labelsize=5.4, length=2)
        if axr is not None:
            axr.set_ylabel("switch-I hairpin H-bonds", fontsize=6)
            axr.tick_params(labelsize=5.4, length=2)
            axr.set_ylim(0, 6)
        for sp in ("top",) + (() if axr is not None else ("right",)):
            ax3.spines[sp].set_visible(False)
        h = ax3.get_legend_handles_labels()
        if axr is not None:
            h2 = axr.get_legend_handles_labels()
            h = (h[0] + h2[0], h[1] + h2[1])
        ax3.legend(*h, fontsize=4.6, frameon=False, loc={"mek1": "upper center", "p38_apo": "center left"}.get(t, "upper left"),
                   handlelength=1.2, ncol=2 if t == "mek1" else 1)
        if t == "mek1":
            ax3.set_ylim(2, 7.5)
        for a_, l_ in ((ax, "abcd"[j]), (ax3, "efgh"[j])):
            a_.text(-0.22, 1.05, l_, transform=a_.transAxes, fontproperties=bold, va="bottom")
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "fig_mechanism.pdf")
    fig.savefig(out / "fig_mechanism.png", dpi=220)


if __name__ == "__main__":
    main()

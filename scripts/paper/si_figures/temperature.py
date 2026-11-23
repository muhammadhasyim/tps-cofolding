#!/usr/bin/env python
"""fig_temperature.pdf for the one-column Supplementary Information (22 Nov 2026).

The figure of ``scripts/progress_report/paper_figures.fig_temperature`` (same readings, colours and labels), drawn for
a text width of 6.5 in: the two plots side by side instead of stacked, text at the size of the main-text figures
(ticks 9.6 pt, labels 10.4 pt) and lines that can be seen (1.5 pt). The user, 22 Nov 2026: "Some plots that are
originally stacked for single column can be put side by side" and "follow the conventions of the main text where the
idea is to make labels as legible as possible and lines are not super thin".

Left, the temperature of each replica of MAP2K1 Composite Explore relative to replica 0: target of the tilt, the
measured noise shell and the harmonic theory for a soft and a stiff mode. Right, the AMARO configurational temperature
of replica 0 and of bands of hotter replicas for the composite cells that carry it. Both legends stand under the
plots, so neither covers data. Data: ``build/fes_rungs.json`` of the 20 October matrix freeze (cells -> therm, amaro).

    PYTHONPATH=src:. .pixi/envs/default/bin/python -P -m scripts.paper.si_figures.temperature [--out DIR] [--paper-figures DIR]
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
RUNGS = REPO / "outputs/analysis/matrix_freeze_20261020/build/fes_rungs.json"
OUT = REPO / "outputs/analysis/si_onecolumn_20261122/fig_temperature"
#: printed sizes (pt): the canvas is 6.5 in, the text width of the SI, and is included at \textwidth
FS = {"tick": 9.6, "label": 10.4, "title": 10.4, "legend": 9.8}
LW = {"line": 1.5, "bar": 1.3, "err": 1.0, "spine": 0.7}
#: inches: left margin, width and gap of the two axes; title band, axes height, tick-and-label band, legend rows
GEO = {"W": 6.5, "left": 0.70, "w1": 2.46, "gap": 0.74, "w2": 2.46, "top": 0.50, "h": 2.20, "xband": 0.62, "row": 0.19,
       "bottom": 0.06}
NAMES = {"chignolin": "chignolin", "mek1": "MAP2K1", "1a9u": "1a9u", "kinase": "Src", "cryptic": "EF-Tu", "PF0708": "PF0708",
         "rnp_8a3a_kyr": "8a3a/KYR", "rnp_8c3u_t9c": "8c3u/T9C", "rnp_8cjg_uv3": "8cjg/UV3",
         "p38_gg5": "p38+4-FPP", "p38_sb2_gg5": "p38+SB2+4-FPP", "p38_apo": "p38 apo"}
CURVES = (("target_temperature", "#1f5c7a", "target $1/\\beta$", "-"),
          ("shell_temperature", "#c0392b", "measured (noise shell)", "-"),
          ("theory_soft_mode_temperature", "#1c7a4b", "theory, soft mode (10 Å$^2$)", (0, (4, 1.6))),
          ("theory_stiff_mode_temperature", "#b57a00", "theory, stiff mode (0.01 Å$^2$)", (0, (4, 1.6))))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--paper-figures", type=Path, default=None, help="copy the PDF there once it is checked")
    a = ap.parse_args()

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.lines import Line2D

    from scripts.paper import case_figure_draw as C

    C.style(plt)
    plt.rcParams.update({"axes.linewidth": LW["spine"], "xtick.major.width": LW["spine"], "ytick.major.width": LW["spine"],
                         "xtick.major.size": 3.2, "ytick.major.size": 3.2})
    cells = json.loads(RUNGS.read_text())["cells"]
    g = GEO
    n_rows = 4
    H = g["top"] + g["h"] + g["xband"] + n_rows * g["row"] + g["bottom"]
    y0 = (g["xband"] + n_rows * g["row"] + g["bottom"]) / H
    fig = plt.figure(figsize=(g["W"], H))
    ax1 = fig.add_axes([g["left"] / g["W"], y0, g["w1"] / g["W"], g["h"] / H])
    x2 = g["left"] + g["w1"] + g["gap"]
    ax2 = fig.add_axes([x2 / g["W"], y0, g["w2"] / g["W"], g["h"] / H])

    # left: the thermometer of one ladder
    th = cells["mek1"]["composite_explore"]["therm"]
    x = np.arange(len(th))
    for key, col, lab, ls in CURVES:
        ax1.plot(x, [r.get(key) for r in th], color=col, lw=LW["line"], ls=ls, label=lab)
    ax1.set_xlabel("replica", fontsize=FS["label"], labelpad=3)
    ax1.set_ylabel("$T/T_0$", fontsize=FS["label"], labelpad=3)
    ax1.set_yticks([1.00, 1.05, 1.10, 1.15, 1.20])
    ax1.set_title("Temperature of each replica\n(MAP2K1 Composite Explore)", fontsize=FS["title"], pad=5, linespacing=1.05)

    # right: AMARO configurational temperature by band of replicas
    tcols = plt.get_cmap("tab20").colors
    tcol = {t: matplotlib.colors.to_hex(tcols[(2 * i) % 20 + (i // 10)]) for i, t in enumerate(cells)}
    seen, rows = set(), []
    for t, ms in cells.items():
        for m, r in ms.items():
            am = r.get("amaro")
            if not am:
                continue
            n_r = r["n_rungs"]
            xs = [0.5 * (b["rungs"][0] + b["rungs"][1]) / max(1, n_r - 1) for b in am]
            ys = [b["t"] for b in am]
            err = [[b["t"] - b["lo"] for b in am], [b["hi"] - b["t"] for b in am]]
            eb = ax2.errorbar(xs, ys, yerr=err, color=tcol[t], lw=LW["bar"], elinewidth=LW["err"], marker="o", ms=4.2,
                              capsize=2.6, capthick=LW["err"], ls="-" if m.endswith("metad") else (0, (4, 1.6)))
            if t not in seen:
                eb.set_label(NAMES.get(t, t))
                seen.add(t)
            rows.append({"cell": f"{t}/{m}", "base": am[0]["t"], "hot": am[-1]["t"] if len(am) > 1 else None})
    ax2.set_xlabel("position on the ladder\n(replica / hottest replica)", fontsize=FS["label"], labelpad=3, linespacing=1.05)
    ax2.set_ylabel("AMARO configurational $T$ (K)", fontsize=FS["label"], labelpad=3)
    ax2.set_title("Configurational temperature\nby band of replicas", fontsize=FS["title"], pad=5, linespacing=1.05)
    ax2.set_ylim(90, 215)
    for ax in (ax1, ax2):
        ax.tick_params(labelsize=FS["tick"], pad=2.5)

    # legends under the plots
    y_leg = (n_rows * g["row"] + g["bottom"]) / H
    kw = dict(fontsize=FS["legend"], frameon=False, borderaxespad=0, labelspacing=0.22, handletextpad=0.5,
              bbox_transform=fig.transFigure)
    ax1.legend(loc="upper left", bbox_to_anchor=(g["left"] / g["W"], y_leg), ncol=1, handlelength=2.4, **kw)
    h, l = ax2.get_legend_handles_labels()
    h += [Line2D([], [], color="0.3", lw=LW["bar"], ls="-"), Line2D([], [], color="0.3", lw=LW["bar"], ls=(0, (4, 1.6)))]
    l += ["Composite MetaD", "Composite Explore"]
    # two columns, flush with the right edge of the second axes (a legend on its left edge runs off the canvas)
    ax2.legend(h, l, loc="upper right", bbox_to_anchor=((x2 + g["w2"]) / g["W"], y_leg), ncol=2, handlelength=2.2,
               columnspacing=1.2, **kw)

    a.out.mkdir(parents=True, exist_ok=True)
    pdf = a.out / "fig_temperature.pdf"
    fig.savefig(pdf)
    fig.savefig(pdf.with_suffix(".png"), dpi=130)
    plt.close(fig)
    (a.out / "fig_temperature.json").write_text(json.dumps({"height_in": H, "rows": rows}, indent=1))
    print("wrote", pdf, f"({g['W']} x {H:.2f} in)")
    if a.paper_figures:
        shutil.copy(pdf, a.paper_figures / pdf.name)
        print("copied to", a.paper_figures / pdf.name)


if __name__ == "__main__":
    main()

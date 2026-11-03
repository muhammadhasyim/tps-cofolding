#!/usr/bin/env python
"""Figure 3 variants exploring log-log scaling in panel A and y-axis alternatives in panel C.

    nice pixi run python -m scripts.paper.fig3_variants
"""
from __future__ import annotations

import json
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402
from matplotlib.ticker import NullFormatter  # noqa: E402
import numpy as np  # noqa: E402
from scipy.stats import gaussian_kde  # noqa: E402

from scripts.paper import case_figure_draw as C  # noqa: E402
from scripts.progress_report.frontier_absolute import THRESHOLD, at  # noqa: E402
from scripts.progress_report.paper_results import (  # noqa: E402
    AGN,
    AGN_BUDGET,
    AGN_TARGETS,
    MCOL,
    METHODS,
    MNAME,
    _agn_at,
    _clear_spot,
    _theory_curves,
)

OUT_DIR = Path("/tmp/claude-4253265/-scratch-mh7373-tps-cofolding/5eff30a5-8e78-4279-a746-18c2060de944/scratchpad/fig3var")


def _setup_fonts() -> None:
    for f_ in sorted(Path.home().joinpath(".local/share/fonts/cmu").glob("cmun*.otf")):
        font_manager.fontManager.addfont(str(f_))
    C.style(plt)
    plt.rcParams.update({"text.usetex": False, "font.family": "serif", "font.serif": ["CMU Serif"], "mathtext.fontset": "cm"})


def draw_frontier_variant(ax, docs: dict, x0: float, c_mode: str = "orig", fs: float = 6.0) -> dict:
    """Draw panel C trade-off at compute ``x0`` with y-axis mode in {'orig', 'linear', 'log_cut'}."""
    pts, med = {}, {}
    is_lin = c_mode == "linear"
    for m in MNAME:
        rows = []
        for d in docs.values():
            c = d["cells"].get(m)
            if c is None:
                continue
            cv, er = at(c, "coverage", x0), at(c, "error", x0)
            if cv is not None and er is not None and er > 0:
                rows.append((cv, er if is_lin else np.log10(er)))
        if rows:
            pts[m] = np.array(rows)
            med[m] = (float(np.median(pts[m][:, 0])), float(np.median(pts[m][:, 1])))

    # better: more coverage and less error; the front is the medians no other median beats on both
    front = sorted(
        (
            p
            for m, p in med.items()
            if not any(q[0] >= p[0] and q[1] <= p[1] and q != p for k, q in med.items() if k != m)
        ),
        key=lambda p: p[0],
    )
    allY = np.vstack(list(pts.values()))[:, 1]
    if c_mode == "orig":
        # Match fig_cell_tradeoff.pdf (tradeoff_panel.LIMITS): coverage [0, 1.18], log10 error [-3.7, 1.0]
        X0_, X1_ = 0.0, 1.18
        Y0_, Y1_ = -3.7, 1.0
        yg_lo, yg_hi = Y0_, Y1_
    elif c_mode == "log_cut":
        X0_, X1_ = 0.0, 1.05
        Y0_, Y1_ = -2.0, float(np.log10(2.0))
        yg_lo, yg_hi = float(allY.min() - 0.35), float(allY.max() + 0.35)
    elif c_mode == "linear":
        # Linear error axis: 0.0 at top ("better" up), 0.25 at bottom so medians (0.066..0.147) and core cluster fill the frame
        X0_, X1_ = 0.0, 1.05
        Y0_, Y1_ = 0.0, 0.25
        yg_lo, yg_hi = -0.05, 0.35
    else:
        raise ValueError(f"Unknown c_mode: {c_mode}")

    xg, yg = np.meshgrid(np.linspace(X0_, X1_, 360), np.linspace(yg_lo, yg_hi, 360))
    for m, P in pts.items():
        col = MCOL[m]
        rgb = np.array(matplotlib.colors.to_rgb(col))
        if is_lin:
            # In linear mode, p38_gg5 (error ~1.75-2.07) is 15x the median; use core points (error <= 0.5) for KDE cloud
            # so a single outlier does not stretch the bandwidth to 0.6 and smear all clouds into a flat sheet.
            P_kde = P[P[:, 1] <= 0.5] if (P[:, 1] <= 0.5).sum() >= 3 else P
        else:
            P_kde = P
        if len(P_kde) >= 3:
            kde = gaussian_kde(P_kde.T, bw_method=0.9)
            lz = np.log(np.maximum(kde(np.vstack([xg.ravel(), yg.ravel()])).reshape(xg.shape), 1e-300))
            lout, lmax = float(np.log(kde(P_kde.T).min())), float(lz.max())
            u = np.clip((lz - lout) / (lmax - lout), 0.0, 1.0)
            fade = np.clip((lz - (lout - 0.5 * (lmax - lout))) / (1.5 * (lmax - lout)), 0.0, 1.0)
            rgba = np.zeros(lz.shape + (4,))
            rgba[..., :3] = (1 - (0.35 + 0.65 * u))[..., None] + (0.35 + 0.65 * u)[..., None] * rgb
            rgba[..., 3] = 0.8 * fade ** 1.2
            ax.imshow(rgba, extent=(X0_, X1_, yg_lo, yg_hi), origin="lower", aspect="auto", interpolation="bilinear", zorder=1)
            levs = np.linspace(lout, lmax, 7)[:-1]
            tint = [tuple((1 - w) + w * rgb) for w in 0.35 + 0.65 * (levs - lout) / (lmax - lout)]
            ax.contour(xg, yg, lz, levels=levs, colors=tint, linewidths=0.45, linestyles="solid", alpha=0.9, zorder=3)
        ax.scatter(P[:, 0], P[:, 1], s=7, color=col, alpha=0.45, lw=0, zorder=2)
        ax.scatter([med[m][0]], [med[m][1]], s=36, marker="D", color=col, edgecolor="#26332a", lw=0.5, zorder=6)

    xs, ys = [X0_], [front[0][1]]
    for i, (fx, _) in enumerate(front):
        xs += [fx, fx]
        ys += [ys[-1], front[i + 1][1] if i + 1 < len(front) else Y1_]
    ax.fill_between(xs, ys, Y1_, color="#e9ebe6", lw=0, zorder=0)
    ax.plot(xs, ys, color="#26332a", lw=0.9, ls=(0, (3, 1.5)), zorder=4.5)
    ax.set_xticks([0.0, 0.2, 0.4, 0.6, 0.8, 1.0])
    ax.set_xlim(X0_, X1_)

    if c_mode == "orig":
        lo, hi = int(np.ceil(Y0_)), int(np.floor(Y1_))
        ax.set_yticks(list(range(lo, hi + 1)))
        ax.set_yticklabels([f"$10^{{{k}}}$" for k in range(lo, hi + 1)])
        ax.set_yticks(
            [
                np.log10(k * 10.0 ** d)
                for d in range(lo - 1, hi + 1)
                for k in range(2, 10)
                if Y0_ <= np.log10(k * 10.0 ** d) <= Y1_
            ],
            minor=True,
        )
        ax.set_ylim(Y1_, Y0_)
    elif c_mode == "log_cut":
        maj = [-2, -1, 0]
        ax.set_yticks(maj)
        ax.set_yticklabels([f"$10^{{{k}}}$" for k in maj])
        ax.set_yticks(
            [
                np.log10(k * 10.0 ** d)
                for d in (-2, -1, 0)
                for k in range(2, 10)
                if Y0_ <= np.log10(k * 10.0 ** d) <= Y1_
            ],
            minor=True,
        )
        ax.set_ylim(Y1_, Y0_)
    elif c_mode == "linear":
        ticks = [0.0, 0.05, 0.10, 0.15, 0.20, 0.25]
        ax.set_yticks(ticks)
        ax.set_yticklabels([f"{v:.2f}" for v in ticks])
        ax.set_ylim(Y1_, Y0_)

    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.tick_params(labelsize=fs - 0.2, length=2, width=0.4)
    ax.tick_params(which="minor", length=1.2, width=0.3)
    summary = {
        m: {
            "coverage": med[m][0],
            "error": med[m][1] if is_lin else 10 ** med[m][1],
            "n": int(len(pts[m])),
        }
        for m in med
    }
    return {"x0": x0, "threshold": THRESHOLD, "medians": summary, "front": [m for m in med if med[m] in front]}


def draw_fig3_variant(
    out: Path,
    stem: str,
    a_scale: str = "lin",
    c_mode: str = "orig",
    letters: str = "ABC",
    font_scale: float = 1.0,
    bold_font=None,
    height: float = 2.15,
    top: float = 0.86,
) -> dict:
    """Draw Figure 3 with ``a_scale`` in {'lin', 'log'} and ``c_mode`` in {'orig', 'linear', 'log_cut'}."""
    assert a_scale in ("lin", "log"), f"Invalid a_scale: {a_scale}"
    assert c_mode in ("orig", "linear", "log_cut"), f"Invalid c_mode: {c_mode}"

    D = {t: json.loads((AGN / f"{t}.json").read_text()) for t in AGN_TARGETS if (AGN / f"{t}.json").is_file()}
    grid = np.geomspace(1, 3000, 100)
    fig, axs = plt.subplots(1, 3, figsize=(6.9, height), gridspec_kw=dict(width_ratios=[1, 1, 1.12], wspace=0.38))
    info: dict = {"a_scale": a_scale, "c_mode": c_mode, "budget": AGN_BUDGET, "threshold": THRESHOLD}
    th = _theory_curves(D, grid)
    meds: dict[str, np.ndarray] = {}
    errs: dict[str, np.ndarray] = {}
    bands_c: list = []
    bands_e: list = []
    iid_law = None

    for key, ax, log in (("coverage", axs[0], False), ("error", axs[1], True)):
        for m in METHODS:
            Y = np.array([_agn_at(d["cells"][m], key, grid, log) for d in D.values() if m in d["cells"]])
            ok = np.isfinite(Y).all(0)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                q1, med, q3 = (np.nanpercentile(Y, q, axis=0) for q in (25, 50, 75))
            ax.fill_between(grid[ok], q1[ok], q3[ok], color=MCOL[m], alpha=0.13, lw=0)
            ax.plot(grid[ok], med[ok], color=MCOL[m], lw=1.1)
            (meds if key == "coverage" else errs)[m] = np.where(ok, med, np.nan)
            (bands_c if key == "coverage" else bands_e).append((np.where(ok, q1, np.nan), np.where(ok, q3, np.nan)))
            if key == "coverage" and m == "iid" and m in th["coverage"]:
                y = th["coverage"][m]
                ax.plot(grid[ok], y[ok], color=MCOL[m], lw=1.6, ls=(0, (3, 1.5)), alpha=1.0, zorder=6)
                iid_law = (grid[ok], y[ok])

        ax.set_xscale("log")
        ax.set_xlim(3, 2000)
        ax.set_xlabel("compute (i.i.d.-round equivalents)", fontsize=6.4, labelpad=1.5)
        ax.tick_params(labelsize=5.8, length=2)
        ax.axvline(AGN_BUDGET, color="0.55", lw=0.5, ls=(0, (3, 2)), zorder=0)

    # Panel A axis scale and theory annotations
    axs[0].set_ylabel("coverage of the support", fontsize=6.6)
    xs_fit = grid[(grid >= 30) & (grid <= 300)]
    ys = [np.interp(np.log(xs_fit), np.log(grid), np.nan_to_num(meds[m], nan=np.nan)) for m in METHODS if m != "iid"]
    ys = np.array(ys)
    keep = np.isfinite(ys).all(0)
    a_fit = float(np.exp(np.mean(np.log(ys[:, keep]) - 0.5 * np.log(xs_fit[keep]))))
    xs_draw = np.geomspace(20, 600, 60)
    axs[0].plot(xs_draw, a_fit * np.sqrt(xs_draw), color="0.1", lw=1.6, ls=(0, (4, 2)), zorder=7)

    if a_scale == "lin":
        axs[0].set_ylim(0, 1)
        if iid_law is not None:
            gx, gy = iid_law
            cands = [(x, float(np.interp(np.log(x), np.log(gx), gy)) - 0.075) for x in (1200, 900, 600, 400, 250)]
            spot = _clear_spot(grid, bands_c, cands, log_y=False, margin=0.03)
            if spot:
                axs[0].text(
                    spot[0],
                    spot[1],
                    r"$\boldsymbol{\propto(\ln N)^{d_s/2}}$",
                    fontsize=7.2,
                    color=MCOL["iid"],
                    ha="center",
                    va="top",
                    zorder=8,
                    path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
                )
        cands = [(x, a_fit * np.sqrt(x) + dy) for dy in (0.13, 0.18, 0.24) for x in (22, 30, 45)]
        spot = _clear_spot(grid, bands_c, cands, log_y=False, margin=0.03)
        if spot:
            axs[0].text(
                spot[0],
                spot[1],
                r"$\boldsymbol{\propto N^{1/2}}$",
                fontsize=7.2,
                color="0.1",
                ha="left",
                va="bottom",
                zorder=8,
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
            )
    else:
        axs[0].set_yscale("log")
        axs[0].set_ylim(0.03, 1.05)
        yticks = [0.05, 0.1, 0.2, 0.5, 1.0]
        axs[0].set_yticks(yticks)
        axs[0].set_yticklabels(["0.05", "0.1", "0.2", "0.5", "1"])
        axs[0].yaxis.set_minor_formatter(NullFormatter())
        axs[0].tick_params(axis="y", which="minor", length=1.2, width=0.3)
        if iid_law is not None:
            gx, gy = iid_law
            cands = [(x, float(np.interp(np.log(x), np.log(gx), gy)) * f) for f in (0.72, 0.62, 0.52) for x in (700, 500, 900, 350)]
            spot = _clear_spot(grid, bands_c, cands, log_y=True, margin=1.18)
            if spot is None:
                spot = (600.0, float(np.interp(np.log(600.0), np.log(gx), gy)) * 0.68)
            axs[0].text(
                spot[0],
                spot[1],
                r"$\boldsymbol{\propto(\ln N)^{d_s/2}}$",
                fontsize=7.2,
                color=MCOL["iid"],
                ha="center",
                va="top",
                zorder=8,
                path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
            )
        cands = [(x, a_fit * np.sqrt(x) * f) for f in (1.45, 1.7, 2.0) for x in (35, 50, 25, 70)]
        spot = _clear_spot(grid, bands_c, cands, log_y=True, margin=1.18)
        if spot is None:
            spot = (35.0, a_fit * np.sqrt(35.0) * 1.55)
        axs[0].text(
            spot[0],
            spot[1],
            r"$\boldsymbol{\propto N^{1/2}}$",
            fontsize=7.2,
            color="0.1",
            ha="right",
            va="bottom",
            zorder=8,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
        )

    axs[0].set_title("exploration", fontsize=6.6, pad=2)
    axs[1].set_title("exploitation", fontsize=6.6, pad=2)
    axs[2].set_title("trade-off", fontsize=6.6, pad=2)
    axs[1].set_yscale("log")
    axs[1].set_ylim(0.003, 8)
    axs[1].set_ylabel(r"exploitation error (in $-\ln p$)", fontsize=6.6)

    xs_fit_e = grid[(grid >= 30) & (grid <= 2000)]
    ys_e = np.array([np.interp(np.log(xs_fit_e), np.log(grid), np.nan_to_num(errs[m], nan=np.nan)) for m in METHODS])
    keep_e = np.isfinite(ys_e).all(0) & (ys_e > 0).all(0)
    b_fit = float(np.exp(np.mean(np.log(ys_e[:, keep_e]) + 0.5 * np.log(xs_fit_e[keep_e]))))
    xs_draw_e = np.geomspace(5, 2000, 60)
    axs[1].plot(xs_draw_e, b_fit / np.sqrt(xs_draw_e), color="0.1", lw=1.6, ls=(0, (4, 2)), zorder=7)
    cands_e = [(x, b_fit / np.sqrt(x) * f) for f in (0.18, 0.12, 0.08) for x in (40, 25, 60)]
    spot_e = _clear_spot(grid, bands_e, cands_e, log_y=True, margin=1.6)
    if spot_e:
        axs[1].text(
            spot_e[0],
            spot_e[1],
            r"$\boldsymbol{\propto N^{-1/2}}$",
            fontsize=7.2,
            color="0.1",
            ha="left",
            va="top",
            zorder=8,
            path_effects=[pe.withStroke(linewidth=2.0, foreground="white")],
        )

    # Panel C
    ax = axs[2]
    res = draw_frontier_variant(ax, D, AGN_BUDGET, c_mode=c_mode, fs=6.0)
    info["frontier"] = res
    ax.set_xlabel(f"coverage of the support at {AGN_BUDGET:.0f}", fontsize=6.4, labelpad=1.5)
    ax.set_ylabel(r"exploitation error (in $-\ln p$)", fontsize=6.6)
    ax.annotate(
        "better",
        xy=(0.98, 0.97),
        xytext=(0.8, 0.82),
        xycoords="axes fraction",
        fontsize=5.8,
        color="0.35",
        ha="center",
        va="center",
        arrowprops=dict(arrowstyle="-|>", color="0.45", lw=0.7),
    )

    for a, l in zip(axs, letters):
        kw = {"fontproperties": bold_font} if bold_font is not None else {"fontsize": 9, "fontweight": "bold"}
        a.text(-0.2, 1.04, l, transform=a.transAxes, va="bottom", **kw)
        for sp in ("top", "right"):
            a.spines[sp].set_visible(False)

    handles = [plt.Line2D([], [], color=MCOL[m], lw=1.4, label=MNAME[m]) for m in METHODS]
    handles.append(plt.Line2D([], [], color="#26332a", lw=0.9, ls=(0, (3, 1.5)), label="Pareto front (medians)"))
    fig.legend(
        handles=handles,
        loc="upper center",
        ncol=6,
        fontsize=6.0,
        frameon=False,
        bbox_to_anchor=(0.5, 1.02),
        handlelength=1.6,
        columnspacing=1.2,
    )
    fig.subplots_adjust(left=0.065, right=0.99, top=top, bottom=0.17 * 2.15 / height)
    if font_scale != 1.0:
        for t_ in fig.findobj(matplotlib.text.Text):
            t_.set_fontsize(t_.get_fontsize() * font_scale)

    out.mkdir(parents=True, exist_ok=True)
    pdf_path = out / f"{stem}.pdf"
    png_path = out / f"{stem}.png"
    fig.savefig(pdf_path, dpi=300)
    plt.close(fig)

    # Render PNG from the saved PDF at 130 dpi (equivalent to pdftoppm -r 130)
    import pymupdf as pdf

    with pdf.open(pdf_path) as doc:
        doc[0].get_pixmap(dpi=130).save(str(png_path))

    return info


def main() -> None:
    _setup_fonts()
    bfont = C.bold(9.5)
    variants = [
        ("fig3_orig", "lin", "orig"),
        ("fig3_a_loglog_c_orig", "log", "orig"),
        ("fig3_a_orig_c_linear", "lin", "linear"),
        ("fig3_a_orig_c_log_cut", "lin", "log_cut"),
        ("fig3_a_loglog_c_log_cut", "log", "log_cut"),
    ]
    for stem, a_scale, c_mode in variants:
        draw_fig3_variant(
            OUT_DIR,
            stem=stem,
            a_scale=a_scale,
            c_mode=c_mode,
            letters="ABC",
            bold_font=bfont,
            font_scale=1.15,
            height=2.15,
            top=0.80,
        )
        print(f"wrote {OUT_DIR / stem}.{{pdf,png}}", flush=True)


if __name__ == "__main__":
    main()

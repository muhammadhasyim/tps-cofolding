#!/usr/bin/env python
"""Teaching figures of the SI section "Sampling Algorithms" (29 Nov 2026).

The user, in a bracket comment on ``anc/appendix_algorithms.tex``: "the SI is our only opportunity to actually display
those panels making subfigures in our main text into real normal size panels that pedagogically teach people how
everything works ... Or better yet, create new pedagogical panels". Four figures, one per subsection, all on the
analytic double well of Figure 2 of the main text (``prx_figures/sampling/toy_diffusion``: same sampler, same
settings), drawn 6.5 in wide at the sizes of the main-text figures (ticks 9.6 pt, labels 10.4 pt, lines >= 1.3 pt).

  fig_si_denoising_chain.pdf   one inference call, repeated calls, the chain of terminal points
  fig_si_shooting.pdf          the shooting move: suffix, joint law of old and new noise, basin changes, the chain
  fig_si_opes.pdf              kernel bank, bias over rounds, chain under the bias, reweighted landscape
  fig_si_tempering.pdf         tempered replicas, exchange acceptance against spacing, walk on the ladder, base replica

    PYTHONPATH=src:. .pixi/envs/default/bin/python -P -m scripts.paper.si_figures.sampling_pedagogy [--out DIR] [--paper-figures DIR] [--only NAME]

Every number that the SI text quotes from these figures is written to ``numbers.json`` beside the PDFs.
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
TOY = REPO / "scripts/paper/prx_figures/sampling/toy_diffusion"
OUT = REPO / "outputs/analysis/si_pedagogy_20261129"
FS = {"tick": 9.6, "label": 10.4, "title": 10.4, "legend": 9.4, "letter": 12.5, "note": 9.4}
LW = {"line": 1.5, "thin": 1.3, "spine": 0.7}
W = 6.5
INK, GREY = "#222222", "#8a8a8a"
UP, DOWN = "#d9730d", "#1f4e8c"  # the two wells, as in Figure 2A of the main text
TPS, OPES, COMP, BLUE, IID = "#444444", "#5b2a86", "#b57a00", "#2f6f9f", "#1f9d63"
RAMP = ["#9ecae1", "#4292c6", "#08519c"]
X0, X1 = 0.30, 1.0  # shown range of the denoising progress
BOLD = None  # the bold face of the panel letters, set in setup()


def setup():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from scripts.paper import case_figure_draw as C

    C.style(plt)
    global BOLD
    from matplotlib import font_manager as fm

    bold = Path.home() / ".local/share/fonts/cmu/cmunbx.otf"
    BOLD = fm.FontProperties(fname=str(bold), size=FS["letter"]) if bold.exists() else fm.FontProperties(weight="bold")
    plt.rcParams.update({"axes.linewidth": LW["spine"], "xtick.major.width": LW["spine"], "ytick.major.width": LW["spine"],
                         "xtick.major.size": 3.2, "ytick.major.size": 3.2, "xtick.labelsize": FS["tick"],
                         "ytick.labelsize": FS["tick"], "axes.labelsize": FS["label"], "legend.fontsize": FS["legend"],
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": FS["tick"]})
    return plt


class Page:
    """A figure laid out in inches from its bottom-left corner."""

    def __init__(self, plt, height):
        self.H = height
        self.fig = plt.figure(figsize=(W, height))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / W, y / self.H, w / W, h / self.H], **kw)

    def letter(self, x, y, s, title=""):
        self.fig.text(x / W, y / self.H, s, fontproperties=BOLD, va="baseline", ha="left", color=INK)
        # no panel titles: the user wants few, short labels inside a figure; the caption describes the panel

    def save(self, path):
        self.fig.savefig(path)
        self.fig.savefig(path.with_suffix(".png"), dpi=170)
        # matplotlib embeds CMU Serif (CFF outlines) under a TrueType declaration, which pdf.js (Overleaf) misreads
        sys.path.insert(0, str(REPO / "scripts/paper/prx_figures/evals"))
        import truetype_fonts

        truetype_fonts.fix(path)


# ---------------------------------------------------------------------------------------------------------------------
# the model


def model():
    sys.path.insert(0, str(TOY))
    import core  # noqa: E402  (numba kernels of the toy sampler)

    c = json.loads((TOY / "config.json").read_text())
    s, t, nu = core.schedule(c)
    return core, c, s, t, nu


def attractors(c, t):
    """Stable zeros of the score at each step: one at the origin, then two once v + t^2 < a^2."""
    a, v = c["a"], c["variance"]
    q = v + t * t
    x = np.full(len(t), a)
    for _ in range(400):
        x = a * np.tanh(a * x / q)
    x[q >= a * a] = 0.0
    return x


def draw_field(ax, c, s, t, nu, *, x0=X0):
    """Backdrop of a path panel: the attractors of the score and the noiseless tail."""
    L = len(t)
    k = np.arange(L) / L
    xa = attractors(c, t)
    split = int(np.flatnonzero(xa > 0)[0])
    last = int(np.flatnonzero(nu > 0)[-1])
    ax.axvspan((last + 1) / L, 1.0, color="#efefef", lw=0, zorder=0)
    ax.plot(k[:split + 1], np.zeros(split + 1), color=GREY, lw=LW["thin"], ls=(0, (4, 2)), zorder=1)
    for sign in (1, -1):
        ax.plot(k[split:], sign * xa[split:], color=GREY, lw=LW["thin"], ls=(0, (4, 2)), zorder=1)
    ax.set_xlim(x0, X1)
    ax.set_ylim(-5.2, 5.2)
    ax.set_yticks([-4, -2, 0, 2, 4])
    ax.set_xticks([0.4, 0.6, 0.8, 1.0], ["0.4", "0.6", "0.8", "1"])
    return split, last


def colour_of(x):
    return UP if x > 0 else DOWN


def reference(core, c, s, t, nu, n=1 << 20, seed=7):
    rng = np.random.default_rng(c["seed"] + seed)
    out = []
    for _ in range(n // (1 << 16)):
        p, e, d = core.generate(rng.normal(0, s[0], 1 << 16), rng.normal(size=(1 << 16, len(t))), s, t, nu, c["eta"], 0.0,
                                c["a"], c["variance"])
        out.append(p[:, -1].copy())
    return np.concatenate(out)


def landscape(x, grid, h=0.12, w=None):
    """-ln of a Gaussian kernel density on a grid, by a fine histogram convolved with the kernel."""
    edges = np.linspace(grid[0] - 6 * h, grid[-1] + 6 * h, 4001)
    cnt, _ = np.histogram(x, edges, weights=w)
    mid = 0.5 * (edges[1:] + edges[:-1])
    dx = mid[1] - mid[0]
    ker = np.exp(-0.5 * (np.arange(-int(6 * h / dx), int(6 * h / dx) + 1) * dx / h) ** 2)
    dens = np.convolve(cnt, ker / ker.sum(), mode="same") / (cnt.sum() * dx)
    with np.errstate(divide="ignore"):
        return -np.log(np.interp(grid, mid, dens))


def side_hist(ax, x, colour, ref=None, bins=None, lim=5.2):
    bins = np.linspace(-lim, lim, 53) if bins is None else bins
    ax.hist(x, bins=bins, orientation="horizontal", density=True, color=colour, alpha=0.35, lw=0)
    ax.hist(x, bins=bins, orientation="horizontal", density=True, histtype="step", color=colour, lw=LW["thin"])
    if ref is not None:
        hr, _ = np.histogram(ref, bins=bins, density=True)
        ax.plot(np.r_[hr, hr[-1]], bins, drawstyle="steps-pre", color=INK, lw=LW["thin"], ls=(0, (3, 1.6)))
    ax.set_ylim(-lim, lim)
    ax.set_xticks([])
    ax.tick_params(labelleft=False, left=False)
    for sp in ("bottom", "left"):
        ax.spines[sp].set_visible(sp == "left")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 1 of the set: one call, repeated calls, the chain


def fig_denoising(plt, out, M, numbers):
    core, c, s, t, nu = M
    L = len(t)
    rng = np.random.default_rng(c["seed"] + 101)
    k = np.arange(L)
    pg = Page(plt, 4.95)

    # A: noise schedule
    ax = pg.ax(0.72, 3.02, 2.15, 1.50)
    last = int(np.flatnonzero(nu > 0)[-1])
    ax.axvspan((last + 1) / L, 1.0, color="#efefef", lw=0)
    ax.semilogy(k / L, s[:-1], color=INK, lw=LW["line"], label=r"$\sigma_k$")
    ax.semilogy(k[:last + 1] / L, t[:last + 1], color=BLUE, lw=LW["line"], ls=(0, (4, 1.6)), label=r"$\hat t_k$")
    ax.semilogy(k[:last + 1] / L, np.sqrt(nu[:last + 1]), color=UP, lw=LW["line"], ls=(0, (1, 1.2)), label=r"$\sqrt{\nu_k}$")
    ax.set_xlim(0, 1)
    ax.set_ylim(8e-4, 60)
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1, 10])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("$k/L$", labelpad=2)
    ax.legend(loc="lower left", frameon=False, handlelength=1.9, borderaxespad=0.2, labelspacing=0.25)
    ax.text(0.5 * (1 + (last + 1) / L), 3.0, r"$\nu_k=0$", ha="center", va="center", fontsize=FS["note"], color="#555555",
            linespacing=0.95)
    pg.letter(0.10, 4.68, "A", "Noise schedule")

    # B: one inference call
    axp = pg.ax(3.75, 3.52, 2.60, 1.00)
    axn = pg.ax(3.75, 3.02, 2.60, 0.40)
    split, last = draw_field(axp, c, s, t, nu)
    x0 = rng.normal(0, s[0], 1)
    z = rng.normal(size=(1, L))
    p, e, d = core.generate(x0, z, s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    axp.plot(np.arange(L + 1) / L, p[0], color=INK, lw=LW["line"], zorder=3, clip_on=True)
    axp.plot([1.0], [p[0, -1]], "o", ms=5.5, mfc="white", mec=INK, mew=1.3, zorder=5, clip_on=False)
    axp.set_ylabel("$x_k$", labelpad=0)
    axp.tick_params(labelbottom=False)
    axp.set_yticks([-4, 0, 4])
    axp.text(0.985, 0.90, "$x_L$", transform=axp.transAxes, ha="right", va="top", fontsize=FS["label"])
    noisy = np.flatnonzero(nu > 0)
    axn.axvspan((last + 1) / L, 1.0, color="#efefef", lw=0)
    axn.vlines(noisy / L, 0, z[0, noisy], color=BLUE, lw=0.9)
    axn.axhline(0, color=INK, lw=0.6)
    axn.set_xlim(X0, X1)
    axn.set_ylim(-3.2, 3.2)
    axn.set_yticks([-2, 2])
    axn.set_xticks([0.4, 0.6, 0.8, 1.0], ["0.4", "0.6", "0.8", "1"])
    axn.set_xlabel("$k/L$", labelpad=2)
    axn.set_ylabel(r"$\epsilon_k/\!\sqrt{\nu_k}$", labelpad=0)
    pg.letter(3.08, 4.68, "B", "One inference call")

    # C: repeated calls
    axc = pg.ax(0.72, 0.55, 1.66, 1.55)
    axh = pg.ax(2.47, 0.55, 0.42, 1.55)
    draw_field(axc, c, s, t, nu)
    n = 8
    p, e, d = core.generate(rng.normal(0, s[0], n), rng.normal(size=(n, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    for r in range(n):
        axc.plot(np.arange(L + 1) / L, p[r], color=colour_of(p[r, -1]), lw=LW["thin"], alpha=0.9, zorder=3)
        axc.plot([1.0], [p[r, -1]], "o", ms=4.2, mfc="white", mec=colour_of(p[r, -1]), mew=1.2, zorder=5, clip_on=False)
    axc.set_xlabel("$k/L$", labelpad=2)
    axc.set_ylabel("$x_k$", labelpad=0)
    ref = M_ref(M)
    side_hist(axh, ref, GREY)
    g = np.linspace(-5.2, 5.2, 400)
    axh.plot(np.exp(core.log_density(g, 0.0, c["a"], c["variance"])), g, color=INK, lw=LW["thin"], ls=(0, (3, 1.6)))
    axh.set_xlabel("$p(x_L)$", labelpad=9, loc="left")
    pg.letter(0.10, 2.27, "C", "Repeated calls")

    # D: the chain of terminal points, independent calls
    axd = pg.ax(3.75, 0.55, 2.60, 1.55)
    R = 64
    p, e, d = core.generate(rng.normal(0, s[0], R), rng.normal(size=(R, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    xl = p[:, -1]
    axd.plot(np.arange(1, R + 1), xl, color="#b5b5b5", lw=0.9, zorder=1)
    axd.scatter(np.arange(1, R + 1), xl, s=17, c=[colour_of(v) for v in xl], zorder=3, lw=0)
    axd.set_xlim(0, R + 1)
    axd.set_ylim(-4.2, 4.2)
    axd.set_yticks([-2, 0, 2])
    axd.set_xlabel("$t$", labelpad=2)
    axd.set_ylabel("$x_L$", labelpad=0)
    pg.letter(3.08, 2.27, "D", "Chain of independent calls")

    numbers["denoising"] = {"last_noisy_step": last, "noisy_steps": int(np.count_nonzero(nu)), "split_step": split,
                            "split_progress": split / L, "tail_progress": (last + 1) / L,
                            "reference_upper_share": float(np.mean(ref > 0)),
                            "reference_barrier_occupancy": float(np.mean(np.abs(ref) < 0.4)),
                            "hops_in_64_independent_rounds": int(np.sum(np.diff(np.sign(xl)) != 0))}
    pg.save(out / "fig_si_denoising_chain.pdf")


_REF = {}


def M_ref(M):
    if "x" not in _REF:
        _REF["x"] = reference(*M)
    return _REF["x"]


# ---------------------------------------------------------------------------------------------------------------------
# Figure 2 of the set: the shooting move


def fig_shooting(plt, out, M, numbers):
    core, c, s, t, nu = M
    L = len(t)
    rng = np.random.default_rng(c["seed"] + 202)
    pg = Page(plt, 4.95)
    rhos = [(0.0, RAMP[0]), (0.8, RAMP[1]), (0.98, RAMP[2])]

    # A: one current path, proposals at three correlations from one shoot index
    ax = pg.ax(0.72, 3.02, 1.92, 1.50)
    split, last = draw_field(ax, c, s, t, nu, x0=0.22)
    kshoot = split - 6
    while True:  # a current path that ends in the upper well
        x0 = rng.normal(0, s[0], 1)
        z = rng.normal(size=(1, L))
        p, e, d = core.generate(x0, z, s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
        if p[0, -1] > 1.2 and abs(p[0, kshoot]) < 1.0:
            break
    n = 7
    for rho, col in rhos:
        pp, ep, dp = core.propose(np.repeat(p, n, 0), np.repeat(e, n, 0), np.repeat(d, n, 0), rng.normal(size=(n, L)), kshoot,
                                  rho, s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
        for r in range(n):
            ax.plot(np.arange(kshoot, L + 1) / L, pp[r, kshoot:], color=col, lw=LW["thin"], zorder=3 if rho else 2,
                    label=rf"$\rho={rho:g}$" if r == 0 else None)
    ax.plot(np.arange(L + 1) / L, p[0], color=INK, lw=1.8, zorder=5)
    ax.axvline(kshoot / L, color=INK, lw=0.9, ls=(0, (1, 1.5)), zorder=4)
    ax.text(kshoot / L - 0.012, 4.9, "kept", ha="right", va="top", fontsize=FS["note"], color=INK)
    ax.text(kshoot / L + 0.012, 4.9, "regenerated", ha="left", va="top", fontsize=FS["note"], color=RAMP[2])
    ax.set_xlabel("$j/L$", labelpad=2)
    ax.set_ylabel("$x_j$", labelpad=0)
    ax.legend(loc="center left", frameon=False, handlelength=1.1, borderaxespad=0.0, labelspacing=0.3, ncol=1,
              bbox_to_anchor=(1.03, 0.5), handletextpad=0.4)
    pg.letter(0.10, 4.68, "A", "Shooting from index $k$")

    # B: the joint distribution of the old and the new standardized noise
    ax = pg.ax(4.18, 3.02, 1.50, 1.50)
    rho = 0.8
    xi = rng.normal(size=2500)
    xin = rho * xi + np.sqrt(1 - rho * rho) * rng.normal(size=xi.size)
    ax.scatter(xi, xin, s=3.0, color=RAMP[1], alpha=0.45, lw=0, rasterized=True)
    th = np.linspace(0, 2 * np.pi, 200)
    for r in (1.0, 2.0):  # contours of the bivariate Gaussian with correlation rho
        u, v = r * np.sqrt(1 + rho) * np.cos(th), r * np.sqrt(1 - rho) * np.sin(th)
        ax.plot((u - v) / np.sqrt(2), (u + v) / np.sqrt(2), color=RAMP[2], lw=LW["thin"])
    ax.plot([-3.4, 3.4], [-3.4, 3.4], color=INK, lw=0.9, ls=(0, (4, 2)))
    ax.set_xlim(-3.4, 3.4)
    ax.set_ylim(-3.4, 3.4)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([-2, 0, 2])
    ax.set_aspect("equal")
    ax.set_xlabel(r"$\xi_j$", labelpad=2)
    ax.set_ylabel(r"$\xi'_j$", labelpad=0)
    ax.text(0.04, 0.97, r"$\rho=0.8$", transform=ax.transAxes, ha="left", va="top", fontsize=FS["note"],
            bbox=dict(fc="white", ec="none", pad=1.0, alpha=0.85))
    pg.letter(3.42, 4.68, "B", "Old and new noise")

    # C: probability that the proposal ends in the other well, against the shoot index
    ax = pg.ax(0.72, 0.55, 2.30, 1.55)
    noisy = np.flatnonzero(nu > 0)
    ks = noisy[::3]
    npath = 20000
    x0 = rng.normal(0, s[0], npath)
    p, e, d = core.generate(x0, rng.normal(size=(npath, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    flips = {}
    ax.axvspan((last + 1) / L, 1.0, color="#efefef", lw=0)
    for rho, col in rhos:
        f = []
        for kk in ks:
            pp, _, _ = core.propose(p, e, d, rng.normal(size=(npath, L)), int(kk), rho, s, t, nu, c["eta"], 0.0, c["a"],
                                    c["variance"])
            f.append(np.mean(np.sign(pp[:, -1]) != np.sign(p[:, -1])))
        flips[rho] = np.array(f)
        ax.plot(ks / L, f, color=col, lw=LW["line"])
        ax.text(0.02, f[0] - 0.022, rf"$\rho={rho:g}$", ha="left", va="top", fontsize=FS["note"], color=col if rho else "#4a8fc0")
    ax.axvline(split / L, color=GREY, lw=LW["thin"], ls=(0, (4, 2)))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.56)
    ax.set_yticks([0, 0.25, 0.5])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("$k/L$", labelpad=2)
    ax.set_ylabel(r"$f_\rho(k)$", labelpad=2)
    pg.letter(0.10, 2.27, "C", "Where a shoot changes the well")

    # D: the chain of terminal points under shooting moves without a bias
    axd = pg.ax(3.75, 0.55, 2.12, 1.55)
    axh = pg.ax(5.92, 0.55, 0.42, 1.55)
    Wk, R = c["walkers"], 16384
    x0 = rng.normal(0, s[0], Wk)
    p, e, d = core.generate(x0, rng.normal(size=(Wk, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    term = np.empty((R, Wk))
    nn = len(noisy)
    for r in range(R):
        kk = int(rng.integers(nn))
        p, e, d = core.propose(p, e, d, rng.normal(size=(Wk, L)), kk, c["pcn_correlation"], s, t, nu, c["eta"], 0.0, c["a"],
                               c["variance"])  # no bias: every proposal is accepted
        term[r] = p[:, -1]
    show = 160
    w = int(np.argmax([np.sum(np.diff(np.sign(term[:show, j])) != 0) for j in range(Wk)]))
    xl = term[:show, w]
    axd.plot(np.arange(1, show + 1), xl, color="#b5b5b5", lw=0.9, zorder=1)
    axd.scatter(np.arange(1, show + 1), xl, s=13, c=[colour_of(v) for v in xl], zorder=3, lw=0)
    axd.set_xlim(0, show + 1)
    axd.set_ylim(-4.2, 4.2)
    axd.set_yticks([-2, 0, 2])
    axd.set_xlabel("$t$", labelpad=2)
    axd.set_ylabel("$x_L$", labelpad=0)
    ref = M_ref(M)
    side_hist(axh, term.ravel(), TPS, ref=ref, lim=4.2)
    axh.set_xlabel("$p(x_L)$", labelpad=7)
    pg.letter(3.08, 2.27, "D", "Chain of shooting moves")

    hops = np.sum(np.diff(np.sign(term), axis=0) != 0, axis=0)
    numbers["shooting"] = {"shoot_index_panel_a": int(kshoot), "shoot_progress_panel_a": kshoot / L,
                           "flip_share": {str(r): {"k_over_L": (ks / L).round(4).tolist(), "share": flips[r].round(4).tolist()}
                                          for r in flips},
                           "flip_share_at_k0": {str(r): float(flips[r][0]) for r in flips},
                           "chain_rounds": R, "chain_walkers": Wk,
                           "chain_upper_share_per_walker": np.mean(term > 0, axis=0).round(4).tolist(),
                           "chain_upper_share": float(np.mean(term > 0)),
                           "chain_barrier_occupancy": float(np.mean(np.abs(term) < 0.4)),
                           "reference_upper_share": float(np.mean(ref > 0)),
                           "reference_barrier_occupancy": float(np.mean(np.abs(ref) < 0.4)),
                           "hops_per_1000_rounds": float(1000 * hops.mean() / R),
                           "hops_shown_walker_160_rounds": int(np.sum(np.diff(np.sign(xl)) != 0))}
    pg.save(out / "fig_si_shooting.pdf")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 3 of the set: OPES


def run_opes(M, rounds_adapt, rounds_frozen, seed=303, keep=(16, 128)):
    core, c, s, t, nu = M
    L = len(t)
    rng = np.random.default_rng(c["seed"] + seed)
    Wk = c["walkers"]
    nn = int(np.count_nonzero(nu))
    p, e, d = core.generate(rng.normal(0, s[0], Wk), rng.normal(size=(Wk, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    bank = core.Bank(c)
    total = rounds_adapt + rounds_frozen
    term = np.empty((total, Wk))
    pre = np.zeros((total, Wk))
    acc_all = np.zeros((total, Wk), dtype=bool)
    snaps = {}
    for r in range(total):
        kk = int(rng.integers(nn))
        pp, ep, dp = core.propose(p, e, d, rng.normal(size=(Wk, L)), kk, c["pcn_correlation"], s, t, nu, c["eta"], 0.0, c["a"],
                                  c["variance"])
        dv = bank.bias(pp[:, -1]) - bank.bias(p[:, -1])
        if r == 0:
            dv[:] = 0
        acc = rng.random(Wk) < np.exp(np.minimum(0.0, -dv))
        p[acc], e[acc], d[acc] = pp[acc], ep[acc], dp[acc]
        term[r] = p[:, -1]
        acc_all[r] = acc
        pre[r] = bank.bias(p[:, -1]) if r else 0.0
        if r < rounds_adapt:
            bank.deposit(p[:, -1], pre[r], r)
        if r + 1 in keep or r + 1 == rounds_adapt:
            snaps[r + 1] = bank.snapshot()
    return bank, term, pre, acc_all, snaps


def fig_opes(plt, out, M, numbers):
    from matplotlib.colors import to_rgb

    core, c, s, t, nu = M
    L = len(t)
    pg = Page(plt, 4.95)
    adapt, frozen = 8192, 16384
    marks = (16, 128, 1024)
    bank, term, pre, acc, snaps = run_opes(M, adapt, frozen, keep=marks)
    grid = bank.grid
    ref = M_ref(M)
    lim = 4.2
    g = np.linspace(-lim, lim, 421)
    Fref = landscape(ref, g)
    Fref -= Fref.min()
    kappa = bank.kappa
    tint = lambda strength: tuple(1 - strength * (1 - x) for x in to_rgb(OPES))

    # A: the kernel bank early in the run
    ax = pg.ax(0.72, 3.02, 2.30, 1.50)
    sn = snaps[16]
    ker = sn["heights"] * np.exp(-0.5 * ((grid[:, None] - sn["centers"]) / sn["widths"]) ** 2) / (
        np.sqrt(2 * np.pi) * sn["widths"]) / sn["total_weight"]
    for j in range(ker.shape[1]):
        ax.plot(grid, ker[:, j], color=tint(0.6), lw=1.1)
    ax.plot(grid, sn["P"], color=OPES, lw=1.9)
    ax.plot(sn["centers"], np.zeros(len(sn["centers"])), "|", color=INK, ms=8, mew=1.3, clip_on=False, zorder=5)
    ax.set_xlim(-lim, lim)
    ax.set_ylim(0, None)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_xlabel("$s$", labelpad=2)
    ax.set_ylabel(r"$\hat p_t(s)$", labelpad=2)
    ax.text(0.03, 0.95, "$t=16$", transform=ax.transAxes, ha="left", va="top",
            fontsize=FS["note"], linespacing=1.05)
    pg.letter(0.10, 4.68, "A", "Kernel bank")

    # B: the bias over rounds against its ideal form
    ax = pg.ax(3.75, 3.02, 1.82, 1.50)
    ideal = -kappa * Fref
    ax.plot(g, ideal - ideal.max(), color=INK, lw=LW["line"], ls=(0, (4, 1.8)), label="ideal", zorder=5)
    dev, depth = {}, {}
    for r, strength in zip(marks + (adapt,), (0.25, 0.45, 0.70, 1.0)):
        V = np.interp(g, grid, snaps[r]["V"])
        ax.plot(g, V - V.max(), color=tint(strength), lw=LW["line"], label=f"$t={r}$")
        inside = np.abs(g) < 3.0
        dev[r] = float(np.max(np.abs((V - V.max()) - (ideal - ideal.max()))[inside]))
        depth[r] = float((V - V.max())[np.argmin(np.abs(g))])
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-6.4, 0.4)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([-6, -4, -2, 0])
    ax.set_xlabel("$s$", labelpad=2)
    ax.set_ylabel("$V_t(s)$", labelpad=2)
    ax.legend(loc="center left", frameon=False, handlelength=1.3, borderaxespad=0.0, labelspacing=0.3,
              bbox_to_anchor=(1.03, 0.5), handletextpad=0.5)
    pg.letter(3.08, 4.68, "B", "Bias over rounds")

    # C: terminal points of all walkers without a bias and under the frozen bias
    rng = np.random.default_rng(c["seed"] + 313)
    Wk, show = c["walkers"], 1024
    nn = int(np.count_nonzero(nu))
    p0, e0, d0 = core.generate(rng.normal(0, s[0], Wk), rng.normal(size=(Wk, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    plain = np.empty((show, Wk))
    for r in range(show):
        p0, e0, d0 = core.propose(p0, e0, d0, rng.normal(size=(Wk, L)), int(rng.integers(nn)), c["pcn_correlation"], s, t, nu,
                                  c["eta"], 0.0, c["a"], c["variance"])
        plain[r] = p0[:, -1]
    biased = term[adapt:adapt + show]
    counts = {}
    for i, (x, col, name) in enumerate(((plain, TPS, "no bias"), (biased, OPES, "frozen bias"))):
        axc = pg.ax(0.72 + i * 1.23, 0.55, 1.07, 1.55)
        axc.axhspan(-0.4, 0.4, color="#e6e6e6", lw=0, zorder=0)
        rr = np.repeat(np.arange(1, show + 1), Wk)
        axc.scatter(rr, x.ravel(), s=2.2, color=col, alpha=0.55, lw=0, zorder=3, rasterized=True)
        inb = np.abs(x.ravel()) < 0.4
        axc.scatter(rr[inb], x.ravel()[inb], s=9, color=col, lw=0, zorder=4)
        counts[name] = int(inb.sum())
        axc.set_xlim(0, show)
        axc.set_ylim(-lim, lim)
        axc.set_yticks([-2, 0, 2])
        axc.set_xticks([0, 512, 1024], ["0", "512", "1024" if i else ""])
        axc.set_title("$V=0$" if i == 0 else "$V$", fontsize=FS["note"], pad=3)
        if i:
            axc.tick_params(labelleft=False)
        else:
            axc.set_ylabel("$x_L$", labelpad=0)
    pg.fig.text((0.72 + 1.15) / W, 0.17 / pg.H, "$t$", fontsize=FS["label"], ha="center", va="baseline")
    pg.letter(0.10, 2.42, "C", "Terminal points of the walkers")

    # D: the landscape recovered by the weights
    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    xs = term[adapt:].ravel()
    ws = np.exp(pre[adapt:].ravel())
    Fb = landscape(xs, g)
    Fb -= Fb.min()
    Fr = landscape(xs, g, w=ws)
    Fr -= Fr.min()
    ax.plot(g, Fref, color=INK, lw=LW["line"], ls=(0, (4, 1.8)), label="i.i.d.", zorder=5)
    ax.plot(g, Fb, color=tint(0.45), lw=LW["line"], label="$p_V$")
    ax.plot(g, Fr, color=OPES, lw=LW["line"], label=r"$p_V\,e^{V}$")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.3, 9.5)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([0, 3, 6, 9])
    ax.set_xlabel("$s$", labelpad=2)
    ax.set_ylabel("$F(s)$", labelpad=2)
    ax.legend(loc="upper center", frameon=False, handlelength=1.5, borderaxespad=0.0, labelspacing=0.12,
              bbox_to_anchor=(0.5, 1.02), fontsize=FS["legend"])
    pg.letter(3.08, 2.42, "D", "Landscape from the weights")

    inside = np.abs(g) < 3.0
    barrier = lambda F: float(F[np.argmin(np.abs(g))] - min(F[g > 0].min(), F[g < 0].min()))
    ess = float(ws.sum() ** 2 / (ws * ws).sum())
    numbers["opes"] = {"gamma": float(c["opes_gamma"]), "barrier_parameter": c["opes_barrier"], "adapt_rounds": adapt,
                       "frozen_rounds": frozen, "walkers": c["walkers"],
                       "kernels": {str(r): int(len(snaps[r]["centers"])) for r in snaps},
                       "kernel_widths_final": [float(bank.widths.min()), float(bank.widths.max())],
                       "bias_at_barrier": depth, "ideal_bias_at_barrier": float((ideal - ideal.max())[np.argmin(np.abs(g))]),
                       "bias_deviation_from_ideal_within_3": dev,
                       "barrier_reference": barrier(Fref), "barrier_sampled": barrier(Fb), "barrier_reweighted": barrier(Fr),
                       "reweighted_max_abs_error_within_3": float(np.max(np.abs(Fr - Fref)[inside])),
                       "barrier_occupancy_reference": float(np.mean(np.abs(ref) < 0.4)),
                       "barrier_occupancy_sampled": float(np.mean(np.abs(xs) < 0.4)),
                       "barrier_occupancy_reweighted": float(np.sum(ws * (np.abs(xs) < 0.4)) / ws.sum()),
                       "acceptance_frozen": float(acc[adapt:].mean()), "ess_fraction": ess / len(ws),
                       "hops_per_1000_rounds_frozen": float(1000 * np.sum(np.diff(np.sign(term[adapt:]), axis=0) != 0, axis=0).mean() / frozen),
                       "panel_c_rounds": show, "panel_c_points": show * Wk, "panel_c_barrier_counts": counts}
    pg.save(out / "fig_si_opes.pdf")


# ---------------------------------------------------------------------------------------------------------------------
# Figure 4 of the set: score tempering and replica exchange


def fig_tempering(plt, out, M, numbers):
    from scipy.special import ndtr

    core, c, s, t, nu = M
    L = len(t)
    rng = np.random.default_rng(c["seed"] + 404)
    pg = Page(plt, 4.95)
    lim = 4.2
    g = np.linspace(-lim, lim, 421)
    ref = M_ref(M)
    Fref = landscape(ref, g)
    Fref -= Fref.min()
    gam_show = [(1.0, INK), (0.9, RAMP[1]), (0.8, RAMP[2])]
    n = 1 << 18

    def calls(gamma, n):
        p, e, d = core.generate(rng.normal(0, s[0], n), rng.normal(size=(n, L)), s, t, nu, c["eta"], gamma - 1.0, c["a"],
                                c["variance"])
        return p[:, -1].copy(), core.statistics(e, d, nu)

    # A: landscapes of independent paths of tempered replicas
    ax = pg.ax(0.72, 3.02, 2.30, 1.50)
    occ, width = {}, {}
    for gamma, col in gam_show:
        x, _ = calls(gamma, n)
        F = landscape(x, g)
        ax.plot(g, F - F.min(), color=col, lw=LW["line"], label=rf"$\gamma_i={gamma:g}$")
        occ[gamma] = float(np.mean(np.abs(x) < 0.4))
        width[gamma] = float(np.std(x[x > 0]))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.3, 9.5)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([0, 3, 6, 9])
    ax.set_xlabel("$x_L$", labelpad=2)
    ax.set_ylabel("$F(x_L)$", labelpad=2)
    ax.legend(loc="upper center", frameon=False, handlelength=1.5, borderaxespad=0.0, labelspacing=0.12,
              bbox_to_anchor=(0.5, 1.02))
    pg.letter(0.10, 4.68, "A", "Tempered replicas")

    # B: acceptance of an exchange against the spacing of two replicas
    ax = pg.ax(3.75, 3.02, 2.60, 1.50)
    nb = 1 << 16
    xb, sb = calls(1.0, nb)
    Qbar = float(sb[:, 2].mean())
    dgs = np.array([0.02, 0.04, 0.06, 0.08, 0.10, 0.125, 0.15, 0.175, 0.20, 0.25, 0.30])
    meas, Js = [], []
    for dg in dgs:
        _, sh = calls(1.0 - dg, nb)
        lr = core.exchange_log_ratio(sb, sh, 1.0, 1.0 - dg)
        meas.append(float(np.mean(np.exp(np.minimum(0.0, lr)))))
        Js.append(float(-lr.mean()))
    dd = np.linspace(0, 0.31, 200)
    ax.plot(dd, 2 * ndtr(-dd * np.sqrt(Qbar / 2)), color=COMP, lw=LW["line"], label="theory")
    ax.plot(dgs, meas, "o", ms=5, mfc="white", mec=INK, mew=1.3, label="measured", zorder=4)
    dstar = np.sqrt(2.0 / Qbar)
    ax.plot([dstar, dstar], [0, 2 * ndtr(-1.0)], color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax.plot([0, dstar], [2 * ndtr(-1.0)] * 2, color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax.text(dstar + 0.006, 0.03, r"$K_\star=1$", ha="left", va="bottom", fontsize=FS["note"], color="#555555")
    ax.set_xlim(0, 0.31)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 0.1, 0.2, 0.3])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel(r"$\Delta\gamma$", labelpad=2)
    ax.set_ylabel(r"$\langle a\rangle$", labelpad=2)
    ax.legend(loc="upper right", frameon=False, handlelength=1.5, borderaxespad=0.0, labelspacing=0.15)
    pg.letter(3.08, 4.68, "B", "Exchange against spacing")

    # C, D: a ladder with exchange, no bias
    gammas = np.array(c["gammas"])
    G, Wk, R = len(gammas), c["walkers"], 16384
    P, E, D = [], [], []
    for gm in gammas:
        v = core.generate(rng.normal(0, s[0], Wk), rng.normal(size=(Wk, L)), s, t, nu, c["eta"], gm - 1.0, c["a"], c["variance"])
        P.append(v[0]); E.append(v[1]); D.append(v[2])
    P, E, D = np.array(P), np.array(E), np.array(D)
    labels = np.arange(G * Wk).reshape(G, Wk)
    where = np.zeros((R + 1, G * Wk), dtype=np.int8)
    where[0, labels.ravel()] = np.repeat(np.arange(G), Wk)
    base = np.empty((R, Wk))
    nn = int(np.count_nonzero(nu))
    att = np.zeros(G - 1)
    okc = np.zeros(G - 1)
    active = nu > 0
    for r in range(R):
        kk = int(rng.integers(nn))
        for i, gm in enumerate(gammas):
            P[i], E[i], D[i] = core.propose(P[i], E[i], D[i], rng.normal(size=(Wk, L)), kk, c["pcn_correlation"], s, t, nu,
                                            c["eta"], gm - 1.0, c["a"], c["variance"])
        st = core.statistics(E, D, nu)
        for i in range(r % 2, G - 1, 2):
            j = i + 1
            for wi, wj in zip(rng.permutation(Wk), rng.permutation(Wk)):
                lr = float(core.exchange_log_ratio(st[i, wi], st[j, wj], gammas[i], gammas[j]))
                att[i] += 1
                if rng.random() < np.exp(min(0.0, lr)):
                    okc[i] += 1
                    # the path keeps its noises; they are re-expressed on the receiving replica by keeping eps and d
                    for arr in (P, E, D, st):
                        tmp = arr[i, wi].copy(); arr[i, wi] = arr[j, wj]; arr[j, wj] = tmp
                    labels[i, wi], labels[j, wj] = labels[j, wj], labels[i, wi]
        where[r + 1, labels.ravel()] = np.repeat(np.arange(G), Wk)
        base[r] = P[0, :, -1]

    ax = pg.ax(0.72, 0.55, 2.30, 1.55)
    show = 100
    trips = [np.sum(np.abs(np.diff(where[:show, j].astype(int)))) for j in range(G * Wk)]
    wsel = int(np.argmax(trips))
    for y in range(G):
        ax.axhline(y, color="#dddddd", lw=0.7, zorder=0)
    ax.step(np.arange(show + 1), where[:show + 1, wsel], where="post", color=COMP, lw=LW["line"])
    ax.plot(np.arange(show + 1), where[:show + 1, wsel], "o", ms=2.6, color=COMP, lw=0)
    ax.set_xlim(0, show)
    ax.set_ylim(G - 1 + 0.3, -0.3)
    ax.set_yticks(range(G), [f"{gm:g}" for gm in gammas])
    ax.set_xticks([0, 25, 50, 75, 100])
    ax.set_xlabel("$t$", labelpad=2)
    ax.set_ylabel(r"$\gamma_i$", labelpad=2)
    pg.letter(0.10, 2.27, "C", "One path on the ladder")

    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    Fb = landscape(base.ravel(), g)
    Fb -= Fb.min()
    ax.plot(g, Fref, color=INK, lw=LW["line"], ls=(0, (4, 1.8)), label="i.i.d.", zorder=5)
    ax.plot(g, Fb, color=COMP, lw=LW["line"], label=r"$\gamma_0=1$")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.3, 9.5)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([0, 3, 6, 9])
    ax.set_xlabel("$x_L$", labelpad=2)
    ax.set_ylabel("$F(x_L)$", labelpad=2)
    ax.legend(loc="upper center", frameon=False, handlelength=1.5, borderaxespad=0.0, labelspacing=0.12,
              bbox_to_anchor=(0.5, 1.02))
    pg.letter(3.08, 2.27, "D", "Base replica")

    inside = np.abs(g) < 3.0
    numbers["tempering"] = {"barrier_occupancy": occ, "well_width": width,
                            "occupancy_ratio_0.8": occ[0.8] / occ[1.0], "width_ratio_0.8": width[0.8] / width[1.0],
                            "Qbar_base": Qbar, "noisy_steps": int(np.count_nonzero(nu)),
                            "spacing_at_Kstar_1": float(dstar), "acceptance_theory_Kstar_1": float(2 * ndtr(-1.0)),
                            "spacings": dgs.tolist(), "measured_acceptance": meas,
                            "theory_acceptance": (2 * ndtr(-dgs * np.sqrt(Qbar / 2))).tolist(),
                            "theory_acceptance_from_measured_J": (2 * ndtr(-np.sqrt(np.array(Js) / 2))).tolist(),
                            "ladder": gammas.tolist(), "ladder_rounds": R, "ladder_walkers_per_replica": Wk,
                            "ladder_pair_acceptance": (okc / att).tolist(),
                            "base_upper_share": float(np.mean(base > 0)),
                            "base_barrier_occupancy": float(np.mean(np.abs(base) < 0.4)),
                            "reference_barrier_occupancy": float(np.mean(np.abs(ref) < 0.4)),
                            "base_max_abs_error_within_3": float(np.max(np.abs(Fb - Fref)[inside])),
                            "shown_path_replica_changes_100_rounds": int(np.sum(np.diff(where[:show + 1, wsel].astype(int)) != 0)),
                            "round_trips_per_1000_rounds": float(np.mean([_round_trips(where[:, j], G) for j in range(G * Wk)]) * 1000 / R),
                            "base_hops_per_1000_rounds": float(1000 * np.sum(np.diff(np.sign(base), axis=0) != 0, axis=0).mean() / R)}
    pg.save(out / "fig_si_tempering.pdf")


# ---------------------------------------------------------------------------------------------------------------------
# Diffusion-model foundations on the double well (30 Nov 2026: the user asked for the SI to teach how a diffusion
# model works before the Boltz-2 sampler is described)


def denoiser(x, sg, a, v):
    q = v + sg * sg
    return (v / q) * x + (a * sg * sg / q) * np.tanh(a * x / q)


def fig_diffusion(plt, out, M, numbers):
    from scipy.special import ndtr

    core, c, s, t, nu = M
    a, v = c["a"], c["variance"]
    L = len(t)
    rng = np.random.default_rng(c["seed"] + 505)
    pg = Page(plt, 4.95)
    levels = [0.0, 0.5, 1.0, 2.0, 4.0]
    cols = ["#08306b", "#2171b5", "#4292c6", "#6baed6", "#a6cbe3"]
    x = np.linspace(-9, 9, 901)

    # A: noised densities
    ax = pg.ax(0.72, 3.02, 2.30, 1.50)
    for sg, col in zip(levels, cols):
        ax.plot(x, np.exp(core.log_density(x, sg, a, v)), color=col, lw=LW["line"], label=rf"$\sigma={sg:g}$")
    ax.set_xlim(-8, 8)
    ax.set_ylim(0, 0.30)
    ax.set_xticks([-8, -4, 0, 4, 8])
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("$x$", labelpad=2)
    ax.set_ylabel(r"$p_\sigma(x)$", labelpad=2)
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.0, labelspacing=0.12,
              bbox_to_anchor=(1.03, 1.04))
    pg.letter(0.10, 4.68, "A", "Noised densities")

    # B: the ideal denoiser, the mean of the clean sample given the noised one
    ax = pg.ax(3.75, 3.02, 2.60, 1.50)
    for sg, col in zip(levels, cols):
        ax.plot(x, denoiser(x, sg, a, v), color=col, lw=LW["line"])
    for y in (-a, a):
        ax.axhline(y, color=GREY, lw=0.9, ls=(0, (1, 1.5)), zorder=0)
    ax.set_xlim(-8, 8)
    ax.set_ylim(-3.6, 3.6)
    ax.set_xticks([-8, -4, 0, 4, 8])
    ax.set_yticks([-2, 0, 2], [r"$-a$", "0", r"$a$"])
    ax.set_xlabel("$x$", labelpad=2)
    ax.set_ylabel(r"$D(x,\sigma)$", labelpad=0)
    ax.text(0.03, 0.95, r"$\sigma=0$", transform=ax.transAxes, ha="left", va="top", fontsize=FS["note"], color=cols[0])
    ax.text(0.97, 0.05, r"$\sigma=4$", transform=ax.transAxes, ha="right", va="bottom", fontsize=FS["note"], color="#4a8fc0")
    pg.letter(3.08, 4.68, "B", "Denoiser")

    # C: flow lines of the probability-flow ODE dx/dsigma = (x - D)/sigma, started at quantiles of p_sigma0
    ax = pg.ax(0.72, 0.55, 2.30, 1.55)
    sig0, n = 4.0, 26
    grid = np.linspace(-14, 14, 20001)
    q0 = v + sig0 * sig0
    cdf = 0.5 * ndtr((grid - a) / np.sqrt(q0)) + 0.5 * ndtr((grid + a) / np.sqrt(q0))
    xs = np.interp((np.arange(n) + 0.5) / n, cdf, grid)
    sg = np.r_[np.geomspace(sig0, 1e-3, 4000), 0.0]
    traj = np.empty((len(sg), n))
    traj[0] = xs
    for i in range(len(sg) - 1):  # Heun steps
        h = sg[i + 1] - sg[i]
        f1 = (traj[i] - denoiser(traj[i], sg[i], a, v)) / sg[i]
        xe = traj[i] + h * f1
        f2 = (xe - denoiser(xe, sg[i + 1], a, v)) / sg[i + 1] if sg[i + 1] > 0 else f1
        traj[i + 1] = traj[i] + 0.5 * h * (f1 + f2)
    for j in range(n):
        ax.plot(sg, traj[:, j], color=colour_of(traj[-1, j]), lw=1.0, alpha=0.9)
    split = np.sqrt(a * a - v)
    xa = np.full(len(sg), a)
    for _ in range(400):
        xa = a * np.tanh(a * xa / (v + sg * sg))
    xa[sg >= split] = 0.0
    ax.plot(sg[sg >= split], 0 * sg[sg >= split], color=INK, lw=LW["thin"], ls=(0, (4, 2)), zorder=5)
    for sign in (1, -1):
        ax.plot(sg[sg < split], sign * xa[sg < split], color=INK, lw=LW["thin"], ls=(0, (4, 2)), zorder=5)
    ax.set_xlim(sig0, 0)
    ax.set_ylim(-9, 9)
    ax.set_xticks([4, 3, 2, 1, 0])
    ax.set_yticks([-8, -4, 0, 4, 8])
    ax.set_xlabel(r"$\sigma$", labelpad=2)
    ax.set_ylabel("$x$", labelpad=0)
    pg.letter(0.10, 2.27, "C", "Probability-flow ODE")

    # D: terminal distributions of the stochastic sampler at the exact and at the shipped settings
    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    nn = 1 << 19
    res = {}
    for name, eta, lam in (("exact", 1.0, 1.0), ("shipped", c["eta"], c["noise_scale"])):
        cc = dict(c, noise_scale=lam)
        s1, t1, nu1 = core.schedule(cc)
        pth, _, _ = core.generate(rng.normal(0, s1[0], nn), rng.normal(size=(nn, L)), s1, t1, nu1, eta, 0.0, a, v)
        res[name] = pth[:, -1].copy()
        if name == "exact":  # the states at intermediate levels against the noised densities
            ks_stat = {}
            for k in (60, 100, 139):
                xk = np.sort(pth[:, k])
                qk = v + s1[k] ** 2
                th = 0.5 * ndtr((xk - a) / np.sqrt(qk)) + 0.5 * ndtr((xk + a) / np.sqrt(qk))
                ks_stat[k] = {"sigma": float(s1[k]), "cdf_distance": float(np.max(np.abs(th - (np.arange(nn) + 0.5) / nn)))}
    bins = np.linspace(-4.5, 4.5, 121)
    g = np.linspace(-4.5, 4.5, 500)
    ax.hist(res["exact"], bins=bins, density=True, color="#bdbdbd", lw=0, label=r"$\eta=1$")
    ax.hist(res["shipped"], bins=bins, density=True, histtype="step", color=BLUE, lw=LW["line"],
            label=r"$\eta=1.5$")
    ax.plot(g, np.exp(core.log_density(g, 0.0, a, v)), color=INK, lw=LW["line"], ls=(0, (4, 1.8)), label="$p_0$")
    ax.set_xlim(-4.5, 4.5)
    ax.set_ylim(0, 0.62)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([0, 0.2, 0.4, 0.6])
    ax.set_xlabel("$x_L$", labelpad=2)
    ax.set_ylabel("$p(x_L)$", labelpad=2)
    hd, lb = ax.get_legend_handles_labels()
    ax.legend([hd[2], hd[0], hd[1]], [lb[2], lb[0], lb[1]], loc="upper center", frameon=False, handlelength=1.4,
              borderaxespad=0.0, labelspacing=0.12, bbox_to_anchor=(0.5, 1.05), fontsize=FS["legend"])
    pg.letter(3.08, 2.27, "D", "Stochastic sampler")

    width = lambda z: float(np.std(z[z > 0]))
    numbers["diffusion"] = {"a": a, "v": v, "split_sigma": float(split), "levels": levels,
                            "data_well_width": float(np.sqrt(v)),
                            "exact": {"well_width": width(res["exact"]), "upper_share": float(np.mean(res["exact"] > 0)),
                                      "barrier_occupancy": float(np.mean(np.abs(res["exact"]) < 0.4)),
                                      "variance_ratio": width(res["exact"]) ** 2 / v, "intermediate_levels": ks_stat},
                            "shipped": {"well_width": width(res["shipped"]), "upper_share": float(np.mean(res["shipped"] > 0)),
                                        "barrier_occupancy": float(np.mean(np.abs(res["shipped"]) < 0.4)),
                                        "variance_ratio": width(res["shipped"]) ** 2 / v},
                            "data_barrier_occupancy": float(ndtr((0.4 - a) / np.sqrt(v)) - ndtr((-0.4 - a) / np.sqrt(v))),
                            "ode_upper_share": float(np.mean(traj[-1] > 0)), "samples": nn}
    pg.save(out / "fig_si_diffusion.pdf")


# ---------------------------------------------------------------------------------------------------------------------
# Ladder spacing: the Gaussian law of the exchange exponent, the acceptance, and round trips on a d-fold double well


def ladder_run(M, d, gammas, rounds, Wk, seed, scheme="alternate", local="shoot"):
    """A ladder of replicas on d independent copies of the double well, without a bias.

    scheme: "alternate" sweeps even and odd pairs in turn, "random" draws the parity of each sweep.
    local: "shoot" is the shooting move of the paper (always accepted without a bias), "fresh" regenerates every path.
    Returns pair acceptances, round trips per walker and round, and the exchange exponents of pair (0, 1).
    """
    core, c, s, t, nu = M
    L = len(t)
    rng = np.random.default_rng(c["seed"] + seed)
    G = len(gammas)
    n = Wk * d
    nn = int(np.count_nonzero(nu))

    def fresh(gm):
        return core.generate(rng.normal(0, s[0], n), rng.normal(size=(n, L)), s, t, nu, c["eta"], gm - 1.0, c["a"], c["variance"])

    P, E, D = [], [], []
    for gm in gammas:
        v_ = fresh(gm)
        P.append(v_[0]); E.append(v_[1]); D.append(v_[2])
    P, E, D = np.array(P), np.array(E), np.array(D)
    where = np.repeat(np.arange(G), Wk)  # replica of each walker label
    labels = np.arange(G * Wk).reshape(G, Wk)
    state = np.zeros(G * Wk, dtype=np.int8)  # 0: last touched the base replica, 1: last touched the hottest replica
    state[labels[-1]] = 1
    trips = 0
    att, okc = np.zeros(G - 1), np.zeros(G - 1)
    expo = []
    for r in range(rounds):
        if local == "shoot":
            kk = int(rng.integers(nn))
            for i, gm in enumerate(gammas):
                P[i], E[i], D[i] = core.propose(P[i], E[i], D[i], rng.normal(size=(n, L)), kk, c["pcn_correlation"], s, t, nu,
                                                c["eta"], gm - 1.0, c["a"], c["variance"])
        else:
            for i, gm in enumerate(gammas):
                P[i], E[i], D[i] = fresh(gm)
        st = core.statistics(E, D, nu).reshape(G, Wk, d, 3).sum(axis=2)
        parity = r % 2 if scheme == "alternate" else int(rng.integers(2))
        for i in range(parity, G - 1, 2):
            j = i + 1
            for wi, wj in zip(rng.permutation(Wk), rng.permutation(Wk)):
                lr = float(core.exchange_log_ratio(st[i, wi], st[j, wj], gammas[i], gammas[j]))
                att[i] += 1
                if i == 0 and len(expo) < 200000:
                    expo.append(lr)
                if rng.random() < np.exp(min(0.0, lr)):
                    okc[i] += 1
                    a0, a1, b0, b1 = wi * d, (wi + 1) * d, wj * d, (wj + 1) * d
                    for arr in (P, E, D):
                        tmp = arr[i, a0:a1].copy(); arr[i, a0:a1] = arr[j, b0:b1]; arr[j, b0:b1] = tmp
                    tmp = st[i, wi].copy(); st[i, wi] = st[j, wj]; st[j, wj] = tmp
                    labels[i, wi], labels[j, wj] = labels[j, wj], labels[i, wi]
        top, bot = labels[-1], labels[0]
        state[top] = 1
        back = bot[state[bot] == 1]
        trips += len(back)
        state[back] = 0
    return {"acceptance": (okc / np.maximum(att, 1)).tolist(), "trips_per_walker_round": trips / (rounds * G * Wk),
            "trips": int(trips), "exponents": np.array(expo)}


def trip_time(acc, scheme="alternate"):
    """Expected rounds per round trip of one walker (Syed et al., J. R. Stat. Soc. B 84, 321 (2022), Theorem 1)."""
    acc = np.asarray(acc, dtype=float)
    N = len(acc)
    ineff = float(np.sum((1 - acc) / acc))
    return 2 * (N + 1) * ((1 if scheme == "alternate" else N) + ineff)


def fig_ladder(plt, out, M, numbers):
    from scipy.special import erfc, ndtr
    from scipy.optimize import minimize_scalar

    core, c, s, t, nu = M
    L = len(t)
    rng = np.random.default_rng(c["seed"] + 606)
    pg = Page(plt, 4.95)
    d, Wk, span = 32, 4, 0.2
    # Q of the d-fold model from independent paths of the base replica
    nb = 1 << 16
    p_, e_, d_ = core.generate(rng.normal(0, s[0], nb), rng.normal(size=(nb, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
    Q1 = float(core.statistics(e_, d_, nu)[:, 2].mean())
    Qd = d * Q1
    pairs = [3, 4, 5, 6, 7, 8, 11]
    cache = out / "ladder_runs.json"  # the simulations take about an hour; a replot reads them from here
    if cache.exists():
        runs = {int(k_): v_ for k_, v_ in json.loads(cache.read_text()).items()}
        expo5 = ladder_run(M, d, np.linspace(1.0, 1.0 - span, 6), 4000, Wk, 705, scheme="alternate", local="fresh")["exponents"]
    else:
        runs = {}
        for N in pairs:
            gam = np.linspace(1.0, 1.0 - span, N + 1)
            K = 0.5 * (span / N) ** 2 * Qd
            a_th = float(erfc(np.sqrt(K / 2)))
            rounds = int(max(6000, 60 * trip_time([a_th] * N)))
            runs[N] = {"K": K, "a_theory": a_th, "rounds": rounds}
            for key, scheme, local, frac in (("alt_fresh", "alternate", "fresh", 1.0), ("rand_fresh", "random", "fresh", 2.0),
                                             ("alt_shoot", "alternate", "shoot", 1.0)):
                rr = int(rounds * frac)
                out_ = ladder_run(M, d, gam, rr, Wk, 700 + N, scheme=scheme, local=local)
                ex = out_.pop("exponents")
                out_["rounds"] = rr
                runs[N][key] = out_
                if key == "alt_fresh" and N == 5:
                    expo5 = ex
            print("ladder", N, round(K, 3), {k: round(1 / runs[N][k]["trips_per_walker_round"], 1) for k in ("alt_fresh", "rand_fresh", "alt_shoot")},
                  "theory", round(trip_time([a_th] * N), 1), round(trip_time([a_th] * N, "random"), 1), flush=True)

        cache.write_text(json.dumps({str(k_): v_ for k_, v_ in runs.items()}, indent=1, default=float) + "\n")
    # A: the exchange exponent of one pair against its Gaussian model
    ax = pg.ax(0.72, 3.02, 2.30, 1.50)
    J = float(-expo5.mean())
    lim = (-J - 4.2 * np.sqrt(2 * J), -J + 4.2 * np.sqrt(2 * J))
    ax.hist(expo5, bins=np.linspace(*lim, 61), density=True, color="#e3cf9f", lw=0)
    gx = np.linspace(*lim, 400)
    ax.plot(gx, np.exp(-(gx + J) ** 2 / (4 * J)) / np.sqrt(4 * np.pi * J), color=COMP, lw=LW["line"])
    ax.axvline(0, color=INK, lw=0.9, ls=(0, (1, 1.5)))
    ax.set_xlim(*lim)
    ax.set_ylim(0, None)
    ax.set_xlabel(r"$\Delta\ell_{ij}$", labelpad=2)
    ax.set_ylabel(r"$p(\Delta\ell_{ij})$", labelpad=2)
    ax.text(0.03, 0.95, r"$\mathcal{N}(-J,\,2J)$", transform=ax.transAxes, ha="left", va="top", fontsize=FS["note"], color=COMP)
    pg.letter(0.10, 4.68, "A", "Exchange exponent")

    # B: acceptance against the divergence per pair
    ax = pg.ax(3.75, 3.02, 2.60, 1.50)
    Kg = np.linspace(0, 3.4, 300)
    ax.plot(Kg, erfc(np.sqrt(Kg / 2)), color=COMP, lw=LW["line"], label=r"$2\Phi(-\sqrt{K})$")
    Ks = np.array([runs[N]["K"] for N in pairs])
    am = np.array([np.mean(runs[N]["alt_fresh"]["acceptance"]) for N in pairs])
    ax.plot(Ks, am, "o", ms=5, mfc="white", mec=INK, mew=1.3, label="measured", zorder=4)
    ax.plot([1, 1], [0, erfc(np.sqrt(0.5))], color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax.plot([0, 1], [erfc(np.sqrt(0.5))] * 2, color=GREY, lw=0.9, ls=(0, (1, 1.5)))
    ax.set_xlim(0, 3.4)
    ax.set_ylim(0, 1.02)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("$K$", labelpad=2)
    ax.set_ylabel(r"$\langle a\rangle$", labelpad=2)
    ax.legend(loc="upper right", frameon=False, handlelength=1.5, borderaxespad=0.0, labelspacing=0.15)
    pg.letter(3.08, 4.68, "B", "Acceptance of an exchange")

    # C: rounds per round trip against the number of pairs
    ax = pg.ax(0.72, 0.55, 2.30, 1.55)
    Ng = np.linspace(2.6, 11.6, 200)
    Kc = 0.5 * (span / Ng) ** 2 * Qd
    ac = erfc(np.sqrt(Kc / 2))
    ax.plot(Ng, 2 * (Ng + 1) * (1 + Ng * (1 - ac) / ac), color=COMP, lw=LW["line"])
    ax.plot(Ng, 2 * (Ng + 1) * (Ng + Ng * (1 - ac) / ac), color=GREY, lw=LW["line"])
    series = (("alt_fresh", "o", COMP, "alternating"), ("rand_fresh", "s", "#555555", "random"),
              ("alt_shoot", "^", OPES, "shooting"))
    for key, mk, col, lab in series:
        T = np.array([1 / runs[N][key]["trips_per_walker_round"] for N in pairs])
        ax.plot(pairs, T, mk, ms=5, mfc="white", mec=col, mew=1.3, label=lab, zorder=4)
    ax.set_yscale("log")
    ax.set_xlim(2.5, 11.7)
    ax.set_ylim(100, 2500)
    ax.set_xticks([3, 5, 7, 9, 11])
    ax.set_yticks([100, 300, 1000], ["100", "300", "1000"])
    ax.set_xlabel("$N$", labelpad=2)
    ax.set_ylabel("$T$", labelpad=2)
    ax.legend(loc="upper center", frameon=False, handlelength=0.8, borderaxespad=0.0, labelspacing=0.12, handletextpad=0.3,
              bbox_to_anchor=(0.52, 1.04), fontsize=FS["legend"])
    pg.letter(0.10, 2.27, "C", "Round trips on the ladder")

    # D: round trips per regenerated path against the divergence per pair, long ladders
    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    Kg = np.linspace(0.08, 3.4, 400)
    ag = erfc(np.sqrt(Kg / 2))
    alt = Kg * ag / (1 - ag)
    rnd = Kg * ag
    ax.plot(Kg, alt / alt.max(), color=COMP, lw=LW["line"], label="alternating")
    ax.plot(Kg, rnd / rnd.max(), color=GREY, lw=LW["line"], label="random")
    ax.axvline(1.0, color=INK, lw=0.9, ls=(0, (1, 1.5)))
    ax.text(1.04, 0.07, r"$K_\star=1$", ha="left", va="bottom", fontsize=FS["note"])
    ax.set_xlim(0, 3.4)
    ax.set_ylim(0, 1.08)
    ax.set_xticks([0, 1, 2, 3])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_xlabel("$K$", labelpad=2)
    ax.set_ylabel(r"$T_{\min}/T$", labelpad=2)
    ax.legend(loc="lower right", frameon=False, handlelength=1.5, borderaxespad=0.2, labelspacing=0.15)
    pg.letter(3.08, 2.27, "D", "Choice of the spacing")

    f_alt = lambda K: -K * erfc(np.sqrt(K / 2)) / (1 - erfc(np.sqrt(K / 2)))
    f_rnd = lambda K: -K * erfc(np.sqrt(K / 2))
    o_alt = minimize_scalar(f_alt, bounds=(0.05, 4), method="bounded")
    o_rnd = minimize_scalar(f_rnd, bounds=(0.05, 4), method="bounded")
    numbers["ladder"] = {"d": d, "walkers_per_replica": Wk, "span": span, "Q_one_copy": Q1, "Q_d": Qd,
                         "pair_J_measured_N5": J, "pair_K_N5": runs[5]["K"],
                         "exponent_variance_over_2J_N5": float(expo5.var() / (2 * J)),
                         "mean_exp_exponent_N5": float(np.mean(np.exp(expo5))),
                         "runs": {str(N): runs[N] for N in pairs},
                         "rounds_per_trip": {str(N): {k: 1 / runs[N][k]["trips_per_walker_round"] for k in ("alt_fresh", "rand_fresh", "alt_shoot")}
                                             | {"theory_alt_measured_acc": trip_time(runs[N]["alt_fresh"]["acceptance"]),
                                                "theory_rand_measured_acc": trip_time(runs[N]["rand_fresh"]["acceptance"], "random"),
                                                "theory_alt_shoot_measured_acc": trip_time(runs[N]["alt_shoot"]["acceptance"]),
                                                "theory_alt": trip_time([runs[N]["a_theory"]] * N),
                                                "theory_rand": trip_time([runs[N]["a_theory"]] * N, "random")} for N in pairs},
                         "optimum_alternating": {"K": float(o_alt.x), "acceptance": float(erfc(np.sqrt(o_alt.x / 2))),
                                                 "efficiency_at_K1_relative": float(f_alt(1.0) / o_alt.fun)},
                         "optimum_random": {"K": float(o_rnd.x), "acceptance": float(erfc(np.sqrt(o_rnd.x / 2))),
                                            "efficiency_at_K1_relative": float(f_rnd(1.0) / o_rnd.fun)},
                         "acceptance_at_K1": float(erfc(np.sqrt(0.5)))}
    pg.save(out / "fig_si_ladder.pdf")


# ---------------------------------------------------------------------------------------------------------------------
# Landscape estimation: weights, kernel estimate, the error of a bin and the probability of a region


def frozen_bank(M, out, adapt=8192):
    """Bias grid of the OPES run of fig_opes after `adapt` rounds (cached)."""
    cache = out / f"opes_bank_{adapt}.npz"
    if cache.exists():
        z = np.load(cache)
        return z["grid"], z["V"]
    bank, *_ = run_opes(M, adapt, 0, keep=())
    np.savez(cache, grid=bank.grid, V=bank.V)
    return bank.grid, bank.V


def grid_surface(x, w, edges, sk=2.0):
    """Kernel estimate on a grid as in the SI: weighted histogram smoothed by a Gaussian of `sk` bins; n_eff per bin."""
    nb = len(edges) - 1
    idx = np.clip(np.digitize(x, edges) - 1, 0, nb - 1)
    ok = (x >= edges[0]) & (x < edges[-1])
    h1 = np.bincount(idx[ok], weights=w[ok], minlength=nb)
    h2 = np.bincount(idx[ok], weights=w[ok] ** 2, minlength=nb)
    r = np.arange(-int(4 * sk), int(4 * sk) + 1)
    k = np.exp(-0.5 * (r / sk) ** 2)
    A = np.convolve(h1, k, mode="same")
    A2 = np.convolve(h2, k * k, mode="same")
    with np.errstate(divide="ignore", invalid="ignore"):
        F = -np.log(A)
        neff = A * A / A2
    return F, neff


def fig_estimation(plt, out, M, numbers):
    core, c, s, t, nu = M
    L = len(t)
    rng = np.random.default_rng(c["seed"] + 808)
    pg = Page(plt, 4.95)
    bgrid, V = frozen_bank(M, out)
    bias = lambda x: np.interp(x, bgrid, V, left=-c["opes_barrier"], right=-c["opes_barrier"])
    Wk, T, burn, R = c["walkers"], 1024, 64, 48
    nn = int(np.count_nonzero(nu))
    edges = np.linspace(-4.0, 4.0, 81)
    mid = 0.5 * (edges[1:] + edges[:-1])
    ref = M_ref(M)
    Fref, _ = grid_surface(ref, np.ones(len(ref)), edges)
    Fref -= np.nanmin(Fref)
    inside = np.abs(mid) < 3.0

    def chain():
        p_, e_, d_ = core.generate(rng.normal(0, s[0], Wk), rng.normal(size=(Wk, L)), s, t, nu, c["eta"], 0.0, c["a"], c["variance"])
        xs = np.empty((T, Wk))
        for r in range(burn + T):
            pp, ep, dp = core.propose(p_, e_, d_, rng.normal(size=(Wk, L)), int(rng.integers(nn)), c["pcn_correlation"], s, t, nu,
                                      c["eta"], 0.0, c["a"], c["variance"])
            acc = rng.random(Wk) < np.exp(np.minimum(0.0, -(bias(pp[:, -1]) - bias(p_[:, -1]))))
            p_[acc], e_[acc], d_[acc] = pp[acc], ep[acc], dp[acc]
            if r >= burn:
                xs[r - burn] = p_[:, -1]
        return xs

    def surface(xs, ws):
        F, ne = grid_surface(xs, ws, edges)
        b0 = int(np.nanargmin(np.where(np.isfinite(F), F, np.inf)))
        return F - F[b0], ne, b0

    Fs, sig_f, sig_b, pR_b, pR_i, pU_b = [], [], [], [], [], []
    first = None
    for rep_ in range(R):
        xs = chain()
        ws = np.exp(bias(xs))
        F, ne, b0 = surface(xs.ravel(), ws.ravel())
        Fs.append(F)
        sig_f.append(np.sqrt(1.0 / ne + 1.0 / ne[b0]))
        # block bootstrap over 20 blocks of rounds, 20 surfaces, as in the SI
        blocks = np.array_split(np.arange(T), 20)
        boot = []
        for _ in range(20):
            rows = np.concatenate([blocks[i] for i in rng.integers(20, size=20)])
            boot.append(surface(xs[rows].ravel(), ws[rows].ravel())[0])
        sig_b.append(np.nanstd(np.array(boot), axis=0, ddof=1))
        pR_b.append(float(np.sum(ws * (np.abs(xs) < 0.4)) / ws.sum()))
        xi = ref[rng.integers(len(ref), size=T * Wk)]
        pR_i.append(float(np.mean(np.abs(xi) < 0.4)))
        if first is None:
            first = (xs.copy(), ws.copy(), F.copy(), sig_b[-1].copy(), ne.copy())
    Fs, sig_f, sig_b = np.array(Fs), np.array(sig_f), np.array(sig_b)
    err = np.sqrt(np.nanmean((Fs - Fref) ** 2, axis=0))
    pR_true = float(np.mean(np.abs(ref) < 0.4))

    # A: the samples of one run before and after their weights, against the density of independent calls
    ax = pg.ax(0.72, 3.02, 2.30, 1.50)
    xs, ws, F1, sb1, ne1 = first
    hb = np.linspace(-4, 4, 81)
    hm = 0.5 * (hb[1:] + hb[:-1])
    raw, _ = np.histogram(xs.ravel(), hb, density=True)
    rew, _ = np.histogram(xs.ravel(), hb, weights=ws.ravel(), density=True)
    rf, _ = np.histogram(ref, hb, density=True)
    ax.plot(hm, raw, drawstyle="steps-mid", color=tuple(1 - 0.45 * (1 - v_) for v_ in __import__("matplotlib").colors.to_rgb(OPES)),
            lw=LW["line"], label="$p_V$")
    ax.plot(hm, rew, drawstyle="steps-mid", color=OPES, lw=LW["line"], label=r"$p_V\,e^{V}$")
    ax.plot(hm, rf, color=INK, lw=LW["thin"], ls=(0, (4, 1.8)), label="i.i.d.")
    ax.set_yscale("log")
    ax.set_xlim(-4, 4)
    ax.set_ylim(2e-4, 60)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([1e-3, 1e-2, 1e-1, 1])
    ax.set_xlabel("$s$", labelpad=2)
    ax.set_ylabel("$p(s)$", labelpad=2)
    ax.legend(loc="upper center", frameon=False, handlelength=1.3, borderaxespad=0.0, labelspacing=0.1, ncol=1,
              bbox_to_anchor=(0.5, 1.06), fontsize=FS["legend"])
    pg.letter(0.10, 4.68, "A", "Samples and weights")

    # B: the kernel estimate of one run with its error, against the reference
    ax = pg.ax(3.75, 3.02, 2.60, 1.50)
    sg = np.maximum(np.sqrt(1.0 / ne1 + 1.0 / np.nanmax(ne1)), sb1)
    ax.fill_between(mid, F1 - sg, F1 + sg, color=OPES, alpha=0.25, lw=0)
    ax.plot(mid, F1, color=OPES, lw=LW["line"], label=r"$\hat F\pm\sigma$")
    ax.plot(mid, Fref, color=INK, lw=LW["line"], ls=(0, (4, 1.8)), label="i.i.d.")
    ax.set_xlim(-4, 4)
    ax.set_ylim(-0.4, 9.5)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([0, 3, 6, 9])
    ax.set_xlabel("$s$", labelpad=2)
    ax.set_ylabel("$F(s)$", labelpad=2)
    ax.legend(loc="upper center", frameon=False, handlelength=1.5, borderaxespad=0.0, labelspacing=0.12,
              bbox_to_anchor=(0.5, 1.03), fontsize=FS["legend"])
    pg.letter(3.08, 4.68, "B", "Kernel estimate")

    # C: the error of each bin, three ways
    ax = pg.ax(0.72, 0.55, 2.30, 1.55)
    ax.plot(mid[inside], err[inside], color=INK, lw=LW["line"])
    ax.plot(mid[inside], np.nanmean(sig_f, axis=0)[inside], color=GREY, lw=LW["line"], ls=(0, (4, 1.8)))
    ax.plot(mid[inside], np.nanmean(sig_b, axis=0)[inside], color=OPES, lw=LW["line"])
    ax.set_xlim(-3, 3)
    ax.set_ylim(0, 0.36)
    ax.set_xticks([-2, 0, 2])
    ax.set_yticks([0, 0.1, 0.2, 0.3])
    ax.set_xlabel("$s$", labelpad=2)
    ax.set_ylabel(r"$\sigma(s)$", labelpad=2)
    ax.text(-2.9, 0.345, "actual", ha="left", va="top", fontsize=FS["note"], color=INK)
    ax.text(-2.9, 0.300, "bootstrap", ha="left", va="top", fontsize=FS["note"], color=OPES)
    ax.text(2.9, 0.345, r"$n_{\rm eff}^{-1/2}$", ha="right", va="top", fontsize=FS["note"], color="#666666")
    pg.letter(0.10, 2.27, "C", "Error of a bin")

    # D: the probability of the barrier region from biased and from independent samples
    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    bins = np.linspace(0, 3.2e-3, 33)
    ax.hist(np.array(pR_i), bins=bins, color=IID, alpha=0.55, lw=0, label="i.i.d.")
    ax.hist(np.array(pR_b), bins=bins, color=OPES, alpha=0.65, lw=0, label=r"$p_V\,e^{V}$")
    ax.axvline(pR_true, color=INK, lw=LW["thin"], ls=(0, (4, 1.8)))
    ax.set_xlim(0, 3.2e-3)
    ax.set_xticks([0, 1e-3, 2e-3, 3e-3], ["0", "0.001", "0.002", "0.003"])
    ax.set_xlabel(r"$\hat p(|s|<0.4)$", labelpad=2)
    ax.set_ylabel("runs", labelpad=2)
    ax.legend(loc="upper right", frameon=False, handlelength=1.2, borderaxespad=0.0, labelspacing=0.15, fontsize=FS["legend"])
    pg.letter(3.08, 2.27, "D", "Probability of a rare region")

    numbers["estimation"] = {"repeats": R, "walkers": Wk, "rounds": T, "samples_per_run": T * Wk, "bins": len(mid), "bin_width": float(mid[1] - mid[0]),
                             "kernel_bins": 2.0, "bias_frozen_at_round": 8192,
                             "kish_fraction_mean": float(np.mean([np.sum(np.exp(bias(chain_x))) ** 2 / (chain_x.size * np.sum(np.exp(2 * bias(chain_x)))) for chain_x in [xs]])),
                             "error_at_barrier": {"actual": float(err[np.argmin(np.abs(mid))]),
                                                  "neff_formula": float(np.nanmean(sig_f, axis=0)[np.argmin(np.abs(mid))]),
                                                  "block_bootstrap": float(np.nanmean(sig_b, axis=0)[np.argmin(np.abs(mid))])},
                             "mean_ratio_actual_over_formula_within_3": float(np.nanmean((err / np.nanmean(sig_f, axis=0))[inside])),
                             "mean_ratio_actual_over_bootstrap_within_3": float(np.nanmean((err / np.nanmean(sig_b, axis=0))[inside])),
                             "p_region_true": pR_true,
                             "p_region_biased": {"mean": float(np.mean(pR_b)), "sd": float(np.std(pR_b, ddof=1))},
                             "p_region_independent": {"mean": float(np.mean(pR_i)), "sd": float(np.std(pR_i, ddof=1)),
                                                      "binomial_sd": float(np.sqrt(pR_true * (1 - pR_true) / (T * Wk)))},
                             "variance_reduction": float(np.var(pR_i, ddof=1) / np.var(pR_b, ddof=1))}
    pg.save(out / "fig_si_estimation.pdf")


def _round_trips(track, G):
    """Number of passages from the base replica to the hottest replica and back."""
    n, state = 0, 0
    for v in track:
        if state == 0 and v == G - 1:
            state = 1
        elif state == 1 and v == 0:
            state, n = 0, n + 1
    return n


FIGS = {"diffusion": (fig_diffusion, "fig_si_diffusion.pdf"),
        "denoising": (fig_denoising, "fig_si_denoising_chain.pdf"), "shooting": (fig_shooting, "fig_si_shooting.pdf"),
        "opes": (fig_opes, "fig_si_opes.pdf"), "tempering": (fig_tempering, "fig_si_tempering.pdf"),
        "ladder": (fig_ladder, "fig_si_ladder.pdf"), "estimation": (fig_estimation, "fig_si_estimation.pdf")}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--paper-figures", type=Path, default=None, help="copy the PDFs there once they are checked")
    ap.add_argument("--only", choices=sorted(FIGS), action="append")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    plt = setup()
    M = model()
    numbers_path = a.out / "numbers.json"
    numbers = json.loads(numbers_path.read_text()) if numbers_path.exists() else {}
    for name in a.only or list(FIGS):
        FIGS[name][0](plt, a.out, M, numbers)
        plt.close("all")
        print("wrote", a.out / FIGS[name][1], flush=True)
        numbers_path.write_text(json.dumps(numbers, indent=1, default=float) + "\n")
    if a.paper_figures:
        for name in a.only or list(FIGS):
            shutil.copy2(a.out / FIGS[name][1], a.paper_figures / FIGS[name][1])
            print("copied to", a.paper_figures / FIGS[name][1])


if __name__ == "__main__":
    main()

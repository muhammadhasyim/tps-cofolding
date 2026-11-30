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
        if title:
            self.fig.text((x + 0.24) / W, y / self.H, title, fontsize=FS["title"], va="baseline", ha="left", color=INK)

    def save(self, path):
        self.fig.savefig(path)
        self.fig.savefig(path.with_suffix(".png"), dpi=170)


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
    ax.set_xlabel("step $k/L$", labelpad=2)
    ax.set_ylabel("noise level", labelpad=2)
    ax.legend(loc="lower left", frameon=False, handlelength=1.9, borderaxespad=0.2, labelspacing=0.25)
    ax.text(0.5 * (1 + (last + 1) / L), 3.0, "no\nnoise", ha="center", va="center", fontsize=FS["note"], color="#555555",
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
    axn.set_xlabel("step $k/L$", labelpad=2)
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
    axc.set_xlabel("step $k/L$", labelpad=2)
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
    axd.set_xlabel("round $t$", labelpad=2)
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
    ax.set_xlabel("step $j/L$", labelpad=2)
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
    ax.set_xlabel(r"current $\xi_j$", labelpad=2)
    ax.set_ylabel(r"proposed $\xi'_j$", labelpad=0)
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
    ax.text(split / L + 0.10, 0.535, "wells\nseparate", ha="left", va="top", fontsize=FS["note"], color="#555555",
            linespacing=0.95)
    ax.annotate("", xy=(split / L + 0.008, 0.44), xytext=(split / L + 0.095, 0.47),
                arrowprops=dict(arrowstyle="-", color="#555555", lw=0.8))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 0.56)
    ax.set_yticks([0, 0.25, 0.5])
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "1"])
    ax.set_xlabel("shoot index $k/L$", labelpad=2)
    ax.set_ylabel("share ending in\nthe other well", labelpad=2, linespacing=1.0)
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
    axd.set_xlabel("round $t$", labelpad=2)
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
    ax.set_xlabel("$s=x_L$", labelpad=2)
    ax.set_ylabel(r"estimate $\hat p_t(s)$", labelpad=2)
    ax.text(0.03, 0.95, f"round 16\n{len(sn['centers'])} kernels", transform=ax.transAxes, ha="left", va="top",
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
    ax.set_xlabel("$s=x_L$", labelpad=2)
    ax.set_ylabel("bias $V_t(s)$", labelpad=2)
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
        axc.set_title(f"{name}\n{counts[name]} at the barrier", fontsize=FS["note"], pad=3, linespacing=1.0)
        if i:
            axc.tick_params(labelleft=False)
        else:
            axc.set_ylabel("$x_L$", labelpad=0)
    pg.fig.text((0.72 + 1.15) / W, 0.17 / pg.H, "round $t$", fontsize=FS["label"], ha="center", va="baseline")
    pg.letter(0.10, 2.42, "C", "Terminal points of the walkers")

    # D: the landscape recovered by the weights
    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    xs = term[adapt:].ravel()
    ws = np.exp(pre[adapt:].ravel())
    Fb = landscape(xs, g)
    Fb -= Fb.min()
    Fr = landscape(xs, g, w=ws)
    Fr -= Fr.min()
    ax.plot(g, Fref, color=INK, lw=LW["line"], ls=(0, (4, 1.8)), label="independent calls", zorder=5)
    ax.plot(g, Fb, color=tint(0.45), lw=LW["line"], label="sampled under $V$")
    ax.plot(g, Fr, color=OPES, lw=LW["line"], label="reweighted by $e^{V}$")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.3, 9.5)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([0, 3, 6, 9])
    ax.set_xlabel("$s=x_L$", labelpad=2)
    ax.set_ylabel(r"$-\ln p(s)$", labelpad=2)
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
    ax.set_ylabel(r"$-\ln p(x_L)$", labelpad=2)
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
    ax.set_xlabel(r"spacing $\Delta\gamma$", labelpad=2)
    ax.set_ylabel("mean acceptance", labelpad=2)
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
    ax.set_xlabel("round $t$", labelpad=2)
    ax.set_ylabel(r"replica $\gamma_i$", labelpad=2)
    pg.letter(0.10, 2.27, "C", "One path on the ladder")

    ax = pg.ax(3.75, 0.55, 2.60, 1.55)
    Fb = landscape(base.ravel(), g)
    Fb -= Fb.min()
    ax.plot(g, Fref, color=INK, lw=LW["line"], ls=(0, (4, 1.8)), label="independent calls", zorder=5)
    ax.plot(g, Fb, color=COMP, lw=LW["line"], label="base replica with exchange")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-0.3, 9.5)
    ax.set_xticks([-4, -2, 0, 2, 4])
    ax.set_yticks([0, 3, 6, 9])
    ax.set_xlabel("$x_L$", labelpad=2)
    ax.set_ylabel(r"$-\ln p(x_L)$", labelpad=2)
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


def _round_trips(track, G):
    """Number of passages from the base replica to the hottest replica and back."""
    n, state = 0, 0
    for v in track:
        if state == 0 and v == G - 1:
            state = 1
        elif state == 1 and v == 0:
            state, n = 0, n + 1
    return n


FIGS = {"denoising": (fig_denoising, "fig_si_denoising_chain.pdf"), "shooting": (fig_shooting, "fig_si_shooting.pdf"),
        "opes": (fig_opes, "fig_si_opes.pdf"), "tempering": (fig_tempering, "fig_si_tempering.pdf")}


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

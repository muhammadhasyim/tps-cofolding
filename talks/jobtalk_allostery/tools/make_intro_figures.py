#!/usr/bin/env python3
"""Toy figures for the OPES and replica-exchange introduction slides (slides 51-53).

    <worktree default env python> tools/make_intro_figures.py   ->   figures/intro/opes_kNN.png, pt_kNN.png

A one-dimensional double well F(s) = 6 (1 - s^2)^2 (k_B T = 1, a 6 k_B T barrier) sampled by overdamped Langevin
dynamics. OPES: well-tempered MetaD-mode OPES as in Algorithm 3 (kernels of height exp(V/kT) at the committed CV
every `pace` steps, bandwidth from the running variance, V = (1 - 1/gamma) log(P/Z + eps)), simulated for real.
Replica exchange: Metropolis sampling at temperatures T_i = T_0 / beta_i with even/odd neighbour swaps. One PNG per
click on a fixed canvas, alpha background.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

OUT = Path(__file__).resolve().parents[1] / "figures/intro"
INK, TEAL, CRIM, ORANGE, GREY = "#26332a", "#1b6b7a", "#bf0040", "#e08a1e", "#9aa3a8"
plt.rcParams.update({"font.size": 13, "font.family": "sans-serif", "axes.linewidth": 0.9, "axes.edgecolor": INK,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "text.color": INK})
S = np.linspace(-1.9, 1.9, 600)


def F(s):
    return 6.0 * (1.0 - s ** 2) ** 2


def dF(s):
    return -24.0 * s * (1.0 - s ** 2)


def alpha_png(path: Path) -> None:
    a = np.asarray(Image.open(path).convert("RGB")).astype(float) / 255.0
    al = 1.0 - a.min(axis=2)
    safe = np.where(al > 1e-3, al, 1.0)[..., None]
    rgb = np.where(al[..., None] > 1e-3, (a - (1.0 - safe)) / safe, 0.0)
    Image.fromarray((np.dstack([np.clip(rgb, 0, 1), al]) * 255).round().astype(np.uint8), "RGBA").save(path)


def save(fig, name: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / name
    fig.savefig(p, dpi=200, facecolor="white")
    plt.close(fig)
    alpha_png(p)


# ------------------------------------------------------------------ OPES (well-tempered, MetaD mode), simulated
def run_opes(steps=60000, gamma=8.0, pace=50, dt=2e-3, seed=3, kT=1.0, delta=8.0):
    rng = np.random.default_rng(seed)
    x = -1.0
    centers, sigmas, heights = [], [], []
    mean = var = 0.0
    n = 0
    eps = np.exp(-delta / (1 - 1 / gamma))
    kappa = 1 - 1 / gamma

    def bias_and_P(s):
        if not centers:
            return np.zeros_like(s), None
        c, sg, h = map(np.array, (centers, sigmas, heights))
        G = np.exp(-0.5 * ((s[..., None] - c) / sg) ** 2) * h
        P = G.sum(-1) / h.sum() / (sg.mean() * np.sqrt(2 * np.pi))
        return P

    def V_of(s):
        if not centers:
            return np.zeros_like(s)
        P = bias_and_P(s)
        grid = np.linspace(-1.9, 1.9, 400)
        Z = np.trapz(bias_and_P(grid), grid)
        return kappa * kT * np.log(P / Z + eps)

    traj, snaps = [], {}
    for t in range(1, steps + 1):
        # force from F plus the gradient of the current bias
        h_ = 1e-3
        fb = -(V_of(np.array([x + h_]))[0] - V_of(np.array([x - h_]))[0]) / (2 * h_) if centers else 0.0
        x += (-dF(x) + fb) * dt + np.sqrt(2 * kT * dt) * rng.normal()
        n += 1
        d = x - mean; mean += d / n; var += d * (x - mean)
        traj.append(x)
        if t % pace == 0:
            sg = max(1.06 * np.sqrt(var / max(n - 1, 2)) * n ** (-0.2), 0.12)  # Silverman, floored
            v = float(V_of(np.array([x]))[0])
            hgt = np.exp(v / kT)
            # kernel compression: merge into a close kernel
            j = next((i for i, c in enumerate(centers) if abs(x - c) < sigmas[i]), None)
            if j is None:
                centers.append(x); sigmas.append(sg); heights.append(hgt)
            else:
                w0, w1 = heights[j], hgt
                centers[j] = (w0 * centers[j] + w1 * x) / (w0 + w1); heights[j] = w0 + w1
        if t in (steps // 12, steps):
            snaps[t] = (list(centers), list(sigmas), list(heights))
    return np.array(traj), V_of, bias_and_P, snaps, centers, heights, kappa, kT


def opes_frames() -> None:
    traj, V_of, P_of, snaps, centers, heights, kappa, kT = run_opes()
    # an unbiased run for the first frame (stays in the left well)
    rng = np.random.default_rng(1)
    x, un = -1.0, []
    for _ in range(len(traj)):
        x += -dF(x) * 2e-3 + np.sqrt(2 * 2e-3) * rng.normal(); un.append(x)
    un = np.array(un)
    grid = np.linspace(-1.9, 1.9, 500)
    P = P_of(grid)
    Z = np.trapz(P, grid)
    Fhat = -np.log(P / Z + 1e-12)
    Fhat -= np.nanmin(Fhat[np.abs(grid) < 1.3])
    Vg = V_of(grid)
    Fb = F(grid) + Vg
    Fb -= Fb.min()
    tt = np.arange(len(traj))
    for k in range(4):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.0, 1.15]})
        a.set_xlim(-1.9, 1.9); a.set_ylim(-1.5, 13); a.set_xlabel("collective variable $s$"); a.set_ylabel(r"$F/k_BT$")
        b.set_xlim(0, len(traj)); b.set_ylim(-1.9, 1.9); b.set_xlabel("sampling round"); b.set_ylabel("$s$ of the sample")
        for ax in (a, b):
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        a.plot(S, F(S), color=TEAL, lw=2.6, label="free energy $F(s)$")
        if k <= 1:
            b.plot(tt[::40], un[::40], color=GREY, lw=1.1)
            b.text(0.5, 0.88, "without a bias: stuck in one well", transform=b.transAxes, ha="center", color=INK, fontsize=12)
        if k >= 1:
            a.plot(grid, np.minimum(Fhat, 13), color=ORANGE, lw=2.2, ls="--", label=r"estimate from the kernels $-\log\widehat P$")
            for c, h in zip(centers[::3], heights[::3]):
                a.plot([c, c], [-1.2, -0.3], color=ORANGE, lw=1.0, alpha=0.6)
        if k >= 2:
            a.plot(grid, Vg - Vg.min() - 1.5 if False else Vg - Vg.max() + 6.0, color=CRIM, lw=2.4, label="bias $V(s)$")
        if k >= 3:
            a.plot(grid, Fb, color=INK, lw=2.4, label="biased surface $F+V$")
        if k >= 4 or k >= 2:
            b.plot(tt[::40], traj[::40], color=CRIM if k >= 3 else GREY, lw=1.1)
            b.text(0.5, 0.88, "with the learned bias: both wells, many crossings" if k >= 3 else "bias being built", transform=b.transAxes,
                   ha="center", color=INK, fontsize=12)
        a.legend(frameon=False, fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, 1.02))
        fig.tight_layout(pad=0.6)
        save(fig, f"opes_k{k:02d}.png")
    n_cross = int(np.sum(np.diff(np.sign(traj[::40])) != 0))
    print("opes toy: crossings (sampled every 40):", n_cross, " unbiased:", int(np.sum(np.diff(np.sign(un[::40])) != 0)))


# ------------------------------------------------------------------ replica exchange on the same well
def run_pt(temps, steps=40000, seed=5, step=0.25, exch=20):
    rng = np.random.default_rng(seed)
    R = len(temps)
    x = np.full(R, -1.0)
    slot = np.arange(R)               # slot[r] = replica index at rung r
    tr = np.zeros((steps, R))          # position of the replica currently at rung r
    who = np.zeros((steps, R), dtype=int)
    swaps = []
    for t in range(steps):
        for r in range(R):
            i = slot[r]; y = x[i] + step * rng.normal()
            if np.log(rng.random()) < -(F(y) - F(x[i])) / temps[r]:
                x[i] = y
        if t % exch == 0:
            for r in range(t // exch % 2, R - 1, 2):
                i, j = slot[r], slot[r + 1]
                la = (1 / temps[r] - 1 / temps[r + 1]) * (F(x[i]) - F(x[j]))
                if np.log(rng.random()) < la:
                    slot[r], slot[r + 1] = j, i; swaps.append((t, r))
        tr[t] = x[slot]; who[t] = slot
    return tr, who, swaps


def pt_frames() -> None:
    temps = np.array([1.0, 1.7, 2.9, 5.0])
    tr, who, swaps = run_pt(temps)
    tr0, _, _ = run_pt(temps[:1], seed=5)
    cols = [TEAL, "#4f9a6a", ORANGE, CRIM]
    W, st = 4000, 4                  # a window of the run, thinned for the picture
    tt = np.arange(0, W, st)
    base = tr[:W:st, 0]; solo = tr0[:W:st, 0]; hot = tr[:W:st, 3]
    for k in range(4):
        fig, (a, b) = plt.subplots(1, 2, figsize=(10.4, 3.9), gridspec_kw={"width_ratios": [1.0, 1.15]})
        a.set_xlim(-1.9, 1.9); a.set_ylim(-0.4, 6.6); a.set_xlabel("collective variable $s$"); a.set_ylabel(r"$F(s)/k_BT_i$ at rung $i$")
        b.set_xlim(0, W); b.set_ylim(-1.9, 2.7); b.set_xlabel("sampling round"); b.set_ylabel("$s$ at the base rung" if k != 1 else "$s$")
        for ax in (a, b):
            ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
        shown = [0] if k == 0 else list(range(len(temps)))
        for r in shown:
            a.plot(S, F(S) / temps[r], color=cols[r], lw=2.6 if r == 0 else 2.0,
                   label=(f"rung {r}: $T_0/\\beta_{r}$, $\\beta_{r}$={1 / temps[r]:.2f}") if r else "rung 0: base law, $\\beta_0$=1")
        a.legend(frameon=False, fontsize=10.5, loc="upper center", bbox_to_anchor=(0.5, 1.03))
        if k == 0:
            b.plot(tt, solo, color=TEAL, lw=1.0)
            b.text(0.5, 0.93, "base rung alone: stuck in one well", transform=b.transAxes, ha="center", fontsize=12)
        if k == 1:
            b.plot(tt, solo, color=TEAL, lw=1.0, alpha=0.5)
            b.plot(tt, hot, color=CRIM, lw=0.9)
            b.text(0.5, 0.93, "the hottest rung (red) crosses freely", transform=b.transAxes, ha="center", fontsize=12)
        if k >= 2:
            b.plot(tt, base, color=INK, lw=1.0)
            b.text(0.5, 0.93, "with swaps the base rung visits both wells" if k == 2 else "red lines: crossings of the base rung",
                   transform=b.transAxes, ha="center", fontsize=12)
        if k == 3:
            sg = np.sign(base); idx = np.where(np.diff(sg) != 0)[0]
            [b.axvline(tt[i], color=CRIM, lw=0.8, alpha=0.55) for i in idx]
        fig.tight_layout(pad=0.6)
        save(fig, f"pt_k{k:02d}.png")
    c = lambda y: int(np.sum(np.diff(np.sign(y)) != 0))
    print("pt toy window", W, "rounds: base-rung crossings with swaps", c(base), "without", c(solo))


if __name__ == "__main__":
    opes_frames()
    pt_frames()

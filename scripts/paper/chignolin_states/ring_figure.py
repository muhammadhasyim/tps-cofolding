"""Figure: chignolin with the Tyr2-Trp9 ring distance as a coordinate (10 Nov 2026).

For each biased cell, the section of its own landscape through state 2 and the misfolded hairpin: -ln p on
(Asp3 N-Gly7 O, ring distance) of the samples with Asp3 N-Thr8 O between 5.5 and 7.5 A (the strip that holds both),
with the paper's weights and a Gaussian kernel of 0.25 A (two bins), supported where the kernel holds five effective
samples, zeroed at the minimum of state 2. Marks: the two minima (the lowest supported point of the state-2 region,
rings within 6.5 A at Asp3 N-Gly7 O of 4-5.6 A, and of the misfolded region, rings beyond 7.5 A below 3.5 A) and the
highest point of the lowest pass between them. White dots: the independent draws in the strip. Last panel: AMARO energy of the scored structures of the strip against the ring distance.

    source /scratch/mh7373/texlive/env.sh
    PYTHONPATH=src:. nice pixi run python scripts/paper/chignolin_states/ring_figure.py [--out PAPER/figures]

Writes ``fig_chignolin_ring.pdf`` and ``ring_section.json`` (the numbers) to
``outputs/analysis/chignolin_ring_20261110`` and copies the PDF to ``--out``.
"""
import argparse
import heapq
import json
import shutil
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.paper.chignolin_states.ring_coordinate import OUT

BIASED = ("opes_metad", "opes_explore", "composite_metad", "composite_explore")
NAME = {"opes_metad": "OPES MetaD", "opes_explore": "OPES Explore", "composite_metad": "Composite MetaD",
        "composite_explore": "Composite Explore"}
BIN = 0.125
XE, RE = np.arange(2.0, 7.0 + BIN / 2, BIN), np.arange(3.0, 14.0 + BIN / 2, BIN)
SIG = 2.0  # bins
STRIP = (5.5, 7.5)  # Asp3 N-Thr8 O, A
BOX = {"2": ((4.0, 5.6), (3.0, 6.5)), "m": ((2.0, 3.5), (7.5, 14.0))}  # (Asp3 N-Gly7 O, ring distance) of the two states
CAP = 12.0
N8 = [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b]


def section(m: str) -> dict:
    z = np.load(OUT / f"samples_{m}.npz")
    has = np.isfinite(z["lw"])
    ok = has & (z["N3_O8"] > STRIP[0]) & (z["N3_O8"] < STRIP[1])
    top = z["lw"][has].max()
    wr = np.exp(z["lw"][ok] - top)
    wtot = np.exp(z["lw"][has] - top).sum()
    x, r = z["N3_O7"][ok], z["ring_dist"][ok]
    hist = lambda w=None: np.histogram2d(x, r, bins=[XE, RE], weights=w)[0]
    # kernel-effective samples as in the paper's surfaces: (sum w k)^2 / sum w^2 k^2, at most sum k
    num = gaussian_filter(hist(wr), SIG, mode="constant") * 2 * np.pi * SIG ** 2
    den = gaussian_filter(hist(wr ** 2), SIG / np.sqrt(2), mode="constant") * np.pi * SIG ** 2
    cnt = gaussian_filter(hist(), SIG, mode="constant") * 2 * np.pi * SIG ** 2
    with np.errstate(all="ignore"):
        ess = np.clip(np.nan_to_num(np.where(den > 1e-280, num ** 2 / den, 0.0), posinf=0.0), 0.0, cnt)
        F = -np.log(gaussian_filter(hist(wr / wtot), SIG, mode="constant") / BIN ** 2)
    sup = np.isfinite(F) & (ess >= (0.3 if m == "iid" else 5.0))
    return {"F": np.where(sup, F, np.nan), "ess": ess, "x": x, "r": r, "n": int(ok.sum())}


def cen(q) -> tuple:
    return float(XE[q[0]] + BIN / 2), float(RE[q[1]] + BIN / 2)


def inside(F, p) -> bool:
    return 0 <= p[0] < F.shape[0] and 0 <= p[1] < F.shape[1] and np.isfinite(F[p])


def lowest_in(F, box) -> tuple:
    """The lowest supported voxel of a region."""
    (x0, x1), (r0, r1) = box
    xc, rc = 0.5 * (XE[1:] + XE[:-1]), 0.5 * (RE[1:] + RE[:-1])
    G = np.where(((xc >= x0) & (xc <= x1))[:, None] & ((rc >= r0) & (rc <= r1))[None], F, np.nan)
    return tuple(int(v) for v in np.unravel_index(np.nanargmin(G), G.shape))


def lowest_pass(F, src, dst):
    """(level, voxel) of the highest point on the lowest path between two voxels; (inf, None) if they do not connect."""
    best = np.full(F.shape, np.inf)
    best[src] = F[src]
    prev, heap = {}, [(F[src], src)]
    while heap:
        lev, q = heapq.heappop(heap)
        if q == dst:
            break
        if lev > best[q]:
            continue
        for a, b in N8:
            p = (q[0] + a, q[1] + b)
            if inside(F, p) and max(lev, F[p]) < best[p]:
                best[p] = max(lev, F[p])
                prev[p] = q
                heapq.heappush(heap, (best[p], p))
    if dst not in prev:
        return float("inf"), None
    path = [dst]
    while path[-1] != src:
        path.append(prev[path[-1]])
    k = max(path, key=lambda p: F[p])
    return float(F[k]), k


def basin(F, q, level) -> np.ndarray:
    """The supported voxels joined to ``q`` below ``level``."""
    from scipy.ndimage import label

    lab, _ = label(np.isfinite(F) & (F <= level), structure=np.ones((3, 3), dtype=int))
    return lab == lab[q]


def numbers() -> dict:
    out = {}
    for m in ("iid",) + BIASED:
        S = section(m)
        F = S["F"]
        q2, qm = lowest_in(F, BOX["2"]), lowest_in(F, BOX["m"])
        lev, sad = lowest_pass(F, q2, qm)
        out[m] = {"samples_in_strip": S["n"], "state2": {"xy": cen(q2), "F": float(F[q2]), "ess": float(S["ess"][q2])},
                  "m": {"xy": cen(qm), "F": float(F[qm]), "ess": float(S["ess"][qm])},
                  "pass": {"xy": None if sad is None else cen(sad), "F": lev},
                  "m_above_state2": float(F[qm] - F[q2]), "depth_of_m": lev - float(F[qm]), "depth_of_state2": lev - float(F[q2])}
    (OUT / "ring_section.json").write_text(json.dumps(out, indent=1, default=float))
    return out


def figure(out: Path | None) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import patheffects as pe
    from matplotlib.colors import LinearSegmentedColormap

    from scripts.paper import case_figure_draw as C

    C.style(plt)
    num = numbers()
    cmap = LinearSegmentedColormap.from_list("fes_soft", ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"])
    W, H = C.PAGE_W, 2.1
    fig = plt.figure(figsize=(W, H))
    left, bottom, top, pw, gap = 0.42, 0.50, 0.20, 1.05, 0.07
    ph = H - bottom - top
    xc, rc = 0.5 * (XE[1:] + XE[:-1]), 0.5 * (RE[1:] + RE[:-1])
    iid = section("iid")
    ylim = (3.6, 13.0)
    pcm = None
    for k, m in enumerate(BIASED):
        ax = fig.add_axes([(left + k * (pw + gap)) / W, bottom / H, pw / W, ph / H])
        S, n = section(m), num[m]
        G = S["F"] - n["state2"]["F"]
        pcm = ax.contourf(xc, rc, np.clip(G, 0.0, CAP).T, levels=np.linspace(-0.01, CAP, 49), cmap=cmap, vmin=0, vmax=CAP)
        pcm.set_rasterized(True)
        pcm.set_edgecolor("face")
        ax.contour(xc, rc, G.T, levels=np.arange(2, CAP, 2), colors="white", linewidths=0.3, alpha=0.7)
        # the basin of m up to its pass (to 3 above its minimum where the pass is higher or the well stands alone),
        # outlined: on the OPES MetaD surface it lies above the colour scale
        qm = (int(np.digitize(n["m"]["xy"][0], XE) - 1), int(np.digitize(n["m"]["xy"][1], RE) - 1))
        B = basin(S["F"], qm, n["m"]["F"] + min(n["depth_of_m"], 3.0) - 0.05)
        ax.contour(xc, rc, B.T.astype(float), levels=[0.5], colors=[C.INK], linewidths=0.55, linestyles=[(0, (2.2, 1.3))], zorder=5)
        ax.plot(iid["x"], iid["r"], "o", ms=1.9, mfc="white", mec=C.INK, mew=0.35, ls="none", zorder=6)
        C.glyph(ax, *n["state2"]["xy"], "state", "2", size=C.FS["glyph"] - 0.8)
        C.glyph(ax, *n["m"]["xy"], "state", "m", size=C.FS["glyph"] - 0.8)
        if n["pass"]["xy"] is not None:
            C.glyph(ax, *n["pass"]["xy"], "ts", size=C.FS["glyph"] - 1.6)
        note = rf"m $+{n['m_above_state2']:.1f}$" + (rf", $\ddagger$ $+{n['depth_of_m']:.1f}$" if np.isfinite(n["depth_of_m"]) else "")
        ax.set_xlabel(note, fontsize=C.FS["legend"], labelpad=1.0)
        ax.set_title(NAME[m], fontsize=C.FS["label"], pad=2.5)
        ax.set_xlim(2.4, 5.6)
        ax.set_ylim(*ylim)
        ax.set_xticks([3, 4, 5])
        ax.tick_params(labelsize=C.FS["tick"], pad=1.5, labelleft=(k == 0))
        if k == 0:
            ax.set_ylabel("Tyr2–Trp9 ring distance (Å)", fontsize=C.FS["label"], labelpad=1.5)
    fig.text((left + 2 * pw + 1.5 * gap) / W, 0.02, "Asp3 N–Gly7 O (Å)", ha="center", va="bottom", fontsize=C.FS["label"])
    cax = fig.add_axes([(left + 4 * pw + 3 * gap + 0.05) / W, bottom / H, 0.05 / W, ph / H])
    cb = fig.colorbar(pcm, cax=cax)
    cb.set_ticks([0, CAP / 2, CAP])
    cb.ax.tick_params(labelsize=C.FS["cbar"], length=1.5, pad=1)
    cb.outline.set_linewidth(0.4)
    cb.set_label(r"$F_\theta$ above state 2", fontsize=C.FS["cbar"], labelpad=1.5)
    # AMARO energy of the scored structures of the strip against the ring distance (same vertical axis)
    A = np.load(OUT / "amaro_with_ring.npz")
    sel = np.isfinite(A["U_kcal"]) & (A["y"] > STRIP[0]) & (A["y"] < STRIP[1]) & (A["x"] < 5.6)
    r, U = A["ring"][sel], A["U_kcal"][sel]
    x0 = left + 4 * pw + 3 * gap + 0.05 + 0.05 + 0.42
    ae = fig.add_axes([x0 / W, bottom / H, (W - x0 - 0.06) / W, ph / H])
    ae.plot(U, r, ".", ms=1.0, color="#b9a57a", alpha=0.35, rasterized=True, zorder=1)
    edges = np.arange(3.75, 13.01, 0.75)
    mid, med, q1, q3 = [], [], [], []
    for a, b in zip(edges[:-1], edges[1:]):
        u = U[(r >= a) & (r < b)]
        if len(u) >= 8:
            mid.append(0.5 * (a + b)); med.append(np.median(u)); q1.append(np.quantile(u, 0.25)); q3.append(np.quantile(u, 0.75))
    mid, med, q1, q3 = map(np.array, (mid, med, q1, q3))
    gapk = np.flatnonzero(np.diff(mid) > 0.8)  # ring distances that hold too few structures: the line breaks there
    for seg in np.split(np.arange(len(mid)), gapk + 1):
        ae.fill_betweenx(mid[seg], q1[seg], q3[seg], color="#d9c9a0", alpha=0.8, lw=0, zorder=2)
        ae.plot(med[seg], mid[seg], color=C.ARROW, lw=1.0, marker="o", ms=1.8, zorder=3)
    ae.set_ylim(*ylim)
    ae.set_xlim(-5, 150)
    ae.set_xticks([0, 50, 100])
    ae.tick_params(labelsize=C.FS["tick"], pad=1.5, labelleft=False)
    ae.set_xlabel(r"$\Delta U$ (kcal/mol)", fontsize=C.FS["label"], labelpad=1.5)
    ae.set_title("AMARO", fontsize=C.FS["label"], pad=2.5)
    for sp in ("top", "right"):
        ae.spines[sp].set_visible(False)
    p = OUT / "fig_chignolin_ring.pdf"
    fig.savefig(p, dpi=300)
    fig.savefig(p.with_suffix(".png"), dpi=300)
    plt.close(fig)
    if out is not None:
        shutil.copyfile(p, Path(out) / p.name)
    print("wrote", p, "|", {m: (round(v["m_above_state2"], 1), round(v["depth_of_m"], 1)) for m, v in num.items()})
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    figure(ap.parse_args().out)

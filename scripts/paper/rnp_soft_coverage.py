#!/usr/bin/env python
"""The Runs N' Poses landscapes with a smooth pocket coverage (22 Nov 2026).

The score on the x axis of the Runs N' Poses figure is ``sucos_shape_pocket_qcov = max_k qcov_k * shape_k``, and
``qcov_k`` counts the residues of the sample's pocket (a heavy atom within 6 A of a ligand heavy atom) that the training
pocket ``k`` covers. A count over a hard cutoff is a staircase: for 8A3A, Ile73 sits 5.99 A from the ligand in one
structure and 6.04 A in another, and the score falls from 0.85 to 0.81 with the pose unchanged, which the landscape drew
as two states with a rise of 4 between them. The user: "Is there a way to replot the FES so we can 'blur' the two score
levels appropriately? Once you do that, I think we can properly see what poses truly different or not."

Here the membership of a residue in the pocket is the logistic of its distance to the ligand about the same 6 A,
``m_r = 1 / (1 + exp((d_r - 6) / w))``, the switching function that the adiabatic mapping of these complexes already
uses (w = 0.25 A), and the coverage is ``sum_r m_r covered_k[r] / sum_r m_r``. For every sample of the reweighted
ensemble the hard coverage is recomputed first and checked against the stored column; the shape score of the sample's
reference is the stored product over that hard coverage, and the smooth score is this shape times the smooth coverage
of the same reference. Nothing is resampled: the weights are the cell's own.

A smooth cutoff moves the score, because the residues just outside 6 A now count in part (8A3A: about ten residues
between 6.0 and 6.6 A, none of them in the training pocket, lower the coverage from 1 to about 0.9). The second way
keeps the published scale: the hard score of each sample is spread along the score axis by a Gaussian whose standard
deviation is half of that sample's own step, ``shape / n`` for a pocket of ``n`` residues (one residue in or out of the
pocket), before the usual smoothing of the surface. Two levels one step apart then merge into one basin between them.

The third way is the one to use (the user, on the shift: "Can you figure out a smart way to smear them? I don't think
it should drastically shift the basin location"). The coverage is a count, so the score is a quantized variable, and
the standard treatment of a quantized variable spreads each value uniformly over its own quantum (plus and minus half
a count; Sheppard's correction rests on the same picture). Each sample is therefore spread uniformly over one step
``shape / n`` centred on its hard score. Two levels one step apart become two plateaus that abut, with no dip between
them whatever their weights, the basin stays on its dominant level, and a sample whose neighbours sit two steps away
keeps its gap. No cutoff is moved and no score is recomputed.

    PYTHONPATH=src:. nice -n 10 .pixi/envs/default/bin/python -P scripts/paper/rnp_soft_coverage.py [--plot-only]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
CELL = REPO / "outputs/rnp_duality_af3_exact"
LS = REPO / "outputs/analysis/landscape_states"
BASE = REPO / "outputs/analysis/string_drag_20261113/figure_preview/fig_fonts_20261118/rnp_base"
OUT = REPO / "outputs/analysis/rnp_soft_coverage_20261122"
TARGETS = {"rnp_8a3a_kyr": "8A3A–KYR", "rnp_8cjg_uv3": "8CJG–UV3", "rnp_8c3u_t9c": "8C3U–T9C"}
CUT = 6.0
WIDTHS = (0.25, 0.5)
CHUNK = 1500


def atom_table(t: str, x_row: np.ndarray):
    """Residue number of every atom of the ensemble (0 for the ligand), from the representative of state 1."""
    from scripts.paper.string_drag.systems import read_cif

    atoms, x1 = read_cif(LS / f"structures/{t}_S1.cif")
    res = np.full(len(x_row), -1, dtype=int)
    for a, p in zip(atoms, x1):
        d = np.linalg.norm(x_row - p, axis=1)
        j = int(d.argmin())
        assert d[j] < 2e-2, (t, a, d[j])
        res[j] = 0 if a[1] == "LIG" else int(a[0])
    return res


def distances(t: str) -> dict:
    """Per sample: the closest approach of every residue to the ligand, the stored columns and the weights."""
    import torch

    torch.set_num_threads(8)
    z = np.load(CELL / t / "composite_metad/tps_terminal_ensemble.npz", allow_pickle=True)
    names = [str(n) for n in z["cv_names"]]
    cv = np.asarray(z["sample_cvs"], dtype=float)
    w = np.asarray(z["weights"], dtype=float)
    times = np.asarray(z["sample_times"]) if "sample_times" in z else None
    X = z["coords"]
    marks = {m["key"]: m for m in json.load((LS / f"{t}_structures.json").open())["marks"]}
    res = atom_table(t, X[int(marks["S1"]["ident"]["row"])].astype(float))
    lig = np.flatnonzero(res == 0)
    prot = np.flatnonzero(res > 0)
    rid = np.unique(res[prot])
    slot = torch.as_tensor(np.searchsorted(rid, res[prot]))
    print(f"{t}: {len(X)} samples, {len(prot)} protein atoms in {len(rid)} residues, {len(lig)} ligand atoms, "
          f"{int((res < 0).sum())} atoms unassigned", flush=True)
    dmin = np.empty((len(X), len(rid)), dtype=np.float32)
    for a in range(0, len(X), CHUNK):
        xb = torch.as_tensor(np.asarray(X[a:a + CHUNK], dtype=np.float32))
        d = torch.cdist(xb[:, prot], xb[:, lig]).amin(-1)  # (B, P)
        out = torch.full((len(xb), len(rid)), 1e9)
        out.scatter_reduce_(1, slot.expand(len(xb), -1), d, reduce="amin")
        dmin[a:a + CHUNK] = out.numpy()
    return {"dmin": dmin, "rid": rid, "cv": cv, "names": np.array(names), "w": w,
            "times": times if times is not None else np.zeros(len(w))}


def coverage(D: dict, t: str) -> dict:
    """Hard and smooth coverage per reference, the check against the stored column, and the smooth score."""
    bundle = json.loads((REPO / f"cache/sucos_refs/{t}/boltz2.json").read_text())
    rid, d = D["rid"], D["dmin"].astype(float)
    names = [str(n) for n in D["names"]]
    col = {n: D["cv"][:, i] for i, n in enumerate(names)}
    cov = np.zeros((len(bundle["references"]), len(rid)), dtype=bool)
    for k, r in enumerate(bundle["references"]):
        cov[k] = np.isin(rid, [int(q[1]) for q in r["covered_query_residues"]])
    hard = d < CUT
    n = hard.sum(1)
    q_hard = np.where(n[:, None] > 0, (hard[:, None, :] & cov[None]).sum(-1) / np.maximum(n, 1)[:, None], 0.0)  # (N, K)
    ok = np.isfinite(col["pocket_qcov"])
    agree = np.abs(q_hard.max(1)[ok] - col["pocket_qcov"][ok]) < 1e-6
    print(f"   hard coverage recomputed: max over references equals the stored column for {100 * agree.mean():.3f}% of "
          f"{int(ok.sum())} samples", flush=True)
    kref = np.where(np.isfinite(col["sucos_ref"]), col["sucos_ref"], 0).astype(int)
    rows = np.arange(len(d))
    qk = q_hard[rows, kref]
    prod = col["sucos_shape_pocket_qcov"]
    shape = np.where(qk > 0, prod / np.where(qk > 0, qk, 1.0), np.nan)
    fin = np.isfinite(shape) & np.isfinite(col["sucos_shape"])
    print(f"   shape of the sample's reference = product / hard coverage: at most the stored best shape for "
          f"{100 * np.mean(shape[fin] <= col['sucos_shape'][fin] + 1e-6):.3f}% of samples, equal for "
          f"{100 * np.mean(np.abs(shape[fin] - col['sucos_shape'][fin]) < 1e-6):.1f}%", flush=True)
    out = {"x_hard": prod, "y": col["ligand_rmsd_xtal"], "shape_ref": shape, "q_hard": qk, "n_hard": n.astype(float),
           "step": np.where(n > 0, shape / np.maximum(n, 1), np.nan)}  # one residue in or out of the pocket
    for wd in WIDTHS:
        m = 1.0 / (1.0 + np.exp(np.clip((d - CUT) / wd, -60, 60)))
        qs = (m[:, None, :] * cov[None]).sum(-1) / np.maximum(m.sum(1), 1e-12)[:, None]
        out[f"q_soft_{wd}"] = qs[rows, kref]
        out[f"x_soft_{wd}"] = shape * qs[rows, kref]
    return out


def surface(x, y, w, xe, ye, sigma=2.0):
    from scipy.ndimage import gaussian_filter

    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0)
    h, _, _ = np.histogram2d(x[ok], y[ok], bins=(xe, ye), weights=w[ok])
    h = gaussian_filter(h, sigma, mode="constant")
    f = np.full(h.shape, np.nan)
    f[h > 0] = -np.log(h[h > 0] / h.max())
    return f


def box_kernel(width: float) -> np.ndarray:
    """A boxcar ``width`` bins wide on the grid of bins (the two end bins hold the part of the box that reaches them)."""
    half = 0.5 * width
    j = np.arange(-int(np.ceil(half + 0.5)), int(np.ceil(half + 0.5)) + 1)
    k = np.clip(np.minimum(j + 0.5, half) - np.maximum(j - 0.5, -half), 0.0, None)
    return k / k.sum() if k.sum() > 0 else np.array([1.0])


def spread(hs: np.ndarray, s: float, kernel: str, axis: int = 0) -> np.ndarray:
    """A histogram spread along ``axis``: ``box``: uniformly over ``s`` bins; ``gauss``: by a Gaussian of ``s`` bins."""
    from scipy.ndimage import convolve1d, gaussian_filter1d

    if s <= 0:
        return hs
    return convolve1d(hs, box_kernel(s), axis=axis, mode="constant") if kernel == "box" else gaussian_filter1d(hs, s, axis=axis, mode="constant")


def surface_step(x, y, w, step, xe, ye, sigma=2.0, frac=0.5, kernel="gauss"):
    """As ``surface``, with every sample first spread along the score: ``gauss``: by a Gaussian of ``frac`` of its own
    step; ``box``: uniformly over ``frac`` of its step (frac = 1: one count of the coverage)."""
    from scipy.ndimage import gaussian_filter

    ok = np.isfinite(x) & np.isfinite(y) & np.isfinite(w) & (w > 0) & np.isfinite(step)
    dx = xe[1] - xe[0]
    sb = np.round(2.0 * frac * step[ok] / dx) / 2.0  # in bins, to the nearest half bin
    h = np.zeros((len(xe) - 1, len(ye) - 1))
    for s in np.unique(sb):
        m = sb == s
        hs, _, _ = np.histogram2d(x[ok][m], y[ok][m], bins=(xe, ye), weights=w[ok][m])
        h += spread(hs, s, kernel)
    h = gaussian_filter(h, sigma, mode="constant")
    f = np.full(h.shape, np.nan)
    f[h > 0] = -np.log(h[h > 0] / h.max())
    return f


def profile_step(x, w, step, edges, sigma=2.0, frac=0.5, kernel="gauss"):
    from scipy.ndimage import gaussian_filter1d

    ok = np.isfinite(x) & (w > 0) & np.isfinite(step)
    dx = edges[1] - edges[0]
    sb = np.round(2.0 * frac * step[ok] / dx) / 2.0
    h = np.zeros(len(edges) - 1)
    for s in np.unique(sb):
        m = sb == s
        hs, _ = np.histogram(x[ok][m], bins=edges, weights=w[ok][m])
        h += spread(hs, s, kernel)
    h = gaussian_filter1d(h, sigma, mode="constant")
    f = np.full(len(h), np.nan)
    f[h > 0] = -np.log(h[h > 0] / h.max())
    return f


def profile(x, w, edges, sigma=2.0):
    from scipy.ndimage import gaussian_filter1d

    ok = np.isfinite(x) & (w > 0)
    h, _ = np.histogram(x[ok], bins=edges, weights=w[ok])
    h = gaussian_filter1d(h, sigma, mode="constant")
    f = np.full(len(h), np.nan)
    f[h > 0] = -np.log(h[h > 0] / h.max())
    return f


def minima(f, prominence=1.0):
    """Local minima of a profile that stand at least ``prominence`` below the lower of their two flanking maxima."""
    g = np.where(np.isfinite(f), f, np.inf)
    out = []
    for i in range(1, len(g) - 1):
        if g[i] < g[i - 1] and g[i] <= g[i + 1] and np.isfinite(g[i]):
            left = g[:i][::-1]
            right = g[i + 1:]
            lmax = np.max(left[:np.argmax(left < g[i]) if np.any(left < g[i]) else len(left)], initial=g[i])
            rmax = np.max(right[:np.argmax(right < g[i]) if np.any(right < g[i]) else len(right)], initial=g[i])
            if min(lmax, rmax) - g[i] >= prominence:
                out.append(i)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    cmap = LinearSegmentedColormap.from_list("rnp", ["#24305a", "#3f5a92", "#5f8fa8", "#8dba8f", "#c9dcaa", "#f1efd9"])
    fig, axs = plt.subplots(3, 4, figsize=(15.5, 10.2), constrained_layout=True)
    summary = {}
    for row, (t, title) in enumerate(TARGETS.items()):
        cache = OUT / f"{t}_scores.npz"
        if a.plot_only and cache.exists():
            S = dict(np.load(cache))
        else:
            D = distances(t)
            S = coverage(D, t)
            S["w"] = D["w"]
            np.savez_compressed(cache, **S)
        w = S["w"] / np.nansum(S["w"])
        L = dict(np.load(BASE / "landscapes" / f"{t}.npz"))
        doc = json.loads((BASE / "landscapes" / f"{t}.json").read_text())
        xe, ye = L["xe"], L["ye"]
        xc, yc = 0.5 * (xe[1:] + xe[:-1]), 0.5 * (ye[1:] + ye[:-1])
        cap = 30 if np.nanmax(L["F"]) > 20 else 16
        surfaces = [("as in the paper", L["F"]),
                    ("spread over one count", surface_step(S["x_hard"], S["y"], w, S["step"], xe, ye, frac=1.0, kernel="box")),
                    ("smooth 6 Å cutoff", surface(S["x_soft_0.25"], S["y"], w, xe, ye))]
        states = [k for k in doc["route"]["order"] if k.startswith("S")]
        pts = np.array([doc["marks"][k]["xy"] for k in states])
        pad_x, pad_y = 0.35 * np.ptp(pts[:, 0]) + 0.04, 0.35 * np.ptp(pts[:, 1]) + 0.3
        for ax, (name, F) in zip(axs[row, :3], surfaces):
            ax.contourf(xc, yc, np.minimum(F, cap).T, levels=np.linspace(0, cap, 65), cmap=cmap)
            ax.contour(xc, yc, F.T, levels=np.arange(2, cap, 2), colors="white", linewidths=0.3, alpha=0.65)
            for k, (px, py) in zip(states, pts):
                ax.plot(px, py, "o", mfc="none", mec="k", ms=11, mew=0.9)
                ax.annotate(doc["labels"][k][1], (px, py), ha="center", va="center", fontsize=8)
            ax.set_xlim(pts[:, 0].min() - pad_x, pts[:, 0].max() + pad_x)
            ax.set_ylim(pts[:, 1].min() - pad_y, pts[:, 1].max() + pad_y)
            ax.set_title(f"{title}: {name}", fontsize=10)
            ax.set_xlabel("SuCOS to training ligand")
            ax.set_ylabel("ligand RMSD (Å)")
        # the score alone, over the samples of the pose of state 1 (ligand RMSD within 0.6 A of that state's)
        y1 = doc["marks"]["S1"]["xy"][1]
        half = min(max(0.6, 0.15 * y1), 1.5)
        band = np.abs(S["y"] - y1) < half
        ed = np.linspace(pts[:, 0].min() - pad_x, pts[:, 0].max() + pad_x, 121)
        c = 0.5 * (ed[1:] + ed[:-1])
        ax = axs[row, 3]
        rec = {}
        for key, lab, col in (("x_hard", "as in the paper", "#b3261e"), ("x_box", "spread over one count", "#26332a"),
                              ("x_gauss", "Gaussian of half a count", "#8a8f8b"), ("x_soft_0.25", "smooth cutoff, width 0.25 Å", "#5f8fa8")):
            f = (profile_step(S["x_hard"][band], w[band], S["step"][band], ed, frac=1.0, kernel="box") if key == "x_box" else
                 profile_step(S["x_hard"][band], w[band], S["step"][band], ed) if key == "x_gauss" else profile(S[key][band], w[band], ed))
            ax.plot(c, f, color=col, lw=1.6, label=lab)
            mins = minima(f)
            rec[key] = {"minima_at": [round(float(c[i]), 3) for i in mins], "F_at_minima": [round(float(f[i]), 2) for i in mins]}
        ax.set_ylim(-0.3, 9)
        ax.set_xlabel("SuCOS to training ligand")
        ax.set_ylabel(r"$F_\theta$ along the score")
        ax.set_title(f"{title}: pose of state 1 (RMSD within {half:.1f} Å)", fontsize=10)
        ax.legend(frameon=False, fontsize=8)
        ok_ = band & np.isfinite(S["step"])
        summary[t] = {"weight_in_band": float(w[band].sum()), "median_pocket_residues": float(np.median(S["n_hard"][ok_])),
                      "median_step": float(np.median(S["step"][ok_])), **rec}
        print(t, json.dumps(rec), flush=True)
    fig.savefig(OUT / "soft_coverage_landscapes.png", dpi=130)
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", OUT / "soft_coverage_landscapes.png")


if __name__ == "__main__":
    main()

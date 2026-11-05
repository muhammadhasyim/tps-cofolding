"""Leave-one-method-out and single-method MBAR variants of a pooled condition, read at chosen CV points.

Reuses the condition's full reduced-potential matrix (``pooled/<cond>__K<K>__u_kn.npy``): a variant keeps the
samples of a set of methods and the states those samples were drawn from, re-solves MBAR, and weights the kept
samples for the unbiased law. Densities on a CV plane use the pair engine's grid and smoothing (120 bins,
Gaussian sigma = 2 bins) with each variant normalised over its own samples, so -ln p values are comparable
across variants. Nothing here masks or gates: the spread across variants is reported as it is.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.diagnostics --cond apo --pair dom_1exm__sw1_1exm \
        --points S1=3.6,9.9 S2=1.6,1.7 shelf=35.1,11.2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from scripts.analysis.eftu_pooled_mbar.cells import OUT
from scripts.analysis.eftu_pooled_mbar.run_pairs import pooled_cell


def variant_log_weights(u: np.ndarray, state: np.ndarray, method: np.ndarray, keep_methods: list[int]):
    from tps_cofolding.physics.mbar import mbar_log_weights, solve_mbar_free_energies

    m = np.isin(method, keep_methods)
    states = np.unique(state[m])
    remap = {int(k): i for i, k in enumerate(states)}
    u_sub = np.asarray(u[states][:, m], dtype=np.float64)
    n_k = np.bincount([remap[int(k)] for k in state[m]], minlength=states.size).astype(np.float64)
    sol = solve_mbar_free_energies(u_sub, n_k, backend="numpy")
    lw = np.full(state.size, -np.inf)
    lw[m] = mbar_log_weights(u_sub, n_k, sol.free_energies, backend="numpy")
    return lw, bool(sol.converged), float(sol.gradient_norm)


def density(xy: np.ndarray, lw: np.ndarray, xe: np.ndarray, ye: np.ndarray, sigma: float = 2.0):
    ok = np.isfinite(lw)
    w = np.exp(lw[ok] - lw[ok].max())
    w /= w.sum()
    wr = w / w.max()
    area = float((xe[1] - xe[0]) * (ye[1] - ye[0]))
    h, _, _ = np.histogram2d(xy[ok, 0], xy[ok, 1], bins=[xe, ye], weights=w)
    hr, _, _ = np.histogram2d(xy[ok, 0], xy[ok, 1], bins=[xe, ye], weights=wr)
    h2, _, _ = np.histogram2d(xy[ok, 0], xy[ok, 1], bins=[xe, ye], weights=wr ** 2)
    hs = gaussian_filter(h, sigma, mode="constant")
    num = gaussian_filter(hr, sigma, mode="constant") * (2 * np.pi * sigma ** 2)
    den = gaussian_filter(h2, sigma / np.sqrt(2), mode="constant") * (np.pi * sigma ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        F = np.where(hs > 0, -np.log(hs / area), np.nan)
        ess = np.where(den > 1e-280, num ** 2 / den, 0.0)
    return F, ess


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--pair", required=True, help="pair id, e.g. dom_1exm__sw1_1exm")
    ap.add_argument("--points", nargs="+", required=True, help="name=x,y in the pair's CV units")
    a = ap.parse_args()
    stem = f"{a.cond}__K{a.epochs}"
    z = np.load(OUT / "pooled" / f"{stem}.npz")
    u = np.load(OUT / "pooled" / f"{stem}__u_kn.npy", mmap_mode="r")
    state, method = z["state"], z["method"].astype(np.int64)
    methods = [str(m) for m in z["methods"]]
    cell = pooled_cell(a.cond, a.epochs)
    cx, cy = a.pair.split("__")
    xy = np.column_stack([cell[cx], cell[cy]])
    surf = np.load(OUT / "pairs" / a.cond / a.pair / "surface_and_catalogs.npz")
    xe, ye = surf["xe"], surf["ye"]
    pts = {}
    for p in a.points:
        name, v = p.split("=")
        x, y = (float(t) for t in v.split(","))
        pts[name] = (int(np.clip(np.searchsorted(xe, x) - 1, 0, xe.size - 2)),
                     int(np.clip(np.searchsorted(ye, y) - 1, 0, ye.size - 2)))
    variants = {"all": list(range(len(methods)))}
    for i, m in enumerate(methods):
        variants[f"without {m}"] = [j for j in range(len(methods)) if j != i]
        variants[f"only {m}"] = [i]
    rows = {}
    for name, keep in variants.items():
        lw, conv, g = variant_log_weights(u, state, method, keep)
        F, ess = density(xy, lw, xe, ye)
        rows[name] = {"converged": conv, "gradient_norm": g,
                      "points": {p: {"F": None if not np.isfinite(F[i, j]) else round(float(F[i, j]), 2),
                                     "ess": round(float(ess[i, j]), 1)} for p, (i, j) in pts.items()}}
        print(f"{name:28s} " + "  ".join(f"{p}: F={v['F']} ess={v['ess']}" for p, v in rows[name]["points"].items()),
              flush=True)
    out = OUT / "diagnostics" / f"{stem}__{a.pair}__variants.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"pair": a.pair, "points": {k: list(v) for k, v in pts.items()}, "variants": rows},
                              indent=1))


if __name__ == "__main__":
    main()

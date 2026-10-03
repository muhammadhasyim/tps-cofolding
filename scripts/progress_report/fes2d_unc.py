"""Per-bin statistical uncertainty of the 2-D and 1-D FES of every cell (read-only on run data).

Round-block bootstrap: samples are grouped into 10 blocks by mc_step, the blocks
are resampled with replacement 200 times, and each resample is histogrammed
and turned into F exactly as the page's estimate is (no smoothing). sigma_F of a bin is
the standard deviation of F* - F*(reference bin) over the resamples in which the
bin is populated; the reference bin is the mode of the full estimate. Bins that
are empty in more than half of the resamples get no sigma.
"""
from __future__ import annotations

import zlib
from pathlib import Path
from typing import Any, Callable

import numpy as np

from scripts.progress_report import fes2d as base

N_BLOCKS, N_BOOT, SEED = 10, 200, 7


def cell_rng(target: str, set_key: str, method: str) -> np.random.Generator:
    """Bootstrap stream of one cell. Seeded per cell, so adding a run set or a cell leaves every other cell's error untouched."""
    return np.random.default_rng([SEED, zlib.crc32(f"{target}/{set_key}/{method}".encode())])


def compute(
    repo_root: Path,
    views: dict[str, Any],
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> dict[str, Any]:
    """``views`` is the output of ``fes2d.compute`` (axis ranges and, per cell, the root it came from)."""
    result: dict[str, Any] = {}
    for target, e in views.items():
        nb = e["nb"]
        result[target] = {}
        for set_key, methods in e["cells"].items():
            view = (e.get("views") or {}).get(set_key, e)
            ex = np.linspace(view["x"][0], view["x"][1], nb + 1)
            ey = np.linspace(view["y"][0], view["y"][1], nb + 1)
            for method, meta in methods.items():
                try:
                    got = base.load(repo_root / meta["root"] / target / method, target, method)
                except Exception as exc:  # noqa: BLE001
                    log(f"skip {meta['root']}/{target}/{method}: {type(exc).__name__}: {exc}")
                    got = None
                if got is None or got["round"] != meta["round"]:
                    log(f"missing {set_key} {target} {method} (dump changed since the FES pass)")
                    continue
                cv, w, step = got["cv"], got["w"], got["step"]
                edges = np.quantile(step, np.linspace(0, 1, N_BLOCKS + 1))
                blk = np.clip(np.searchsorted(edges, step, side="right") - 1, 0, N_BLOCKS - 1)
                H = np.zeros((N_BLOCKS, nb, nb))
                Hx = np.zeros((N_BLOCKS, nb))
                for b in range(N_BLOCKS):
                    m = blk == b
                    H[b], _, _ = np.histogram2d(cv[m, 0], cv[m, 1], bins=[ex, ey], weights=w[m])
                    Hx[b], _ = np.histogram(cv[m, 0], bins=ex, weights=w[m])
                full = H.sum(0)
                ref = np.unravel_index(int(np.argmax(full)), full.shape)
                fullx = Hx.sum(0)
                refx = int(np.argmax(fullx))
                # effective count per bin (unsmoothed), for the ceiling estimate
                w2, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[ex, ey], weights=w * w)
                hraw = H.sum(0)
                with np.errstate(divide="ignore", invalid="ignore"):
                    neff = np.where(w2 > 0, hraw * hraw / w2, 0.0)
                picks = cell_rng(target, set_key, method).integers(0, N_BLOCKS, size=(N_BOOT, N_BLOCKS))
                Fs = np.full((N_BOOT, nb, nb), np.nan)
                Fxs = np.full((N_BOOT, nb), np.nan)
                for k in range(N_BOOT):
                    mult = np.bincount(picks[k], minlength=N_BLOCKS).astype(float)
                    hs = np.tensordot(mult, H, 1)
                    with np.errstate(divide="ignore"):
                        f = -np.log(hs)
                    f[~np.isfinite(f)] = np.nan
                    Fs[k] = f - f[ref]
                    hx = np.tensordot(mult, Hx, 1)
                    with np.errstate(divide="ignore"):
                        fx = -np.log(hx)
                    fx[~np.isfinite(fx)] = np.nan
                    Fxs[k] = fx - fx[refx]
                pop = np.isfinite(Fs).mean(0)
                sig = np.nanstd(Fs, axis=0)
                sig[pop < 0.5] = np.nan
                popx = np.isfinite(Fxs).mean(0)
                sigx = np.nanstd(Fxs, axis=0)
                sigx[popx < 0.5] = np.nan
                ess_total = float(w.sum() ** 2 / (w @ w))
                result[target].setdefault(set_key, {})[method] = {
                    "s": [[None if not np.isfinite(sig[i, j]) else round(float(sig[i, j]), 2) for i in range(nb)] for j in range(nb)],
                    "neff": [[round(float(neff[i, j]), 1) for i in range(nb)] for j in range(nb)],
                    "fx_s": [None if not np.isfinite(v) else round(float(v), 2) for v in sigx],
                    "ess_total": round(ess_total, 1),
                }
                n_trusted = int(np.sum(np.isfinite(sig) & (2 * sig <= 1.0)))
                log(f"{set_key:8s} {target:10s} {method:18s} R={got['round']:6d} ESS={ess_total:9.1f} bins(2σ≤1kT)={n_trusted:5d}")
    return result

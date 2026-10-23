#!/usr/bin/env python3
"""MBAR potential of mean force from a ladder of fixed harmonic umbrella windows.

    python scripts/analyze_umbrella_mbar.py \\
        --ladder data/campaigns/studies/umbrella_chignolin/ladder.yaml \\
        --root outputs/umbrella_chignolin --out outputs/umbrella_chignolin/pmf.json

Window ``k`` samples ``p(x) exp(-beta V_k(x))`` with ``V_k = 0.5 kappa (x - c_k)^2``
on the same unbiased target, so the reduced potential of sample ``n`` in state
``k`` is ``u_kn = beta V_k(x_n)`` (the unbiased part is common and cancels).
MBAR (``tps_cofolding.physics.mbar``) then gives each sample's weight in the
unbiased ensemble, and the PMF is a weighted histogram of those weights.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

from tps_cofolding.physics.mbar import (
    mbar_log_weights,
    mbar_overlap_matrix,
    solve_mbar_free_energies,
)


def bias_kbt(x: np.ndarray, center: float, kappa: float, kbt: float) -> np.ndarray:
    """``V(x) / kbt`` for a harmonic window."""
    d = np.asarray(x, dtype=np.float64) - float(center)
    return 0.5 * float(kappa) * d * d / float(kbt)


def build_u_kn(
    samples: Sequence[np.ndarray],
    centers: Sequence[float],
    kappa: float,
    kbt: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stack window samples; return ``(u_kn, n_k, x_n)`` for MBAR."""
    if len(samples) != len(centers):
        raise ValueError("one sample array per window centre is required")
    x_n = np.concatenate([np.asarray(s, dtype=np.float64).ravel() for s in samples])
    n_k = np.array([np.asarray(s).size for s in samples], dtype=np.float64)
    u_kn = np.stack([bias_kbt(x_n, c, kappa, kbt) for c in centers], axis=0)
    return u_kn, n_k, x_n


def weighted_pmf(
    x_n: np.ndarray,
    log_w: np.ndarray,
    *,
    kbt: float,
    bins: int | np.ndarray = 60,
) -> tuple[np.ndarray, np.ndarray]:
    """``F(x) = -kT log sum w`` per bin, shifted to min 0 (kJ/mol); NaN where empty."""
    w = np.exp(log_w - np.max(log_w))
    hist, edges = np.histogram(x_n, bins=bins, weights=w)
    centres = 0.5 * (edges[:-1] + edges[1:])
    with np.errstate(divide="ignore"):
        f = -float(kbt) * np.log(hist / hist.sum())
    f = np.where(np.isfinite(f), f, np.nan)
    return centres, f - np.nanmin(f)


def mbar_pmf(
    samples: Sequence[np.ndarray],
    centers: Sequence[float],
    kappa: float,
    kbt: float,
    *,
    bins: int | np.ndarray = 60,
    tol: float = 1e-8,
    backend: str = "numpy",
) -> dict[str, Any]:
    """Run MBAR over the windows and return the PMF with diagnostics."""
    u_kn, n_k, x_n = build_u_kn(samples, centers, kappa, kbt)
    # The solver's default 1e-11 sits below the float64 gradient floor for ~1e5 samples.
    sol = solve_mbar_free_energies(u_kn, n_k, tol=tol, backend=backend, device="cpu")
    log_w = mbar_log_weights(u_kn, n_k, sol.free_energies, backend=backend, device="cpu")
    overlap = mbar_overlap_matrix(u_kn, n_k, sol.free_energies)
    centres, f = weighted_pmf(x_n, log_w, kbt=kbt, bins=bins)
    w = np.exp(log_w)
    ess = float(w.sum() ** 2 / np.sum(w * w))
    adjacent = [float(overlap[i, i + 1]) for i in range(len(centers) - 1)]
    return {
        "x": centres.tolist(),
        "pmf_kjmol": [None if np.isnan(v) else float(v) for v in f],
        "window_free_energies_kbt": sol.free_energies.tolist(),
        "converged": bool(sol.converged),
        "ess": ess,
        "n_samples": int(x_n.size),
        "n_k": n_k.tolist(),
        "min_adjacent_overlap": min(adjacent) if adjacent else None,
        "adjacent_overlap": adjacent,
    }


def _latest_state(cell: Path) -> Path:
    latest = (cell / "checkpoints" / "LATEST").read_text().strip()
    candidates = sorted((cell / "checkpoints").glob(f"{latest}*"))
    for d in candidates:
        state = d / "rank_000" / "state.pt"
        if state.is_file():
            return state
    raise FileNotFoundError(f"no rank_000/state.pt under {cell / 'checkpoints'} for {latest}")


def load_window_samples(
    cell: Path,
    *,
    cv_index: int = 0,
    burnin_fraction: float = 0.4,
) -> np.ndarray:
    """Post-burn-in CV values of every walker in one window's latest checkpoint."""
    import torch

    payload = torch.load(_latest_state(cell), map_location="cpu", weights_only=False)
    rows = payload.get("all_replica_samples") or []
    if not rows:
        raise ValueError(f"{cell}: checkpoint has no all_replica_samples")
    steps = np.array([int(r["mc_step"]) for r in rows])
    cut = burnin_fraction * steps.max()
    keep = steps >= cut
    x = np.array([float(r["cv"][cv_index]) for r in rows])
    return x[keep]


def analyze_ladder(
    ladder: Mapping[str, Any],
    root: Path,
    *,
    burnin_fraction: float = 0.4,
    bins: int = 60,
    cv_index: int = 0,
) -> dict[str, Any]:
    centers = [float(w["center"]) for w in ladder["windows"]]
    samples = [
        load_window_samples(root / w["output"], cv_index=cv_index, burnin_fraction=burnin_fraction)
        for w in ladder["windows"]
    ]
    res = mbar_pmf(samples, centers, float(ladder["kappa"]), float(ladder["kbt"]), bins=bins)
    res.update(cv=ladder["cv"], centers=centers, kappa=float(ladder["kappa"]), kbt=float(ladder["kbt"]))
    return res


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ladder", type=Path, required=True)
    ap.add_argument("--root", type=Path, required=True, help="dir holding w00, w01, ... cell outputs")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--burnin", type=float, default=0.4)
    ap.add_argument("--bins", type=int, default=60)
    ap.add_argument("--cv-index", type=int, default=0)
    args = ap.parse_args()

    ladder = yaml.safe_load(args.ladder.read_text())
    res = analyze_ladder(ladder, args.root, burnin_fraction=args.burnin, bins=args.bins, cv_index=args.cv_index)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=2))
    print(f"MBAR converged={res['converged']}  ESS={res['ess']:.0f}/{res['n_samples']}  "
          f"min adjacent overlap={res['min_adjacent_overlap']:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

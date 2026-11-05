"""Block bootstrap of the pooled MBAR: resample contiguous round blocks within each method, re-solve, reweight.

Each replicate draws, for every method, ``n_blocks`` of its contiguous round blocks with replacement (correlated
walkers stay together), re-solves MBAR on the resampled samples over the states they hold, and stores the
resampled sample indices with their new log weights. The pair analysis histograms each replicate exactly like the
pooled surface (:func:`scripts.analysis.eftu_pooled_mbar.run_pairs`), so the bootstrap error includes the
uncertainty of the free energies f_k, which a fixed-weight bootstrap leaves out.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.bootstrap --cond apo [--n-boot 20] [--n-blocks 10]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import OUT


def main() -> None:
    from tps_cofolding.physics.mbar import mbar_log_weights, solve_mbar_free_energies

    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--n-boot", type=int, default=20)
    ap.add_argument("--n-blocks", type=int, default=10)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    stem = f"{a.cond}__K{a.epochs}"
    z = np.load(OUT / "pooled" / f"{stem}.npz")
    u = np.load(OUT / "pooled" / f"{stem}__u_kn.npy", mmap_mode="r")
    state, method, step = z["state"], z["method"].astype(np.int64), z["step"]
    blocks = []  # per method: list of index arrays, contiguous in rounds
    for m in np.unique(method):
        idx = np.flatnonzero(method == m)
        idx = idx[np.argsort(step[idx], kind="stable")]
        lo, hi = int(step[idx].min()), int(step[idx].max()) + 1
        b = np.minimum(((step[idx] - lo) * a.n_blocks) // max(hi - lo, 1), a.n_blocks - 1)
        blocks.append([idx[b == j] for j in range(a.n_blocks)])
    rng = np.random.default_rng(a.seed)
    out, info = {}, []
    for r in range(a.n_boot):
        t0 = time.time()
        idx = np.concatenate([np.concatenate([bl[j] for j in rng.integers(0, len(bl), len(bl))]) for bl in blocks])
        st = state[idx]
        states = np.unique(st)
        remap = np.full(int(state.max()) + 1, -1, dtype=np.int64)
        remap[states] = np.arange(states.size)
        u_sub = np.asarray(u[states][:, idx], dtype=np.float64)
        n_k = np.bincount(remap[st], minlength=states.size).astype(np.float64)
        sol = solve_mbar_free_energies(u_sub, n_k, backend="numpy")
        lw = mbar_log_weights(u_sub, n_k, sol.free_energies, backend="numpy")
        out[f"idx_{r:02d}"] = idx.astype(np.int32)
        out[f"lw_{r:02d}"] = lw.astype(np.float32)
        info.append({"replicate": r, "n": int(idx.size), "n_states": int(states.size), "converged": bool(sol.converged),
                     "gradient_norm": float(sol.gradient_norm), "seconds": round(time.time() - t0, 1)})
        print(f"{a.cond} replicate {r}: n={idx.size} |g|={sol.gradient_norm:.1e} ({time.time() - t0:.0f}s)", flush=True)
    (OUT / "pooled").mkdir(exist_ok=True)
    np.savez(OUT / "pooled" / f"{stem}__bootstrap.npz", **out)
    (OUT / "pooled" / f"{stem}__bootstrap.json").write_text(json.dumps(
        {"n_boot": a.n_boot, "n_blocks_per_method": a.n_blocks, "seed": a.seed, "replicates": info}, indent=1))


if __name__ == "__main__":
    main()

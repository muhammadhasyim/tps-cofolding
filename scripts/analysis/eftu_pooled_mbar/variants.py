"""Systematic-uncertainty variants of a pooled condition: leave-one-method-out and early/late halves.

From the condition's full reduced-potential matrix this re-solves MBAR for

* ``without <method>`` (five variants): every method but one, and the states it sampled;
* ``early`` / ``late``: every method, keeping only the first / second half of each method's kept rounds.

Each variant gives log weights for the unbiased law (``-inf`` on the samples it leaves out). Per bin, the pair
analysis turns them into two error terms (:func:`scripts.analysis.eftu_pooled_mbar.run_pairs`): the half-range of
-ln p over the leave-one-out variants (how much the answer depends on which methods are trusted) and half the
early/late difference (whether the estimate was still moving). Neither masks anything by itself; they enter the
total error with the block bootstrap.

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.variants --cond apo
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import OUT
from scripts.analysis.eftu_pooled_mbar.diagnostics import variant_log_weights


def solve_mask(u, state, mask):
    from tps_cofolding.physics.mbar import mbar_log_weights, solve_mbar_free_energies

    states = np.unique(state[mask])
    remap = np.full(int(state.max()) + 1, -1, dtype=np.int64)
    remap[states] = np.arange(states.size)
    u_sub = np.asarray(u[states][:, mask], dtype=np.float64)
    n_k = np.bincount(remap[state[mask]], minlength=states.size).astype(np.float64)
    sol = solve_mbar_free_energies(u_sub, n_k, backend="numpy")
    lw = np.full(state.size, -np.inf)
    lw[mask] = mbar_log_weights(u_sub, n_k, sol.free_energies, backend="numpy")
    return lw, bool(sol.converged), float(sol.gradient_norm)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    stem = f"{a.cond}__K{a.epochs}"
    z = np.load(OUT / "pooled" / f"{stem}.npz")
    u = np.load(OUT / "pooled" / f"{stem}__u_kn.npy", mmap_mode="r")
    state, method, step = z["state"], z["method"].astype(np.int64), z["step"]
    methods = [str(m) for m in z["methods"]]
    out, info = {}, {}
    for i, m in enumerate(methods):
        t0 = time.time()
        lw, conv, g = variant_log_weights(u, state, method, [j for j in range(len(methods)) if j != i])
        out[f"without_{m}"] = lw.astype(np.float32)
        info[f"without_{m}"] = {"converged": conv, "gradient_norm": g, "seconds": round(time.time() - t0, 1)}
        print(f"{a.cond} without {m}: |g|={g:.1e} ({time.time() - t0:.0f}s)", flush=True)
    late = np.zeros(state.size, dtype=bool)
    for i in range(len(methods)):
        sel = method == i
        mid = (int(step[sel].min()) + int(step[sel].max())) // 2
        late[sel & (step > mid)] = True
    for name, mask in (("early", ~late), ("late", late)):
        t0 = time.time()
        lw, conv, g = solve_mask(u, state, mask)
        out[name] = lw.astype(np.float32)
        info[name] = {"converged": conv, "gradient_norm": g, "n": int(mask.sum()), "seconds": round(time.time() - t0, 1)}
        print(f"{a.cond} {name}: n={int(mask.sum())} |g|={g:.1e} ({time.time() - t0:.0f}s)", flush=True)
    np.savez(OUT / "pooled" / f"{stem}__variants.npz", **out)
    (OUT / "pooled" / f"{stem}__variants.json").write_text(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()

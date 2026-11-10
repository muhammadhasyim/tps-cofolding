"""Memory time of the walk from the autocorrelation of the CVs (10 Nov 2026).

Exact: E[tau_b] = 1/pi_b - 1 + sum_{k>=1} (P^k_bb / pi_b - 1), the memoryless time plus the excess returns. If the CV
process is Gaussian with autocorrelation C_k per (whitened) CV, the return ratio of a small bin near the centre is
P^k_bb / pi_b = prod_i (1 - C_{i,k}^2)^(-1/2), which does not depend on the bin, so

    E[tau_b] ~ 1/pi_b - 1 + T_mem,   T_mem = sum_{k>=1} [ prod_i (1 - C_{i,k}^2)^(-1/2) - 1 ],
    A_2 ~ <1/pi_b> - 1 + 2 T_mem.

Measured here on the real walkers: the excess E[tau_b] - (1/pi_b - 1) per bin, the return ratio P^k_bb/pi_b averaged
over the domain blocks, and T_mem from the measured C_k (Gaussian closure) and from the measured return ratio.

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/memory_time.py
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import occupation_walk as ow

OUT = ow.HERE
NF = ow.NF
LAGS = np.unique(np.round(np.geomspace(1, 2500, 70)).astype(int))


def load_xy(t, m):
    T = ow.SEL[t]
    df = pd.read_csv(ow.SAMPLES / f"{t}__{m}.csv", usecols=["mc_step", T["cv_x"], T["cv_y"]])
    R = int(df.mc_step.max()); W = len(df) // R
    x = (df[T["cv_x"]].values.reshape(R, W) - T["x"][0]) / (T["x"][1] - T["x"][0]) * NF
    y = (df[T["cv_y"]].values.reshape(R, W) - T["y"][0]) / (T["y"][1] - T["y"][0]) * NF
    return x, y


def trapz_lags(lags, f):
    """Sum over all integer lags >= 1 of a function sampled at ``lags`` (log-spaced), by interpolation in ln k."""
    k = np.arange(1, lags[-1] + 1)
    return float(np.interp(np.log(k), np.log(lags), f).sum())


def analyse(t, m, B=5):
    x, y = load_xy(t, m)
    R, W = x.shape; t0 = R // 3
    x, y = x[t0:], y[t0:]; Rw = x.shape[0]
    ok = np.isfinite(x).all(0) & np.isfinite(y).all(0)
    dom, support, F, cell = ow.domain_mask(t, m)
    nb = NF // B
    fx, fy = np.floor(x).astype(int), np.floor(y).astype(int)
    inside = (fx >= 0) & (fx < NF) & (fy >= 0) & (fy < NF)
    cb = np.where(inside, (fx // B) * nb + (fy // B), -1)
    domc = dom.reshape(nb, B, nb, B).transpose(0, 2, 1, 3).reshape(nb * nb, B * B).mean(1) >= 0.5
    ids = np.flatnonzero(domc)
    pi = np.array([(cb == b).mean() for b in ids])
    keep = pi > 0; ids, pi = ids[keep], pi[keep]
    lut = np.full(nb * nb + 1, -1); lut[ids] = np.arange(len(ids))
    idx = lut[cb]  # index of the domain block of each sample, -1 outside
    # return ratio P^k_bb / pi_b, averaged over domain blocks with equal weight (as A_2 averages over bins)
    ratio = []
    for k in LAGS[LAGS < Rw // 2]:
        a, b_ = idx[:-k], idx[k:]
        same = (a >= 0) & (a == b_)
        num = np.bincount(a[same], minlength=len(ids)).astype(float)
        den = np.bincount(a[a >= 0], minlength=len(ids)).astype(float)
        ratio.append(float(np.mean(num / np.maximum(den, 1) / pi)))
    lags = LAGS[: len(ratio)]; ratio = np.array(ratio)
    # autocorrelation of the whitened CVs (principal axes of the stationary covariance), walkers that stay on the map
    X = np.stack([x[:, ok], y[:, ok]], -1)
    X = X - X.reshape(-1, 2).mean(0)
    cov = np.cov(X.reshape(-1, 2).T)
    w_, V = np.linalg.eigh(cov)
    Z = X @ V / np.sqrt(w_)
    C = np.array([[float((Z[:-k, :, i] * Z[k:, :, i]).mean()) for i in range(2)] for k in lags])
    gauss = 1 / np.sqrt(np.clip((1 - C[:, 0] ** 2) * (1 - C[:, 1] ** 2), 1e-9, None))
    D = pd.read_csv(OUT / f"blocks_{t}__{m}.csv")
    excess = (D.E_tau - (D.inv_pi - 1)).values
    T_ratio = trapz_lags(lags, ratio - 1)
    T_gauss = trapz_lags(lags, gauss - 1)
    tau_c = [trapz_lags(lags, C[:, i]) for i in range(2)]
    return {"target": t, "method": m, "excess_mean": float(excess.mean()), "excess_sd_over_mean": float(excess.std() / excess.mean()),
            "T_from_return_ratio": T_ratio, "T_gaussian_closure": T_gauss, "tau_int_cv": tau_c, "C_at": {int(k): [float(c) for c in C[i]] for i, k in enumerate(lags) if k in (1, 10, 100, 1000)},
            "ratio_at": {int(k): float(ratio[i]) for i, k in enumerate(lags) if k in (1, 10, 100, 1000)},
            "gauss_at": {int(k): float(gauss[i]) for i, k in enumerate(lags) if k in (1, 10, 100, 1000)},
            "lags": lags.tolist(), "ratio": ratio.tolist(), "gauss": gauss.tolist(), "max_lag": int(lags[-1])}


if __name__ == "__main__":
    out = {}
    for t, m in [("1a9u", "opes_metad"), ("1a9u", "opes_explore"), ("cryptic", "opes_metad"), ("cryptic", "opes_explore"), ("mek1", "opes_metad"), ("1a9u", "iid")]:
        r = analyse(t, m); out[f"{t}:{m}"] = r
        print(f"== {t}:{m}  excess E[tau]-(1/pi-1) = {r['excess_mean']:.0f} (sd/mean {r['excess_sd_over_mean']:.2f}) | T from return ratio {r['T_from_return_ratio']:.0f} | Gaussian closure {r['T_gaussian_closure']:.0f} | tau_int of CVs {r['tau_int_cv'][0]:.0f}, {r['tau_int_cv'][1]:.0f} (max lag {r['max_lag']})")
        print("   C_k:", {k: [round(c, 3) for c in v] for k, v in r["C_at"].items()}, " return ratio:", {k: round(v, 1) for k, v in r["ratio_at"].items()}, " gaussian:", {k: round(v, 1) for k, v in r["gauss_at"].items()}, flush=True)
    (OUT / "memory_time.json").write_text(json.dumps(out, indent=1))

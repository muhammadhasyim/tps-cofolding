"""Memory time in the Gaussian model: excess first-passage time, return-ratio sum, Gaussian closure from the CV
autocorrelation, and the Ornstein-Uhlenbeck estimate (tau_c/2)[ln(tau_c/2) + gamma_E] with tau_c = 2 gamma^2 / D_u
(10 Nov 2026).

    PYTHONPATH=. nice pixi run python scripts/paper/error_walk/memory_time_model.py
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from second_leg_model import simulate_xy, EULER
from memory_time import trapz_lags
import occupation_walk as ow

OUT = ow.HERE
LAGS = np.unique(np.round(np.geomspace(1, 3000, 70)).astype(int))


def analyse(H=0.5, udom=3.0, **kw):
    X = simulate_xy(**kw).astype(float)
    R, W, _ = X.shape
    u = (X ** 2).sum(-1) / 2
    D_u = float(0.5 * ((u[1:] - u[:-1]) ** 2).mean())
    cells = np.floor(X / H).astype(np.int64)
    key = cells[..., 0] * 1000 + cells[..., 1]
    ids = []
    for k in np.unique(key):
        c0 = np.round(k / 1000.0); c1 = k - c0 * 1000
        if (((np.array([c0, c1]) + 0.5) * H) ** 2).sum() / 2 <= udom:
            ids.append(k)
    ids = np.array(ids)
    idx = np.searchsorted(ids, key); idx = np.where((idx < len(ids)) & (ids[np.clip(idx, 0, len(ids) - 1)] == key), idx, -1)
    pi = np.array([(idx == i).mean() for i in range(len(ids))])
    taus = np.array([ow.first_passage_stationary(idx == i)[0] for i in range(len(ids))])
    excess = taus - (1 / pi - 1)
    lags = LAGS[LAGS < R // 2]
    ratio = []
    for k in lags:
        a, b = idx[:-k], idx[k:]
        same = (a >= 0) & (a == b)
        ratio.append(float(np.mean(np.bincount(a[same], minlength=len(ids)) / np.maximum(np.bincount(a[a >= 0], minlength=len(ids)), 1) / pi)))
    ratio = np.array(ratio)
    var = X.reshape(-1, 2).var(0)
    C = np.array([[float((X[:-k, :, i] * X[k:, :, i]).mean() / var[i]) for i in range(2)] for k in lags])
    gauss = 1 / np.sqrt(np.clip((1 - C[:, 0] ** 2) * (1 - C[:, 1] ** 2), 1e-9, None))
    tau_c = float(np.mean([trapz_lags(lags, C[:, i]) for i in range(2)]))
    g = kw.get("gamma", 10.0)
    ou = lambda tc: tc / 2 * (np.log(tc / 2) + EULER)
    return {"H": H, "gamma": g, "dE": kw.get("dE", 16.04), "D_u": D_u, "var_cv": float(var.mean()), "mean_u": float(u.mean()),
            "excess_first_passage": float(excess.mean()), "excess_sd_over_mean": float(excess.std() / excess.mean()),
            "T_return_ratio": trapz_lags(lags, ratio - 1), "T_gaussian_closure": trapz_lags(lags, gauss - 1),
            "tau_int_cv": tau_c, "tau_c_estimate_2gamma2_over_Du": 2 * g * g / D_u, "tau_c_estimate_2var_meanu_over_Du": 2 * float(var.mean()) * float(u.mean()) / D_u,
            "T_ou_from_measured_tau": float(ou(tau_c)), "T_ou_from_gamma": float(ou(2 * g * g / D_u)),
            "C1": [float(c) for c in C[0]], "C100": [float(c) for c in C[np.argmin(abs(lags - 100))]]}


if __name__ == "__main__":
    out = []
    for kw in [dict(H=0.5), dict(H=0.25), dict(H=0.5, dE=100.0, T=16000, burn=6000), dict(H=0.5, gamma=5.0, dE=100.0)]:
        r = analyse(**kw); out.append(r)
        print(json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    (OUT / "memory_time_model.json").write_text(json.dumps(out, indent=1))

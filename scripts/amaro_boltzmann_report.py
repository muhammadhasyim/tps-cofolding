#!/usr/bin/env python
"""How Boltzmann-like are sampled ensembles under the AMARO energy?

For samples ``x_i`` with weights ``w_i`` drawn from ``p(x)``, the
configurational temperature

    k_B T_conf = sum_i w_i |grad U(x_i)|^2 / sum_i w_i laplacian U(x_i)

equals ``T`` whenever ``p`` is the Boltzmann distribution ``exp(-U / k_B T)``
(integrate ``laplacian(exp(-beta U))`` by parts). It needs no normalising
constant and no model likelihood, only per-sample force norms and Laplacians,
which ``scripts/eval_cvs_on_checkpoints.py`` (``amaro_force_sq``,
``amaro_laplacian``) provides. Matching ``T`` is necessary, not sufficient;
how ``T_conf`` varies across CV basins shows *where* an ensemble departs from
Boltzmann (``T_conf < T``: structures sit closer to minima than thermal ones,
``T_conf > T``: strained). AMARO was force-matched on mdCATH at 320--450 K,
so the "right" temperature is itself soft; uniformity across basins is the
more robust signal.

Writes ``<cell>/posthoc_cvs/amaro_boltzmann_report.{json,png}``.

Example::

    pixi run python scripts/amaro_boltzmann_report.py \\
        outputs/ablation_5x11_adaptive_sigma/chignolin/*
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

KB_KJ_PER_MOL_K = 0.0083144626


def t_conf(fsq: np.ndarray, lap: np.ndarray, w: np.ndarray | None = None) -> float:
    """Configurational temperature (K) of weighted samples."""
    w = np.ones_like(fsq) if w is None else w
    den = float(np.sum(w * lap))
    return float(np.sum(w * fsq)) / den / KB_KJ_PER_MOL_K if den > 0 else float("nan")


def t_conf_ci(
    fsq: np.ndarray,
    lap: np.ndarray,
    w: np.ndarray | None,
    *,
    n_boot: int = 400,
    seed: int = 0,
) -> dict[str, float]:
    """Point estimate, bootstrap 95% interval and effective sample size."""
    ok = np.isfinite(fsq) & np.isfinite(lap)
    fsq, lap = fsq[ok], lap[ok]
    w = np.ones_like(fsq) if w is None else np.asarray(w, dtype=float)[ok]
    n = int(fsq.size)
    if n < 10:
        return {"t_conf_K": float("nan"), "lo": float("nan"), "hi": float("nan"), "n": n, "n_eff": 0.0}
    rng = np.random.default_rng(seed)
    p = w / w.sum()
    boots = []
    for _ in range(n_boot):
        idx = rng.choice(n, size=n, replace=True, p=p)
        boots.append(t_conf(fsq[idx], lap[idx]))
    return {
        "t_conf_K": t_conf(fsq, lap, w),
        "lo": float(np.nanpercentile(boots, 2.5)),
        "hi": float(np.nanpercentile(boots, 97.5)),
        "n": n,
        "n_eff": float(w.sum() ** 2 / np.sum(w**2)),
    }


def _energy_summary(u: np.ndarray, w: np.ndarray | None) -> dict[str, float]:
    ok = np.isfinite(u)
    u = u[ok]
    w = np.ones_like(u) if w is None else np.asarray(w, dtype=float)[ok]
    mean = float(np.sum(w * u) / w.sum())
    return {"mean": mean, "std": float(np.sqrt(np.sum(w * (u - mean) ** 2) / w.sum())), "n": int(u.size)}


def _rung_bands(gamma: np.ndarray, n_bands: int = 4) -> list[tuple[str, np.ndarray]]:
    """``gamma == 1`` alone, then equal-count bands of the tempered rungs."""
    top = np.isclose(gamma, 1.0)
    out = [("gamma=1", top)]
    rest = np.flatnonzero(~top)
    if rest.size:
        order = rest[np.argsort(gamma[rest])]
        for chunk in np.array_split(order, min(n_bands, rest.size)):
            m = np.zeros_like(top)
            m[chunk] = True
            out.append((f"gamma={gamma[chunk].min():.3f}-{gamma[chunk].max():.3f}", m))
    return out


def _basins(cvs: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile-grid bin id over the first two CVs (``-1`` if non-finite)."""
    ids = np.full(cvs.shape[0], -1, dtype=int)
    ok = np.isfinite(cvs[:, :2]).all(1)
    edges = [np.quantile(cvs[ok, k], np.linspace(0, 1, n_bins + 1)[1:-1]) for k in range(2)]
    ix = np.searchsorted(edges[0], cvs[ok, 0])
    iy = np.searchsorted(edges[1], cvs[ok, 1])
    ids[ok] = ix * n_bins + iy
    return ids


def report_cell(cell: Path, *, t_ref: float, n_bins: int, min_bin: int) -> dict | None:
    src = cell / "posthoc_cvs"
    files = sorted(src.glob("*.npz"))
    if not files:
        return None
    out: dict = {"cell": str(cell), "t_ref_K": t_ref, "sources": {}}
    for f in files:
        z = np.load(f, allow_pickle=True)
        if not {"amaro_force_sq", "amaro_laplacian"} <= set(z.files):
            continue
        fsq, lap = z["amaro_force_sq"], z["amaro_laplacian"]
        u = z["amaro_energy"] if "amaro_energy" in z.files else None
        w = z["weights"] if "weights" in z.files else None
        rec: dict = {"all": t_conf_ci(fsq, lap, w)}
        if u is not None:
            rec["energy_kj_mol"] = _energy_summary(u, w)
        if "score_scale" in z.files:
            # Composite ladders put one walker on each of ~100 rungs, so group
            # rungs into bands; gamma = 1 (the model's own measure) stands alone.
            rec["by_rung_band"] = {}
            for label, m in _rung_bands(np.asarray(z["score_scale"], dtype=float)):
                rec["by_rung_band"][label] = t_conf_ci(fsq[m], lap[m], None)
                if u is not None:
                    rec["by_rung_band"][label]["energy_kj_mol"] = _energy_summary(u[m], None)
        if "sample_cvs" in z.files:
            names = [str(n) for n in z["cv_names"]] if "cv_names" in z.files else ["cv0", "cv1"]
            ids = _basins(np.asarray(z["sample_cvs"], dtype=float), n_bins)
            cvs = np.asarray(z["sample_cvs"], dtype=float)
            basins = []
            for b in np.unique(ids[ids >= 0]):
                m = ids == b
                if int(m.sum()) < min_bin:
                    continue
                entry = {
                    "bin": int(b),
                    names[0]: float(np.median(cvs[m, 0])),
                    names[1]: float(np.median(cvs[m, 1])),
                    **t_conf_ci(fsq[m], lap[m], None if w is None else w[m], n_boot=200),
                }
                if u is not None:
                    entry["energy_mean"] = _energy_summary(u[m], None if w is None else w[m])["mean"]
                basins.append(entry)
            rec["basins"] = {"cvs": names[:2], "n_bins_per_axis": n_bins, "bins": basins}
        out["sources"][f.stem] = rec
    steps = {k: v["all"] for k, v in out["sources"].items() if k.startswith("step_")}
    if steps:
        out["trend_by_step"] = steps
    (src / "amaro_boltzmann_report.json").write_text(json.dumps(out, indent=1))
    _plot(out, src / "amaro_boltzmann_report.png", t_ref)
    return out


def _plot(rep: dict, path: Path, t_ref: float) -> None:
    import matplotlib  # noqa: PLC0415

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt  # noqa: PLC0415

    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    trend = rep.get("trend_by_step") or {}
    if trend:
        xs = [int(k.split("_")[1]) for k in trend]
        ys = [v["t_conf_K"] for v in trend.values()]
        lo = [v["t_conf_K"] - v["lo"] for v in trend.values()]
        hi = [v["hi"] - v["t_conf_K"] for v in trend.values()]
        axes[0].errorbar(xs, ys, yerr=[lo, hi], fmt="o-", capsize=3)
    axes[0].axhline(t_ref, color="k", ls="--", lw=1, label=f"{t_ref:.0f} K")
    axes[0].axhspan(320, 450, color="0.9", zorder=0, label="mdCATH 320-450 K")
    axes[0].set_xlabel("MC round (checkpoint snapshot)")
    axes[0].set_ylabel("T_conf (K)")
    axes[0].legend(fontsize=8)
    ens = rep["sources"].get("terminal_ensemble", {}).get("basins")
    if ens and ens["bins"]:
        c0, c1 = ens["cvs"]
        b = ens["bins"]
        sc = axes[1].scatter([e[c0] for e in b], [e[c1] for e in b], c=[e["t_conf_K"] for e in b],
                             s=[20 + e["n"] ** 0.5 for e in b], cmap="coolwarm")
        fig.colorbar(sc, ax=axes[1], label="T_conf (K)")
        axes[1].set_xlabel(c0)
        axes[1].set_ylabel(c1)
        axes[1].set_title("terminal ensemble, per CV basin")
    else:
        axes[1].axis("off")
    fig.suptitle(Path(rep["cell"]).relative_to(Path(rep["cell"]).parents[1]).as_posix())
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", type=Path)
    ap.add_argument("--t-ref", type=float, default=300.0, help="sampling temperature to compare against (K)")
    ap.add_argument("--bins", type=int, default=4, help="quantile bins per CV axis for basins")
    ap.add_argument("--min-bin", type=int, default=200, help="minimum samples per reported basin")
    args = ap.parse_args(argv)
    rows = []
    for cell in args.cells:
        rep = report_cell(cell, t_ref=args.t_ref, n_bins=args.bins, min_bin=args.min_bin)
        if rep is None:
            continue
        for name, rec in rep["sources"].items():
            a = rec["all"]
            rows.append((str(cell), name, a["t_conf_K"], a["lo"], a["hi"], a["n"]))
    if not rows:
        print("no posthoc_cvs with amaro_force_sq/amaro_laplacian found", file=sys.stderr)
        return 1
    print(f"{'cell':60s} {'source':20s} {'T_conf K':>9s} {'95% CI':>17s} {'n':>8s}")
    for cell, name, t, lo, hi, n in rows:
        print(f"{cell[-60:]:60s} {name:20s} {t:9.1f} [{lo:7.1f},{hi:7.1f}] {n:8d}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

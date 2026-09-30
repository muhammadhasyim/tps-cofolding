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

For a tempered ladder the report also reads each temperature band against
the base rung. A rung with temperature factor ``beta`` samples at
``T = T0 / beta``, so both the configurational temperature and the virial
temperature

    k_B T_vir = sum_i w_i (x_i - xbar_i) . grad U(x_i) / ((3 n - 3) sum_i w_i)

should rise by ``1 / beta`` if the physical potential sees the same heating
the model does. ``T_conf`` is weighted by stiffness and answers whether
covalent geometry stays sane; ``T_vir`` weights every mode equally. A rung
written as a legacy ``score_scale`` has ``beta = 2 score_scale - 1``.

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


def t_virial(virial: np.ndarray, n_atoms: int, w: np.ndarray | None = None) -> float:
    """Virial temperature (K) of weighted samples of ``n_atoms`` scored atoms."""
    ok = np.isfinite(virial)
    virial = virial[ok]
    w = np.ones_like(virial) if w is None else np.asarray(w, dtype=float)[ok]
    moving = 3 * int(n_atoms) - 3
    if virial.size == 0 or moving <= 0:
        return float("nan")
    return float(np.sum(w * virial) / w.sum()) / moving / KB_KJ_PER_MOL_K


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


#: Order parameters summarised per temperature band when a snapshot has them.
_MELTING_COLUMNS = (
    "lddt_pli_xtal",
    "ligand_rmsd_xtal",
    "sucos_pocket_protein",
    "sucos_pocket_shape",
)


def _beta_bands(beta: np.ndarray, n_bands: int | str) -> list[tuple[str, np.ndarray]]:
    """``beta == 1`` alone, then bands from warm to hot.

    ``n_bands`` is a count of equal-count bands, which suits ladders of one
    walker per rung, or ``"rung"`` for one band per distinct ``beta``.
    """
    base = np.isclose(beta, 1.0)
    out = [("beta=1", base)]
    rest = np.flatnonzero(~base)
    if rest.size and n_bands == "rung":
        for value in sorted({round(float(b), 6) for b in beta[rest]}, reverse=True):
            out.append((f"beta={value:.3f}", ~base & np.isclose(beta, value, atol=1e-6)))
    elif rest.size:
        order = rest[np.argsort(-beta[rest])]
        for chunk in np.array_split(order, min(int(n_bands), rest.size)):
            mask = np.zeros_like(base)
            mask[chunk] = True
            out.append((f"beta={beta[chunk].max():.3f}-{beta[chunk].min():.3f}", mask))
    return out


def _by_beta(z, n_atoms: int | None, n_bands: int) -> list[dict]:
    """Temperatures of each band of rungs, and their ratio to the base rung."""
    # A rung written without beta_scale stores NaN there; its drift multiplier
    # gamma is read the legacy way, beta = 2 gamma - 1.
    beta = 2.0 * np.asarray(z["score_scale"], dtype=float) - 1.0
    if "beta_scale" in z.files:
        recorded = np.asarray(z["beta_scale"], dtype=float)
        beta = np.where(np.isfinite(recorded), recorded, beta)
    fsq, lap = z["amaro_force_sq"], z["amaro_laplacian"]
    virial = z["amaro_virial"] if "amaro_virial" in z.files else None
    rows: list[dict] = []
    for label, mask in _beta_bands(beta, n_bands):
        if not mask.any():
            continue
        row: dict = {
            "label": label,
            "n": int(mask.sum()),
            "beta_mean": float(beta[mask].mean()),
            "target_ratio": float(np.mean(1.0 / beta[mask])) if (beta[mask] > 0).all() else None,
            "t_conf_K": t_conf_ci(fsq[mask], lap[mask], None)["t_conf_K"],
            "t_virial_K": (
                t_virial(virial[mask], n_atoms)
                if virial is not None and n_atoms is not None
                else None
            ),
        }
        for name in _MELTING_COLUMNS:
            if name in z.files:
                row[name] = float(np.nanmean(np.asarray(z[name], dtype=float)[mask]))
        rows.append(row)
    base = rows[0] if rows and rows[0]["label"] == "beta=1" else None
    for row in rows:
        for key in ("t_conf", "t_virial"):
            value = row[f"{key}_K"]
            ref = None if base is None else base[f"{key}_K"]
            ok = value is not None and ref is not None and np.isfinite(value) and ref > 0
            row[f"{key}_ratio"] = float(value / ref) if ok else None
    return rows


def _basins(cvs: np.ndarray, n_bins: int) -> np.ndarray:
    """Quantile-grid bin id over the first two CVs (``-1`` if non-finite)."""
    ids = np.full(cvs.shape[0], -1, dtype=int)
    ok = np.isfinite(cvs[:, :2]).all(1)
    edges = [np.quantile(cvs[ok, k], np.linspace(0, 1, n_bins + 1)[1:-1]) for k in range(2)]
    ix = np.searchsorted(edges[0], cvs[ok, 0])
    iy = np.searchsorted(edges[1], cvs[ok, 1])
    ids[ok] = ix * n_bins + iy
    return ids


def report_cell(
    cell: Path, *, t_ref: float, n_bins: int, min_bin: int, beta_bands: int | str = 4,
) -> dict | None:
    src = cell / "posthoc_cvs"
    files = sorted(src.glob("*.npz"))
    if not files:
        return None
    manifest = src / "manifest.json"
    n_atoms = (
        json.loads(manifest.read_text()).get("n_amaro_atoms") if manifest.is_file() else None
    )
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
            rec["by_beta"] = _by_beta(z, n_atoms, beta_bands)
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


def _band_count(text: str) -> int | str:
    if text == "rung":
        return text
    try:
        count = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a count or 'rung'; got {text!r}") from None
    if count < 1:
        raise argparse.ArgumentTypeError(f"expected a positive count; got {count}")
    return count


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cells", nargs="+", type=Path)
    ap.add_argument("--t-ref", type=float, default=300.0, help="sampling temperature to compare against (K)")
    ap.add_argument("--bins", type=int, default=4, help="quantile bins per CV axis for basins")
    ap.add_argument("--min-bin", type=int, default=200, help="minimum samples per reported basin")
    ap.add_argument(
        "--beta-bands", type=_band_count, default=4,
        help="equal-count bands of tempered rungs in the by-temperature table, "
        "or 'rung' for one band per rung",
    )
    args = ap.parse_args(argv)
    rows = []
    for cell in args.cells:
        rep = report_cell(
            cell, t_ref=args.t_ref, n_bins=args.bins, min_bin=args.min_bin,
            beta_bands=args.beta_bands,
        )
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
    for cell in args.cells:
        path = cell / "posthoc_cvs" / "amaro_boltzmann_report.json"
        if not path.is_file():
            continue
        for name, rec in json.loads(path.read_text())["sources"].items():
            if not rec.get("by_beta"):
                continue
            print(f"\n{cell} {name}: temperature ratio to the base rung")
            print(f"  {'band':24s} {'n':>5s} {'1/beta':>7s} {'T_conf':>7s} {'T_vir':>7s}")
            for band in rec["by_beta"]:
                cells = [
                    "    n/a" if band[k] is None else f"{band[k]:7.3f}"
                    for k in ("target_ratio", "t_conf_ratio", "t_virial_ratio")
                ]
                print(f"  {band['label']:24s} {band['n']:5d} {' '.join(cells)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

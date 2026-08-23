"""Sweep MBAR FES quality across replica spans r0, r0–r1, …, r0–rN.

Loads each occupancy-only run once, builds the full reduced-potential matrix,
then solves MBAR on every cold-window prefix. That is cheaper than a full
rebuild per cut and lets ESS/n, overlap, path penalty, and FES drift be
compared on a common dump.
"""

from __future__ import annotations

import argparse
import json
import logging
import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.generate_stochastic_heun_dense_yamls import SYSTEM_SPECS
from scripts.mbar_fes_from_checkpoints import (
    _grouped_epochs,
    _newest_cv_dump,
)
from scripts.rebuild_occ_only_mbar_fes import CELLS, KBT, OUT, _support
from tps_cofolding.evaluation.tps.bias_epochs import (
    adiabaticity_report,
    assign_sample_epochs,
    discover_bias_epochs,
    epoch_bias_kbt_fn,
)
from tps_cofolding.evaluation.tps.mbar_states import (
    build_reduced_potential_matrix,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    compute_replica0_reweight_fes,
    filter_replica_samples,
)
from tps_cofolding.evaluation.tps.tempering_ladder import (
    max_replica_for_path_penalty,
    path_penalty_kl_from_r0,
)
from tps_cofolding.physics.mbar import (
    mbar_log_weights,
    mbar_overlap_matrix,
    solve_mbar_free_energies,
)
from tps_cofolding.utils.atomic_json import atomic_write_json

BURNIN = 0.4
EPOCH_GROUP = 0
PATH_PENALTY_KL = 2.0
FES_COMPARE_CUTOFF = 12.0

logger = logging.getLogger(__name__)


def replica_span_cuts(n_replicas: int, *, stride: int = 1) -> list[int]:
    """Inclusive max-replica indices from 0 through ``n_replicas - 1``."""
    if n_replicas < 1:
        return []
    last = int(n_replicas) - 1
    step = max(1, int(stride))
    cuts = list(range(0, last, step))
    if not cuts or cuts[-1] != last:
        cuts.append(last)
    return cuts


def _json_ready(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _json_ready(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_ready(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    return value


def _fes_delta(
    fes: np.ndarray,
    ref: np.ndarray,
    *,
    cutoff: float = FES_COMPARE_CUTOFF,
) -> dict[str, float]:
    """Compare two mintozero surfaces on the low-free-energy support of the reference."""
    a = np.asarray(fes, dtype=np.float64)
    b = np.asarray(ref, dtype=np.float64)
    mask = np.isfinite(a) & np.isfinite(b) & (b < float(cutoff))
    if not mask.any():
        return {
            "fes_rmse_vs_r0": float("nan"),
            "fes_max_abs_vs_r0": float("nan"),
            "fes_compare_n_bins": 0,
        }
    delta = a[mask] - b[mask]
    return {
        "fes_rmse_vs_r0": float(np.sqrt(np.mean(delta * delta))),
        "fes_max_abs_vs_r0": float(np.max(np.abs(delta))),
        "fes_compare_n_bins": int(np.count_nonzero(mask)),
    }


def _epoch_kwargs(
    run: Path,
    rows: Sequence[Any],
    *,
    epoch_group: int,
) -> dict[str, Any]:
    epochs = discover_bias_epochs(run)
    if len(epochs) <= 1:
        return {}
    labels = _grouped_epochs(assign_sample_epochs(rows, epochs), epoch_group)
    by_group: dict[int, int] = {}
    for label, epoch in zip(
        _grouped_epochs(np.asarray([e.index for e in epochs]), epoch_group),
        epochs,
    ):
        by_group.setdefault(int(label), epoch.index)
    base = epoch_bias_kbt_fn(epochs)

    def bias_kbt(group: int, cv: np.ndarray) -> np.ndarray:
        return base(by_group[int(group)], cv)

    return {
        "sample_epochs": labels,
        "bias_kbt_fn": bias_kbt,
        "adiabaticity": adiabaticity_report(rows, epochs),
    }


def _burnin_indices(n: int, burnin_fraction: float) -> int:
    return min(n, max(0, int(math.ceil(float(burnin_fraction) * n))))


def sweep_replica_span_qc(
    run: Path,
    *,
    cv_index: int,
    sigma: float,
    grid_min: float,
    grid_max: float,
    quadratic: float,
    n_bins: int = 100,
    burnin_fraction: float = BURNIN,
    kbt: float = KBT,
    stride: int = 1,
    max_cut: int | None = None,
) -> dict[str, Any]:
    """Return per-cut MBAR quality metrics and 1-D surfaces for one run."""
    mc_step, dump_path = _newest_cv_dump(run)
    dump = json.loads(dump_path.read_text())
    rows = filter_replica_samples(dump.get("samples", []))
    if not rows:
        raise ValueError(f"{dump_path} holds no samples")
    ladder = list(dump.get("replica_ladder") or [])
    if not ladder:
        raise ValueError(f"{dump_path} has no replica_ladder")

    gammas = [float(r.get("score_scale", r.get("gamma", 1.0))) for r in ladder]
    qlegal = max_replica_for_path_penalty(
        gammas, quadratic=float(quadratic), max_penalty_kl=PATH_PENALTY_KL,
    )
    n_replicas = len(ladder)
    cuts = replica_span_cuts(n_replicas, stride=stride)
    if max_cut is not None:
        cuts = [k for k in cuts if k <= int(max_cut)]
        if cuts[-1] != min(int(max_cut), n_replicas - 1) and min(
            int(max_cut), n_replicas - 1,
        ) not in cuts:
            cuts.append(min(int(max_cut), n_replicas - 1))

    epoch_kwargs = _epoch_kwargs(run, rows, epoch_group=EPOCH_GROUP)
    states = build_reduced_potential_matrix(
        rows,
        ladder=ladder,
        sample_epochs=epoch_kwargs.get("sample_epochs"),
        bias_kbt_fn=epoch_kwargs.get("bias_kbt_fn"),
    )

    r0_fes: np.ndarray | None = None
    grid: list[float] | None = None
    records: list[dict[str, Any]] = []
    for max_replica in cuts:
        prefix = [
            (i, row)
            for i, row in enumerate(rows)
            if int(row.replica_idx) <= int(max_replica)
        ]
        start = _burnin_indices(len(prefix), burnin_fraction)
        kept = prefix[start:]
        if not kept:
            logger.warning("skip r0–r%s: burn-in discarded every sample", max_replica)
            continue
        sample_idx = np.asarray([i for i, _ in kept], dtype=np.int64)
        kept_rows = [row for _, row in kept]
        keep_state = [
            s
            for s, rid in enumerate(states.replica_of_state)
            if int(rid) <= int(max_replica)
        ]
        if not keep_state:
            continue
        old_to_new = {old: new for new, old in enumerate(keep_state)}
        state_kept = np.asarray(
            [old_to_new[int(s)] for s in states.state_of_sample[sample_idx]],
            dtype=np.int64,
        )
        n_k = np.bincount(state_kept, minlength=len(keep_state)).astype(np.float64)
        live = n_k > 0
        u_kn = states.u_kn[np.ix_(keep_state, sample_idx)]
        if not live.all():
            remap = np.cumsum(live) - 1
            u_kn = u_kn[live]
            n_k = n_k[live]
            state_kept = remap[state_kept]
        solution = solve_mbar_free_energies(u_kn, n_k)
        log_w = mbar_log_weights(u_kn, n_k, solution.free_energies)
        overlap = mbar_overlap_matrix(u_kn, n_k, solution.free_energies)
        overlap_min = (
            1.0
            if overlap.shape[0] < 2
            else float(np.min(np.diagonal(overlap, offset=1)))
        )
        shifted = log_w - float(np.max(log_w))
        weights = np.exp(np.clip(shifted, -700.0, 0.0))
        ess = float((weights.sum() ** 2) / np.square(weights).sum())
        fes = compute_replica0_reweight_fes(
            kept_rows,
            cv_index=int(cv_index),
            kbt=float(kbt),
            sigma=float(sigma),
            grid_min=float(grid_min),
            grid_max=float(grid_max),
            n_bins=int(n_bins),
            burnin_fraction=0.0,
            log_weights=log_w,
        )
        fes_kbt = np.asarray(fes["fes_kbt"], dtype=np.float64)
        if r0_fes is None:
            r0_fes = fes_kbt
            grid = [float(x) for x in fes["grid_cv"]]
        penalty = path_penalty_kl_from_r0(
            gamma=float(gammas[int(max_replica)]),
            quadratic=float(quadratic),
            gamma_r0=float(gammas[0]),
        )
        rec = {
            "max_replica": int(max_replica),
            "cut_label": f"r0–r{int(max_replica)}" if max_replica else "r0-only",
            "n_replicas": int(max_replica) + 1,
            "n_samples": int(len(kept_rows)),
            "n_states": int(n_k.size),
            "effective_sample_size": ess,
            "mbar_ess_over_n": float(ess / float(len(kept_rows))),
            "mbar_overlap_min": overlap_min,
            "mbar_converged": bool(solution.converged),
            "mbar_gradient_norm": float(solution.gradient_norm),
            "path_penalty_kl": float(penalty),
            "qlegal": int(max_replica) <= int(qlegal),
            "fes_kbt": fes_kbt.tolist(),
            "support": _support(fes_kbt),
            **_fes_delta(fes_kbt, r0_fes),
        }
        records.append(rec)
        logger.info(
            "  %s n=%d ESS/n=%.4f ovlp=%.3f KL=%.2f RMSE=%.3f",
            rec["cut_label"],
            rec["n_samples"],
            rec["mbar_ess_over_n"],
            rec["mbar_overlap_min"],
            rec["path_penalty_kl"],
            rec["fes_rmse_vs_r0"],
        )

    return {
        "run": str(run),
        "source_dump": str(dump_path),
        "source_mc_step": int(mc_step),
        "n_replicas": n_replicas,
        "qlegal_max_replica": int(qlegal),
        "path_penalty_kl_budget": PATH_PENALTY_KL,
        "burnin_fraction": float(burnin_fraction),
        "grid_cv": grid or [],
        "cuts": records,
    }


def _mark_qlegal(ax: Any, qlegal: int) -> None:
    ax.axvline(qlegal, color="0.35", ls="--", lw=1.0, zorder=0)
    _, ymax = ax.get_ylim()
    ax.text(
        qlegal,
        ymax,
        " qlegal",
        va="top",
        ha="left",
        fontsize=8,
        color="0.35",
    )


def plot_span_metrics(name: str, payload: dict[str, Any]) -> Path:
    cuts = payload["cuts"]
    xs = np.asarray([c["max_replica"] for c in cuts], dtype=np.float64)
    qlegal = int(payload["qlegal_max_replica"])
    series = [
        ("mbar_ess_over_n", r"MBAR ESS/$n$", False),
        ("effective_sample_size", "ESS", False),
        ("mbar_overlap_min", "min adjacent overlap", False),
        ("path_penalty_kl", r"path penalty $D_{\mathrm{KL}}$ (nats)", True),
        ("fes_rmse_vs_r0", r"FES RMSE vs r0 ($k_{\mathrm{B}}T$)", False),
        ("frac_lt_10kbt", r"support $F < 10\,k_{\mathrm{B}}T$", False),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(10.5, 5.6), constrained_layout=True)
    for ax, (key, ylabel, logy) in zip(axes.ravel(), series):
        if key == "frac_lt_10kbt":
            ys = np.asarray(
                [c["support"]["frac_lt_10kbt"] for c in cuts], dtype=np.float64,
            )
        else:
            ys = np.asarray([c.get(key) for c in cuts], dtype=np.float64)
        inside = np.asarray([bool(c["qlegal"]) for c in cuts])
        ax.plot(xs, ys, color="0.75", lw=1.0)
        ax.plot(xs[inside], ys[inside], "o", color="C0", ms=4, label="≤ 2 nats")
        ax.plot(xs[~inside], ys[~inside], "o", color="C3", ms=4, label="> 2 nats")
        if logy:
            positive = ys[np.isfinite(ys) & (ys > 0)]
            if positive.size:
                ax.set_yscale("log")
        ax.set_xlabel("max replica $k$ (window r0–r$k$)")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.3)
        _mark_qlegal(ax, qlegal)
        if ax is axes[0, 0]:
            ax.legend(frameon=False, fontsize=7)
    fig.suptitle(f"{name}  MBAR quality vs replica span")
    png = OUT / f"{name}_span_qc_metrics.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def plot_span_fes(name: str, spec: dict[str, Any], payload: dict[str, Any]) -> Path:
    cuts = payload["cuts"]
    grid = np.asarray(payload["grid_cv"], dtype=np.float64)
    qlegal = int(payload["qlegal_max_replica"])
    last = int(cuts[-1]["max_replica"])
    wanted = {0, 1, 2, 3, qlegal, min(8, last), last}
    chosen = [c for c in cuts if int(c["max_replica"]) in wanted]
    cmap = plt.cm.viridis
    fig, ax = plt.subplots(figsize=(6.6, 3.9), constrained_layout=True)
    for i, rec in enumerate(chosen):
        color = cmap(0.1 + 0.8 * i / max(1, len(chosen) - 1))
        lw = 2.2 if int(rec["max_replica"]) in (0, qlegal) else 1.3
        ax.plot(
            grid,
            rec["fes_kbt"],
            color=color,
            lw=lw,
            label=(
                f"{rec['cut_label']}  ESS/n={rec['mbar_ess_over_n']:.3f}  "
                f"ovlp={rec['mbar_overlap_min']:.2f}"
            ),
        )
    ax.set_xlabel(str(spec["xlabel"]))
    ax.set_ylabel(r"$F / k_{\mathrm{B}}T$")
    ax.set_title(f"{name}  FES vs replica span")
    ax.set_ylim(-0.5, 25.0)
    ax.legend(frameon=False, fontsize=7)
    ax.grid(alpha=0.3)
    png = OUT / f"{name}_span_qc_fes.png"
    fig.savefig(png, dpi=150)
    plt.close(fig)
    return png


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cells", nargs="*", default=None, help="subset of CELLS keys")
    parser.add_argument("--stride", type=int, default=1, help="keep every Nth cut")
    parser.add_argument("--max-cut", type=int, default=None, help="stop at r0–rK")
    args = parser.parse_args(list(argv) if argv is not None else None)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    wanted = set(args.cells) if args.cells else set(CELLS)
    index: dict[str, Any] = {
        "kbt": KBT,
        "burnin_fraction": BURNIN,
        "epoch_group": EPOCH_GROUP,
        "path_penalty_kl": PATH_PENALTY_KL,
        "fes_compare_cutoff": FES_COMPARE_CUTOFF,
        "note": (
            "MBAR on every prefix r0–rk. qlegal marks the widest cut whose "
            f"r0→rk path penalty is ≤ {PATH_PENALTY_KL} nats."
        ),
        "cells": {},
    }
    for name, spec in CELLS.items():
        if name not in wanted:
            continue
        run = Path(spec["run"])
        if not (run / "checkpoints").is_dir():
            logger.warning("skip %s: missing checkpoints under %s", name, run)
            continue
        quadratic = float(SYSTEM_SPECS[str(spec["system"])].default_quadratic)
        logger.info("sweeping %s from %s", name, run)
        payload = sweep_replica_span_qc(
            run,
            cv_index=int(spec["cv_index"]),
            sigma=float(spec["sigma"]),
            grid_min=float(spec["grid_min"]),
            grid_max=float(spec["grid_max"]),
            quadratic=quadratic,
            stride=int(args.stride),
            max_cut=args.max_cut,
        )
        out_json = OUT / f"{name}_span_qc.json"
        atomic_write_json(out_json, _json_ready(payload))
        metrics_png = plot_span_metrics(name, payload)
        fes_png = plot_span_fes(name, spec, payload)
        compact = [
            {
                k: rec[k]
                for k in (
                    "max_replica",
                    "cut_label",
                    "n_replicas",
                    "n_samples",
                    "effective_sample_size",
                    "mbar_ess_over_n",
                    "mbar_overlap_min",
                    "path_penalty_kl",
                    "qlegal",
                    "fes_rmse_vs_r0",
                    "fes_max_abs_vs_r0",
                    "support",
                )
            }
            for rec in payload["cuts"]
        ]
        index["cells"][name] = {
            "run": str(run),
            "json": str(out_json),
            "metrics_png": str(metrics_png),
            "fes_png": str(fes_png),
            "qlegal_max_replica": payload["qlegal_max_replica"],
            "n_replicas": payload["n_replicas"],
            "source_mc_step": payload["source_mc_step"],
            "cuts": compact,
        }
    atomic_write_json(OUT / "occ_only_span_qc_index.json", _json_ready(index))
    print(json.dumps(_json_ready(index), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

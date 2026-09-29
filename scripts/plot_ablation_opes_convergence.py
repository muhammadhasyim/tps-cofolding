#!/usr/bin/env python3
"""OPES convergence diagnostics for the ablation 5×11 matrix.

Figures per target (default under ``outputs/ablation_5x11_adaptive_sigma/convergence_figures/``):

1. **ESS/N vs ensemble extent** — pooled SNIS ``ESS/N`` when including prefixes
   ``r0..k`` (composite / multi-rung) or walkers ``0..w`` (i.i.d. / single-rung).
2. **CV time series** — mean CV vs ``mc_step`` for replicas ``r0``–``r3``, colored
   with the same replica ladder cmap as FES board overlays.

Targets are any row of the 5×11 matrix (Boltz + ConforNet / OF3p). Use
``--running-with-dumps`` or ``--auto-refresh`` for in-progress Slurm cells.

Example::

    pixi run python scripts/plot_ablation_opes_convergence.py --target mek1
    pixi run python scripts/plot_ablation_opes_convergence.py --all-targets
    pixi run python scripts/plot_ablation_opes_convergence.py --auto-refresh
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.ablation_matrix import (
    ACTIVE_ABLATION_RUN_ROOT,
    BOLTZ_TARGETS,
    METHODS,
    OUTPUT_ROOT,
    TARGETS,
    decode_pair,
)
from scripts.plot_ablation_5x11_system_fes import (
    _dump_rows_and_logw,
    _newest_cv_dump_json,
    _shoot_fes,
    apply_run_root,
    campaign_yaml_for,
    fes_spec_from_campaign,
    refine_analysis_spec,
)
from tps_cofolding.evaluation.tps.oneopes_fes import (
    filter_replica_samples,
    pooled_ess_curve_over_replica_prefix,
    pooled_ess_curve_over_walker_prefix,
)
DEFAULT_OUT = ACTIVE_ABLATION_RUN_ROOT / "convergence_figures"
# Readable board-style typography (classic palette via ``plt.style.use("classic")``).
FONT_SUPTITLE = 19
FONT_AXIS_LABEL = 17
FONT_TITLE = 16
FONT_TICK = 14
FONT_LEGEND = 13
_PLOT_STYLE_APPLIED = False
METHOD_LABELS: dict[str, str] = {
    "iid": "i.i.d.",
    "opes_metad": "OPES Metad",
    "opes_explore": "OPES Explore",
    "composite_metad": "Composite Metad",
    "composite_explore": "Composite Explore",
}
CV_TS_REPLICAS = (0, 1, 2, 3)


def apply_convergence_plot_style() -> None:
    """Classic matplotlib colors + larger axis/legend type for slides."""
    global _PLOT_STYLE_APPLIED
    if _PLOT_STYLE_APPLIED:
        return
    _PLOT_STYLE_APPLIED = True
    plt.style.use("classic")
    plt.rcParams.update(
        {
            "font.size": FONT_TICK,
            "axes.labelsize": FONT_AXIS_LABEL,
            "axes.titlesize": FONT_TITLE,
            "xtick.labelsize": FONT_TICK,
            "ytick.labelsize": FONT_TICK,
            "legend.fontsize": FONT_LEGEND,
            "figure.titlesize": FONT_SUPTITLE,
        },
    )


def _newest_dump_mtime_for_target(target: str) -> float | None:
    best: float | None = None
    for method in METHODS:
        cell = decode_pair(target, method)
        dump_path = _newest_cv_dump_json(cell.output_dir)
        if dump_path is None:
            continue
        mtime = float(dump_path.stat().st_mtime)
        if best is None or mtime > best:
            best = mtime
    return best


def targets_with_cv_dumps() -> list[str]:
    """Matrix targets with at least one ``all_replicas_cv_dump.json`` checkpoint."""
    out: list[str] = []
    for target in TARGETS:
        if _newest_dump_mtime_for_target(target) is not None:
            out.append(target)
    return sorted(out)


def targets_with_running_cells() -> list[str]:
    """Targets with at least one ablation cell marked ``running`` in ``cell_meta.json``."""
    out: list[str] = []
    for target in TARGETS:
        for method in METHODS:
            meta_path = decode_pair(target, method).output_dir / "cell_meta.json"
            if not meta_path.is_file():
                continue
            status = json.loads(meta_path.read_text(encoding="utf-8")).get("status")
            if status == "running":
                out.append(target)
                break
    return sorted(out)


def targets_needing_refresh(out_dir: Path) -> list[str]:
    """Targets whose newest CV dump is newer than both convergence PNGs."""
    due: list[str] = []
    for target in targets_with_cv_dumps():
        dump_m = _newest_dump_mtime_for_target(target)
        if dump_m is None:
            continue
        ess_png = out_dir / f"{target}_ess_over_n.png"
        ts_png = out_dir / f"{target}_cv_timeseries_r0_r3.png"
        if ess_png.is_file() and ts_png.is_file():
            fig_m = min(float(ess_png.stat().st_mtime), float(ts_png.stat().st_mtime))
        else:
            fig_m = 0.0
        if dump_m > fig_m + 1.0:
            due.append(target)
    return sorted(due)


def _load_dump(cell_dir: Path) -> tuple[Path, dict[str, Any]]:
    dump_path = _newest_cv_dump_json(cell_dir)
    if dump_path is None:
        raise FileNotFoundError(f"no CV dump under {cell_dir}/checkpoints")
    return dump_path, json.loads(dump_path.read_text(encoding="utf-8"))


def ess_curve_for_method(
    target: str,
    method: str,
    spec: Any,
    *,
    replica_stride: int = 1,
    walker_stride: int = 4,
) -> tuple[str, np.ndarray, np.ndarray, str] | None:
    """Return ``(label, x, ess_over_n, x_axis_kind)`` or ``None`` if missing."""
    cell = decode_pair(target, method)
    if not cell.output_dir.is_dir():
        return None
    try:
        dump_path, dump = _load_dump(cell.output_dir)
    except FileNotFoundError:
        return None
    p4 = _shoot_fes()
    rows = filter_replica_samples(dump.get("samples") or [])
    if not rows:
        return None
    ladder = dump.get("replica_ladder") or []
    n_rungs = max(len(ladder), int(max(int(r.replica_idx) for r in rows)) + 1)
    bias = p4.bias_scale_by_replica(dump) or None
    kwargs = dict(
        kbt0=float(p4.KBT),
        policy=str(p4.SNIS_POLICY),
        tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=bias,
        burnin_fraction=float(spec.burnin),
    )
    label = METHOD_LABELS.get(method, method)
    note = dump_path.parent.name

    if n_rungs <= 1:
        curve = pooled_ess_curve_over_walker_prefix(
            rows,
            stride=int(walker_stride),
            **kwargs,
        )
        if not curve:
            return None
        x = np.asarray([c[0] for c in curve], dtype=np.float64)
        y = np.asarray([c[1] for c in curve], dtype=np.float64)
        return (f"{label} ({note})", x, y, "walker")

    curve = pooled_ess_curve_over_replica_prefix(
        rows,
        hard_max_replica_idx=n_rungs - 1,
        stride=int(replica_stride),
        **kwargs,
    )
    if not curve:
        return None
    x = np.asarray([c[0] for c in curve], dtype=np.float64)
    y = np.asarray([c[1] for c in curve], dtype=np.float64)
    return (f"{label} ({note})", x, y, "replica")


def plot_ess_convergence(
    target: str,
    out_path: Path,
    *,
    replica_stride: int = 1,
    walker_stride: int = 4,
) -> dict[str, Any]:
    apply_convergence_plot_style()
    spec = fes_spec_from_campaign(campaign_yaml_for(target, "iid"))
    fig, ax = plt.subplots(figsize=(9.0, 5.5), layout="constrained")
    meta: dict[str, Any] = {"target": target, "curves": []}
    has_replica = False
    has_walker = False

    for method in METHODS:
        series = ess_curve_for_method(
            target,
            method,
            spec,
            replica_stride=replica_stride,
            walker_stride=walker_stride,
        )
        if series is None:
            continue
        label, x, y, axis_kind = series
        if axis_kind == "replica":
            has_replica = True
            ax.plot(x, y, lw=1.8, label=label.split(" (")[0])
        else:
            has_walker = True
            ax.plot(
                x,
                y,
                lw=1.8,
                ls="--",
                label=label.split(" (")[0],
            )
        meta["curves"].append(
            {
                "method": method,
                "axis": axis_kind,
                "label": label,
                "x": x.tolist(),
                "ess_over_n": y.tolist(),
            },
        )

    if not meta["curves"]:
        ax.text(0.5, 0.5, "no CV dumps", ha="center", va="center", transform=ax.transAxes)
    else:
        ax.axhline(0.1, color="0.45", ls=":", lw=1.0, label="ESS/N = 0.1")
        ax.set_ylim(0.0, min(1.05, max(0.15, float(np.nanmax(
            [v for c in meta["curves"] for v in c["ess_over_n"] if np.isfinite(v)]
        )) * 1.15)))
    ax.set_ylabel("pooled SNIS ESS / N")
    if has_replica and has_walker:
        ax.set_xlabel("max replica index r_k  (dashed: max walker index)")
    elif has_walker:
        ax.set_xlabel("max walker index (inclusive)")
    else:
        ax.set_xlabel("max replica index r_k (inclusive prefix r0…r_k)")
    ax.set_title(f"{target}: pooled ESS/N vs ensemble extent", fontsize=FONT_TITLE)
    ax.legend(loc="best")
    ax.grid(True, alpha=0.25)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    sidecar = out_path.with_suffix(".json")
    sidecar.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["output"] = str(out_path)
    return meta


def _mean_cv_timeseries(
    rows: list[Any],
    spec: Any,
    replica_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``mc_step``, mean ``cv_x``, mean ``cv_y`` for one replica."""
    by_step: dict[int, list[tuple[float, float]]] = defaultdict(list)
    for row in rows:
        if int(row.replica_idx) != int(replica_idx):
            continue
        by_step[int(row.mc_step)].append(
            (float(row.cv[spec.ix]), float(row.cv[spec.iy])),
        )
    if not by_step:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    steps = np.sort(np.fromiter(by_step.keys(), dtype=np.int64))
    mx = np.asarray([np.mean([p[0] for p in by_step[int(s)]]) for s in steps])
    my = np.asarray([np.mean([p[1] for p in by_step[int(s)]]) for s in steps])
    return steps.astype(np.float64), mx, my


def plot_cv_timeseries(
    target: str,
    out_path: Path,
) -> dict[str, Any]:
    apply_convergence_plot_style()
    spec = fes_spec_from_campaign(campaign_yaml_for(target, "iid"))
    p4 = _shoot_fes()
    methods = [m for m in METHODS if m != "iid"]
    n_rows = len(methods)
    fig, axes = plt.subplots(
        n_rows,
        2,
        figsize=(12.0, 2.7 * n_rows),
        sharex="col",
        layout="constrained",
    )
    if n_rows == 1:
        axes = np.asarray([axes])
    meta: dict[str, Any] = {"target": target, "cv_x": spec.cv_x, "cv_y": spec.cv_y, "methods": {}}

    for row_i, method in enumerate(methods):
        cell = decode_pair(target, method)
        ax_x, ax_y = axes[row_i, 0], axes[row_i, 1]
        if not cell.output_dir.is_dir():
            ax_x.text(0.5, 0.5, "missing", ha="center", va="center", transform=ax_x.transAxes)
            continue
        try:
            dump_path, dump = _load_dump(cell.output_dir)
        except FileNotFoundError:
            ax_x.text(0.5, 0.5, "no dump", ha="center", va="center", transform=ax_x.transAxes)
            continue
        rows = filter_replica_samples(dump.get("samples") or [])
        n_rungs = p4.overlay_n_rungs(dump, rows)
        for r in CV_TS_REPLICAS:
            steps, cv0, cv1 = _mean_cv_timeseries(rows, spec, r)
            if steps.size == 0:
                continue
            color = p4.replica_overlay_colors(
                np.asarray([r], dtype=np.int64),
                n_rungs,
            )[0]
            ax_x.plot(steps, cv0, color=color, lw=1.2, label=f"r{r}")
            ax_y.plot(steps, cv1, color=color, lw=1.2, label=f"r{r}")
        ax_x.set_ylabel(METHOD_LABELS.get(method, method), fontsize=FONT_AXIS_LABEL)
        ax_x.legend(loc="upper right", ncol=2)
        ax_x.grid(True, alpha=0.2)
        ax_y.grid(True, alpha=0.2)
        meta["methods"][method] = {"step": dump_path.parent.name, "n_rungs_overlay": n_rungs}

    axes[-1, 0].set_xlabel("MC step")
    axes[-1, 1].set_xlabel("MC step")
    axes[0, 0].set_title(spec.cv_x, fontsize=FONT_TITLE)
    axes[0, 1].set_title(spec.cv_y, fontsize=FONT_TITLE)
    fig.suptitle(f"{target}: mean CV vs MC step (replicas r0–r3)", fontsize=FONT_SUPTITLE)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160)
    plt.close(fig)
    sidecar = out_path.with_suffix(".json")
    sidecar.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    meta["output"] = str(out_path)
    return meta


def bandwidth_row_for_method(target: str, method: str, spec: Any) -> dict[str, Any] | None:
    """OPES/Silverman vs campaign sigma for one cell."""
    cell = decode_pair(target, method)
    if not cell.output_dir.is_dir():
        return None
    try:
        dump_path, rows, log_w, _dump = _dump_rows_and_logw(cell.output_dir, spec)
    except (FileNotFoundError, ValueError):
        return None
    spec_use, diag = refine_analysis_spec(
        spec, rows, log_w, bandwidth_rule="opes_silverman",
    )
    if diag is None:
        return None
    camp = np.asarray(spec.sigma_2d, dtype=np.float64)
    used = np.asarray(diag.sigma_used, dtype=np.float64)
    data = np.asarray(diag.sigma0_data, dtype=np.float64)
    n = max(int(spec_use.n_bins_2d), 1)
    bin_w = [
        float(spec_use.grid_x[1] - spec_use.grid_x[0]) / n,
        float(spec_use.grid_y[1] - spec_use.grid_y[0]) / n,
    ]
    return {
        "method": method,
        "label": METHOD_LABELS.get(method, method),
        "step": dump_path.parent.name,
        "n_eff": float(diag.n_eff),
        "n_samples": int(diag.n_samples),
        "sigma_campaign": [float(v) for v in camp],
        "sigma_data": [float(v) for v in data],
        "sigma_used": [float(v) for v in used],
        "sigma_over_data": [
            float(used[i] / data[i]) if data[i] > 0 else float("nan")
            for i in range(min(2, used.size, data.size))
        ],
        "campaign_over_data": [
            float(camp[i] / data[i]) if data[i] > 0 else float("nan")
            for i in range(min(2, camp.size, data.size))
        ],
        "bin_width": bin_w,
        "shrink_factor": float(diag.shrink_factor),
    }


def plot_bandwidth_sanity(target: str, out_path: Path) -> dict[str, Any]:
    """Table: campaign σ vs data σ vs Silverman σ and analysis bin width."""
    apply_convergence_plot_style()
    spec = fes_spec_from_campaign(campaign_yaml_for(target, "iid"))
    rows: list[dict[str, Any]] = []
    for method in METHODS:
        rec = bandwidth_row_for_method(target, method, spec)
        if rec is not None:
            rows.append(rec)
    fig, ax = plt.subplots(figsize=(11.0, 2.4 + 0.38 * max(len(rows), 1)))
    ax.axis("off")
    ax.set_title(f"{target}: analysis bandwidth (OPES/Silverman vs campaign)")
    if not rows:
        ax.text(0.5, 0.5, "no CV dumps", ha="center", va="center", transform=ax.transAxes)
    else:
        col_labels = [
            "method",
            "N_eff",
            "σ_data",
            "σ_used",
            "σ_camp / σ_data",
            "σ_used / σ_data",
            "bin width",
        ]
        table_rows = []
        for rec in rows:
            table_rows.append(
                [
                    rec["label"],
                    f"{rec['n_eff']:.0f}",
                    f"({rec['sigma_data'][0]:.4g},{rec['sigma_data'][1]:.4g})",
                    f"({rec['sigma_used'][0]:.4g},{rec['sigma_used'][1]:.4g})",
                    f"({rec['campaign_over_data'][0]:.2f},{rec['campaign_over_data'][1]:.2f})",
                    f"({rec['sigma_over_data'][0]:.2f},{rec['sigma_over_data'][1]:.2f})",
                    f"({rec['bin_width'][0]:.4g},{rec['bin_width'][1]:.4g})",
                ],
            )
        table = ax.table(
            cellText=table_rows,
            colLabels=col_labels,
            loc="center",
            cellLoc="center",
        )
        table.auto_set_font_size(False)
        table.set_fontsize(9)
        table.scale(1.0, 1.35)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    meta = {"target": target, "output": str(out_path), "rows": rows}
    out_path.with_suffix(".json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def plot_target(target: str, out_dir: Path, **kwargs: Any) -> None:
    ess_path = out_dir / f"{target}_ess_over_n.png"
    ts_path = out_dir / f"{target}_cv_timeseries_r0_r3.png"
    bw_path = out_dir / f"{target}_bandwidth_sanity.png"
    ess_meta = plot_ess_convergence(target, ess_path, **kwargs)
    plot_cv_timeseries(target, ts_path)
    plot_bandwidth_sanity(target, bw_path)
    n_curves = len(ess_meta.get("curves") or [])
    print(
        f"{target}: ESS curves={n_curves}  "
        f"wrote {ess_path.name}  {ts_path.name}  {bw_path.name}",
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", action="append", dest="targets", metavar="TARGETS")
    parser.add_argument("--all-boltz", action="store_true")
    parser.add_argument(
        "--all-targets",
        action="store_true",
        help=f"All {len(TARGETS)} ablation targets (plots cells with CV dumps only)",
    )
    parser.add_argument(
        "--running-with-dumps",
        action="store_true",
        help="Every matrix target with a CV dump and/or ``cell_meta`` status running "
        "(Boltz, 1a9u, ConforNet when Slurm has started the cell)",
    )
    parser.add_argument(
        "--auto-refresh",
        action="store_true",
        help="Only replot targets whose newest CV dump is newer than existing PNGs",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=ACTIVE_ABLATION_RUN_ROOT,
        help=(
            f"Ablation checkpoint tree (default {ACTIVE_ABLATION_RUN_ROOT}). "
            f"Legacy: --run-root {OUTPUT_ROOT}"
        ),
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Figure output directory (default: RUN_ROOT/convergence_figures)",
    )
    parser.add_argument(
        "--replica-stride",
        type=int,
        default=1,
        help="Subsample replica ladder on ESS plot (always includes top rung)",
    )
    parser.add_argument(
        "--walker-stride",
        type=int,
        default=4,
        help="Subsample walker axis for single-rung methods on ESS plot",
    )
    args = parser.parse_args()
    apply_run_root(args.run_root)
    out_dir = args.out_dir if args.out_dir is not None else args.run_root / "convergence_figures"
    targets = list(args.targets or [])
    if args.all_boltz:
        targets = list(BOLTZ_TARGETS)
    if args.all_targets:
        targets = list(TARGETS)
    if args.running_with_dumps:
        targets = sorted(
            set(targets)
            | set(targets_with_cv_dumps())
            | set(targets_with_running_cells()),
        )
    if args.auto_refresh:
        targets = sorted(set(targets) | set(targets_needing_refresh(out_dir)))
    if not targets:
        if args.auto_refresh:
            print("auto-refresh: no targets due")
            return
        parser.error(
            "pass --target NAME, --all-targets, --running-with-dumps, and/or --auto-refresh",
        )
    for target in targets:
        plot_target(
            target,
            out_dir,
            replica_stride=int(args.replica_stride),
            walker_stride=int(args.walker_stride),
        )


if __name__ == "__main__":
    main()

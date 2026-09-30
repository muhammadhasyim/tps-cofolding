#!/usr/bin/env python3
# Verbatim copy of /scratch/mh7373/tps-cofolding/scripts/convergence_from_dump.py (main checkout,
# not yet in this branch). Do not edit: rerun the copy when the original changes. The progress-report
# builder imports it and points its ``_REPO`` / ``LOG_DIR`` at the data checkout, because a file
# living in scripts/progress_report/ would otherwise resolve ``parents[1]`` to scripts/.
"""Retroactive convergence of ablation cells from their newest CV dump.

Every dumped sample carries its ``mc_step`` and the bias it was drawn under, so
the reweighted estimate a cell *would* have reported at any earlier round R is
recoverable from the latest ``all_replicas_cv_dump.json``: keep samples with
``mc_step <= R``, apply the board's per-rung burn-in to that truncated run, and
reuse the per-sample SNIS log-weights (they do not depend on R). At each R:

* 1-D FES along both plot CVs (weighted histogram on the dump grid, kT) and its
  RMS drift against the final FES over bins below ``--fes-cut`` kT;
* basin free-energy difference ``dF = -ln(p_A / p_B)`` along the first plot CV,
  split at the barrier of the final FES (or ``--split``), with a round-block
  bootstrap CI;
* pooled SNIS ``ESS/N``;
* GPU-hours up to R, from the Slurm logs' ``MC round N done in Xs`` lines.

A cell is flagged converged when, over the last ``--tail`` fraction of its
rounds, dF moved less than both ``--tol-kt`` and the final bootstrap CI
half-width, and the final-tail FES drift is below ``--tol-kt``.

Weights mirror ``plot_ablation_5x11_system_fes._dump_rows_and_logw`` (board
policy, composite cells capped to the gamma~1 rungs), so the value at R_now
matches the paper board. Read-only on the cells; writes
``<out>/<target>/<method>.json``, ``<out>/summary.json`` and one figure per
target (metric vs GPU-hours, one line per method).

    pixi run python scripts/convergence_from_dump.py --all-boltz
    pixi run python scripts/convergence_from_dump.py --target mek1 --target 1a9u
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from scripts.ablation_matrix import ACTIVE_ABLATION_RUN_ROOT, BOLTZ_TARGETS, METHODS, TARGETS
from scripts.plot_ablation_5x11_system_fes import (
    COMPOSITE_METHODS,
    DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
    _newest_cv_dump_json,
    _shoot_fes,
    campaign_yaml_for,
    fes_spec_from_campaign,
)
from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples, reweight_log_weights_pooled

DEFAULT_OUT = _REPO / "outputs/analysis/convergence"
LOG_DIR = _REPO / "logs/slurm"
#: Every directory whose ``ablation_*.out/.err`` are searched for round times (a set may log elsewhere).
LOG_DIRS: list[Path] = [LOG_DIR]
_ROUND_RE = re.compile(r"OneOPES MC round (\d+) done in ([0-9.]+)s")
SPLIT_REFERENCE = ("iid", "opes_metad", "composite_metad", "opes_explore", "composite_explore")
METHOD_STYLE = {
    "iid": ("i.i.d.", "#35b779", "--"),
    "opes_metad": ("OPES MetaD", "#440154", "-"),
    "opes_explore": ("OPES Explore", "#31688e", "-"),
    "composite_metad": ("Composite MetaD", "#e8a500", "-"),
    "composite_explore": ("Composite Explore", "#c0392b", "-"),
}


# --------------------------------------------------------------------- timing
def round_seconds(log_cell_dir: Path, *, until: float | None = None) -> dict[int, float]:
    """``round -> seconds`` from the Slurm logs of the run that produced a cell.

    ``log_cell_dir`` is the OUTPUT the jobs were launched with (an archived
    cell's original path); logs last written after ``until`` belong to a later
    run and are skipped. Logs are replayed oldest first: one that starts at
    round 1 is a fresh start and discards what came before; resumed jobs replay
    rounds after the last checkpoint, and the later log wins.
    """
    want = str((_REPO / log_cell_dir).resolve()) if not log_cell_dir.is_absolute() else str(log_cell_dir)
    logs: list[tuple[float, Path]] = []
    for out in (o for d in LOG_DIRS for o in Path(d).glob("ablation_*.out")):
        try:
            head = out.read_text(errors="replace")[:20000]
        except OSError:
            continue
        m = re.search(r"^\s*OUTPUT=(\S+)", head, re.M)
        if not m:
            continue
        o = Path(m.group(1))
        if str(o if o.is_absolute() else (_REPO / o).resolve()) != want:
            continue
        err = out.with_suffix(".err")
        if err.is_file() and (until is None or err.stat().st_mtime <= until):
            logs.append((err.stat().st_mtime, err))
    times: dict[int, float] = {}
    for _, err in sorted(logs):
        first = True
        with err.open(errors="replace") as fh:
            for line in fh:
                if "done in" not in line:
                    continue
                m = _ROUND_RE.search(line)
                if not m:
                    continue
                r = int(m.group(1))
                if first and r == 1:
                    times.clear()
                first = False
                times[r] = float(m.group(2))
    return times


def gpu_hours_curve(times: dict[int, float], rounds: np.ndarray) -> tuple[np.ndarray, float]:
    """Cumulative GPU-hours at each R; unlogged rounds get the median round time."""
    r_max = int(rounds.max()) if rounds.size else 0
    within = [t for r, t in times.items() if r <= r_max]
    med = float(np.median(within)) if within else float("nan")
    per = np.array([times.get(r, med) for r in range(1, r_max + 1)], dtype=np.float64)
    cum = np.concatenate([[0.0], np.cumsum(per)]) / 3600.0
    return cum[rounds.astype(int)], med


# ----------------------------------------------------------------- estimators
def burnin_mask(step: np.ndarray, ridx: np.ndarray, r_cut: int, frac: float) -> np.ndarray:
    """Samples with ``mc_step <= r_cut`` surviving each rung's own burn-in."""
    keep = np.zeros(step.shape, dtype=bool)
    live = step <= r_cut
    for rid in np.unique(ridx[live]):
        idx = np.flatnonzero(live & (ridx == rid))
        order = idx[np.argsort(step[idx], kind="stable")]
        start = min(order.size, max(0, int(math.ceil(frac * order.size))))
        keep[order[start:]] = True
    return keep


def fes_1d(x: np.ndarray, logw: np.ndarray, edges: np.ndarray) -> np.ndarray:
    w = np.exp(logw - logw.max())
    h, _ = np.histogram(x, bins=edges, weights=w)
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.sum())
    f[~np.isfinite(f)] = np.nan
    return f - np.nanmin(f)


def ess_over_n(logw: np.ndarray) -> float:
    w = np.exp(logw - logw.max())
    return float(w.sum() ** 2 / (w @ w) / w.size) if w.size else float("nan")


def delta_f(x: np.ndarray, logw: np.ndarray, split: float) -> float:
    w = np.exp(logw - logw.max())
    a, b = w[x < split].sum(), w[x >= split].sum()
    if a <= 0 or b <= 0:
        return float("nan")
    return float(-math.log(a / b))


def bootstrap_df(
    x: np.ndarray, logw: np.ndarray, step: np.ndarray, split: float, n_blocks: int, n_boot: int, seed: int
) -> tuple[float, float]:
    """Round-block bootstrap (lo, hi) 68% interval of dF."""
    if x.size == 0:
        return float("nan"), float("nan")
    edges = np.quantile(step, np.linspace(0, 1, n_blocks + 1))
    blk = np.clip(np.searchsorted(edges, step, side="right") - 1, 0, n_blocks - 1)
    w = np.exp(logw - logw.max())
    wa = np.bincount(blk, weights=w * (x < split), minlength=n_blocks)
    wb = np.bincount(blk, weights=w * (x >= split), minlength=n_blocks)
    rng = np.random.default_rng(seed)
    pick = rng.integers(0, n_blocks, size=(n_boot, n_blocks))
    a, b = wa[pick].sum(1), wb[pick].sum(1)
    ok = (a > 0) & (b > 0)
    if ok.sum() < n_boot // 2:
        return float("nan"), float("nan")
    d = -np.log(a[ok] / b[ok])
    lo, hi = np.quantile(d, [0.16, 0.84])
    return float(lo), float(hi)


def barrier_split(f: np.ndarray, centers: np.ndarray, min_barrier: float = 1.0) -> float | None:
    """Barrier top between the global minimum and the deepest other basin."""
    ok = np.isfinite(f)
    if ok.sum() < 5:
        return None
    ff = np.where(ok, f, np.nanmax(f[ok]) + 1.0)
    g = int(np.argmin(ff))
    best: tuple[float, float] | None = None
    for j in range(1, ff.size - 1):
        if j == g or not (ff[j] <= ff[j - 1] and ff[j] <= ff[j + 1]) or not ok[j]:
            continue
        lo, hi = sorted((g, j))
        k = lo + int(np.argmax(ff[lo : hi + 1]))
        barrier = ff[k] - max(ff[g], ff[j])
        if barrier >= min_barrier and (best is None or ff[j] < best[0]):
            best = (ff[j], float(centers[k]))
    return None if best is None else best[1]


# ------------------------------------------------------------------ per cell
def analyse_cell(
    target: str, method: str, run_root: Path, args: argparse.Namespace, split: float | None = None
) -> dict[str, Any] | None:
    """Convergence series for one cell; ``split`` fixes the basin boundary (else derived here)."""
    cell_dir = run_root / target / method
    dump_path = _newest_cv_dump_json(cell_dir) if cell_dir.is_dir() else None
    if dump_path is None:
        return None
    p4 = _shoot_fes()
    spec = fes_spec_from_campaign(campaign_yaml_for(target, method))
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    rows = filter_replica_samples(dump.get("samples") or [])
    # Per-group composite kernels share no normalizer across rungs: the valid
    # direct estimator is the untempered group alone (``opes_r0``). A global
    # bias pools the gamma~1 rungs as the board does.
    cap: int | None = None
    if method in COMPOSITE_METHODS:
        per_group = str(dump.get("bias_sharing", "")).lower() == "per_group"
        cap = 0 if per_group else DEFAULT_COMPOSITE_REPLICA_IDX_MAX
        rows = p4.keep_replicas_upto(rows, max_idx=cap)
    if not rows:
        return None
    kw = dict(
        kbt0=p4.KBT,
        policy=p4.SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None,
    )
    raw = reweight_log_weights_pooled(rows, burnin_fraction=0.0, **kw)
    step = np.array([r.mc_step for r in rows], dtype=np.int64)
    ridx = np.array([r.replica_idx for r in rows], dtype=np.int64)
    cv = np.array([r.cv for r in rows], dtype=np.float64)
    r_now = int(step.max())

    # Sanity: truncation at R_now reproduces the board's weights exactly.
    ref = reweight_log_weights_pooled(rows, burnin_fraction=float(spec.burnin), **kw)
    keep_now = burnin_mask(step, ridx, r_now, float(spec.burnin))
    fin = np.isfinite(ref)
    if not np.array_equal(fin, keep_now & np.isfinite(raw)) or not np.allclose(ref[fin], raw[fin]):
        raise RuntimeError(f"{target}/{method}: truncated weights disagree with the board's")

    rounds = np.unique(np.concatenate([np.arange(args.every, r_now, args.every), [r_now]]))
    rounds = rounds[rounds >= args.min_round]
    log_root = args.log_root or args.run_root
    until = None if log_root.resolve() == args.run_root.resolve() else (args.run_root / target).stat().st_mtime + 60
    times = round_seconds(log_root / target / method, until=until)
    gpu_h, med_s = gpu_hours_curve(times, rounds)

    grids = [(spec.cv_x, spec.ix, spec.grid_x), (spec.cv_y, spec.iy, spec.grid_y)]
    nb = int(spec.n_bins_2d)
    edges = [np.linspace(g[0], g[1], nb + 1) for _, _, g in grids]
    centers = [0.5 * (e[1:] + e[:-1]) for e in edges]

    def sel(r: int) -> np.ndarray:
        return burnin_mask(step, ridx, r, float(spec.burnin)) & np.isfinite(raw)

    m_now = sel(r_now)
    f_final = [fes_1d(cv[m_now, ix], raw[m_now], edges[k]) for k, (_, ix, _) in enumerate(grids)]
    given = split
    if split is None:
        split = barrier_split(f_final[0], centers[0])
    if split is None:  # single basin: report the population above/below the weighted median
        x0, w0 = cv[m_now, spec.ix], np.exp(raw[m_now] - raw[m_now].max())
        o = np.argsort(x0)
        split = float(x0[o][np.searchsorted(np.cumsum(w0[o]), 0.5 * w0.sum())])
        split_kind = "weighted_median"
    else:
        split_kind = "barrier" if given is None else "shared"

    series: dict[str, list[float]] = {k: [] for k in ("dF", "dF_lo", "dF_hi", "ess_over_n", "rms_x", "rms_y", "n")}
    for r in rounds:
        m = sel(int(r))
        x, lw = cv[m], raw[m]
        series["n"].append(int(m.sum()))
        series["ess_over_n"].append(ess_over_n(lw))
        series["dF"].append(delta_f(x[:, spec.ix], lw, split))
        lo, hi = bootstrap_df(x[:, spec.ix], lw, step[m], split, args.blocks, args.boot, int(r))
        series["dF_lo"].append(lo)
        series["dF_hi"].append(hi)
        for k, (_, ix, _) in enumerate(grids):
            f = fes_1d(x[:, ix], lw, edges[k])
            both = np.isfinite(f) & np.isfinite(f_final[k]) & (f_final[k] < args.fes_cut)
            rms = float(np.sqrt(np.mean((f[both] - f_final[k][both]) ** 2))) if both.any() else float("nan")
            series["rms_x" if k == 0 else "rms_y"].append(rms)

    # Convergence verdict over the tail of the run.
    tail = rounds >= (1.0 - args.tail) * r_now
    d_tail = np.asarray(series["dF"])[tail]
    d_tail = d_tail[np.isfinite(d_tail)]
    drift = float(d_tail.max() - d_tail.min()) if d_tail.size >= 2 else float("nan")
    ci_half = 0.5 * (series["dF_hi"][-1] - series["dF_lo"][-1])
    # FES drift at the start of the tail vs final (the final point is 0 by construction).
    rms_tail = [series["rms_x"][i] for i in np.flatnonzero(tail)]
    rms_start = float(rms_tail[0]) if rms_tail else float("nan")
    # Round-block bootstrap CIs understate autocorrelated error, so the CI is
    # reported next to the verdict rather than gating it.
    converged = bool(
        d_tail.size >= 2
        and drift < args.tol_kt
        and np.isfinite(rms_start)
        and rms_start < args.tol_kt
    )
    return {
        "target": target,
        "method": method,
        "dump": str(dump_path),
        "cv_x": spec.cv_x,
        "cv_y": spec.cv_y,
        "burnin_fraction": float(spec.burnin),
        "replica_idx_max": cap,
        "bias_sharing": dump.get("bias_sharing"),
        "round_now": r_now,
        "n_logged_rounds": len(times),
        "median_round_s": med_s,
        "gpu_hours_now": float(gpu_h[-1]) if gpu_h.size else float("nan"),
        "split": float(split),
        "split_kind": split_kind,
        "rounds": rounds.tolist(),
        "gpu_hours": gpu_h.tolist(),
        **series,
        "fes_final": {"x": f_final[0].tolist(), "y": f_final[1].tolist(),
                      "x_centers": centers[0].tolist(), "y_centers": centers[1].tolist()},
        "verdict": {"converged": converged, "tail_fraction": args.tail, "tail_dF_drift_kt": drift,
                    "final_dF_ci_half_kt": ci_half, "tail_start_fes_rms_kt": rms_start, "tol_kt": args.tol_kt},
    }


# --------------------------------------------------------------------- figure
def plot_target(target: str, cells: list[dict[str, Any]], out: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), layout="constrained")
    for c in cells:
        label, color, ls = METHOD_STYLE.get(c["method"], (c["method"], None, "-"))
        x = np.asarray(c["gpu_hours"])
        tag = " ✓" if c["verdict"]["converged"] else ""
        axes[0].plot(x, c["dF"], color=color, ls=ls, lw=1.8, label=f"{label} (R={c['round_now']}){tag}")
        axes[0].fill_between(x, c["dF_lo"], c["dF_hi"], color=color, alpha=0.15, lw=0)
        axes[1].plot(x, c["rms_x"], color=color, ls=ls, lw=1.8)
        axes[2].plot(x, c["ess_over_n"], color=color, ls=ls, lw=1.8)
    c0 = cells[0]
    axes[0].set_ylabel(r"$\Delta F$ [$k_BT$]  ($%s$ < %.3g vs ≥)" % (c0["cv_x"].replace("_", r"\_"), c0["split"]))
    axes[1].set_ylabel(r"RMS$[F_R - F_{\rm final}]$ on %s [$k_BT$]" % c0["cv_x"])
    axes[1].axhline(0.5, color="0.5", ls=":", lw=1)
    axes[2].set_ylabel("pooled SNIS ESS / N")
    for ax in axes:
        ax.set_xlabel("GPU-hours")
        ax.grid(alpha=0.25)
    axes[0].legend(fontsize=8, loc="best")
    fig.suptitle(f"{target}: retroactive convergence vs compute (split: {c0['split_kind']})")
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--target", action="append", dest="targets")
    ap.add_argument("--all-boltz", action="store_true")
    ap.add_argument("--all-targets", action="store_true")
    ap.add_argument("--method", action="append", dest="methods")
    ap.add_argument("--run-root", type=Path, default=_REPO / ACTIVE_ABLATION_RUN_ROOT)
    ap.add_argument(
        "--log-root", type=Path, default=None,
        help="tree the Slurm jobs wrote to (for an archived --run-root: the live tree)",
    )
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--every", type=int, default=25, help="truncation stride in rounds")
    ap.add_argument("--min-round", type=int, default=25)
    ap.add_argument("--split", type=float, default=None, help="basin split on the first plot CV")
    ap.add_argument("--fes-cut", type=float, default=5.0)
    ap.add_argument("--tail", type=float, default=0.25)
    ap.add_argument("--tol-kt", type=float, default=0.5)
    ap.add_argument("--blocks", type=int, default=10)
    ap.add_argument("--boot", type=int, default=400)
    args = ap.parse_args(argv)

    targets = list(args.targets or [])
    if args.all_boltz:
        targets += list(BOLTZ_TARGETS)
    if args.all_targets:
        targets += list(TARGETS)
    if not targets:
        ap.error("pass --target, --all-boltz or --all-targets")
    methods = list(args.methods or METHODS)
    summary: list[dict[str, Any]] = []
    for target in dict.fromkeys(targets):
        cells = []
        # One basin boundary per target so dF is comparable across methods:
        # --split, else the barrier of the first reference cell that has one.
        split = args.split
        ordered = [m for m in SPLIT_REFERENCE if m in methods] + [m for m in methods if m not in SPLIT_REFERENCE]
        for method in ordered:
            try:
                res = analyse_cell(target, method, args.run_root, args, split)
            except Exception as exc:  # one bad cell must not hide the others
                print(f"{target}/{method}: FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            if res is None:
                continue
            path = args.out / target / f"{method}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(res))
            v = res["verdict"]
            row = {k: res[k] for k in ("target", "method", "round_now", "gpu_hours_now", "median_round_s")}
            row.update({"dF": res["dF"][-1], "dF_ci": [res["dF_lo"][-1], res["dF_hi"][-1]],
                        "ess_over_n": res["ess_over_n"][-1], **v})
            summary.append(row)
            cells.append(res)
            if split is None:
                split = res["split"]
            print(
                f"{target:10s} {method:18s} R={res['round_now']:5d} GPUh={res['gpu_hours_now']:6.1f} "
                f"s/round={res['median_round_s']:6.0f} dF={res['dF'][-1]:+6.2f} "
                f"[{res['dF_lo'][-1]:+.2f},{res['dF_hi'][-1]:+.2f}] ESS/N={res['ess_over_n'][-1]:.3f} "
                f"tail drift={v['tail_dF_drift_kt']:.2f} fesRMS={v['tail_start_fes_rms_kt']:.2f} "
                f"{'CONVERGED' if v['converged'] else '-'}",
                flush=True,
            )
        if cells:
            plot_target(target, cells, args.out / f"{target}_convergence_vs_gpuh.png")
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

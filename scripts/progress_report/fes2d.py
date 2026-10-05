"""2-D reweighted FES per ablation cell, for the progress page. Read-only on run data.

Weights follow scripts/convergence_from_dump.py (board policy: per-rung burn-in,
composite cells restricted to the untempered group when the bias is per group).
Every set contributes the cells of its roots; where a set spans several roots (archives),
the cell that got furthest is used. One view (axis range) per target *and run set* is
shared by that set's methods, so panels of a set are comparable; sets whose CV definitions
differ (run sets 1-2 measured other RMSDs than set 3) do not share axes. The two plotted CVs
are the campaign's bias CVs (``study.fes.cv_names``), located by name in the dump's stored
columns, so a dump whose columns are in another order is read correctly.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from scripts.progress_report.common import CODE_ROOT, EXTRA_CAMPAIGNS, METHODS, TARGETS, RunSet, ensure_paths

ensure_paths()

from scripts.plot_ablation_5x11_system_fes import (  # noqa: E402
    COMPOSITE_METHODS,
    DEFAULT_COMPOSITE_REPLICA_IDX_MAX,
    _newest_cv_dump_json,
    _shoot_fes,
    fes_spec_from_campaign,
)
from scripts.plot_ablation_5x11_system_fes import campaign_yaml_for as _matrix_campaign_yaml_for  # noqa: E402
from tps_cofolding.evaluation.tps.oneopes_fes import (  # noqa: E402
    filter_replica_samples,
    reweight_log_weights_pooled,
)

NB = 88


def campaign_yaml_for(target: str, method: str) -> Path:
    """Campaign file of a cell: the 5 x 11 matrix's, or an added target's (``common.EXTRA_CAMPAIGNS``)."""
    if target in EXTRA_CAMPAIGNS:
        from scripts.ablation_matrix import METHOD_YAML_SUFFIX

        return CODE_ROOT / EXTRA_CAMPAIGNS[target].format(suffix=METHOD_YAML_SUFFIX[method])
    return _matrix_campaign_yaml_for(target, method)
CAP = 60.0  # effectively uncapped: the page decides what to show


def _axes(stored: list[str], wanted: list[str]) -> tuple[int, int, str, str]:
    """Column indices and names of the two plotted CVs.

    ``wanted`` (the campaign's bias CVs) when the dump stores both, else the
    dump's first two columns: an old dump that predates a CV change keeps its
    own axes rather than being read in another dump's order.
    """
    if len(wanted) >= 2 and wanted[0] in stored and wanted[1] in stored:
        return stored.index(wanted[0]), stored.index(wanted[1]), wanted[0], wanted[1]
    return 0, 1, stored[0], stored[1]


def _campaign_cv_names(yaml_path: Path) -> list[str]:
    import yaml

    cfg = yaml.safe_load(Path(yaml_path).read_text(encoding="utf-8")) or {}
    fes = (cfg.get("study") or {}).get("fes") or {}
    return [str(n) for n in (fes.get("cv_names") or fes.get("dump_cvs") or [])]


def load(cell_dir: Path, target: str, method: str) -> dict[str, Any] | None:
    """Weighted CV samples of a cell from its newest CV dump, or None when it has no usable dump."""
    dump_path = _newest_cv_dump_json(cell_dir) if cell_dir.is_dir() else None
    if dump_path is None:
        return None
    p4 = _shoot_fes()
    yaml_path = campaign_yaml_for(target, method)
    spec = fes_spec_from_campaign(yaml_path)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    stored = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    ix, iy, cv_x, cv_y = (
        _axes(stored, _campaign_cv_names(yaml_path)) if len(stored) >= 2 else (spec.ix, spec.iy, spec.cv_x, spec.cv_y)
    )
    rows = filter_replica_samples(dump.get("samples") or [])
    if method in COMPOSITE_METHODS:
        per_group = str(dump.get("bias_sharing", "")).lower() == "per_group"
        cap = 0 if per_group else DEFAULT_COMPOSITE_REPLICA_IDX_MAX
        rows = p4.keep_replicas_upto(rows, max_idx=cap)
    if not rows:
        return None
    logw = reweight_log_weights_pooled(
        rows,
        burnin_fraction=float(spec.burnin),
        kbt0=p4.KBT,
        policy=p4.SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"),
        bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None,
    )
    cv = np.array([r.cv for r in rows], dtype=np.float64)[:, [ix, iy]]
    step = np.array([r.mc_step for r in rows], dtype=np.int64)
    ok = np.isfinite(logw) & np.isfinite(cv).all(1)
    if ok.sum() < 50:
        return None
    w = np.exp(logw[ok] - logw[ok].max())
    return {
        "cv": cv[ok],
        "w": w,
        "step": step[ok],
        # identity of each sample, to match it to a dumped structure (basin_structures.py)
        "rep": np.array([r.replica_idx for r in rows], dtype=np.int64)[ok],
        "walker": np.array([r.walker_idx for r in rows], dtype=np.int64)[ok],
        "round": int(step.max()),
        "n": int(ok.sum()),
        "ess": float(w.sum() ** 2 / (w @ w) / w.size),
        "cv_x": cv_x,
        "cv_y": cv_y,
        "dump": str(dump_path),
        "mtime": dump_path.stat().st_mtime,
    }


def wquant(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def compute(
    repo_root: Path,
    run_sets: list[RunSet],
    log: Callable[[str], None] = lambda s: print(s, flush=True),
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for target in TARGETS:
        cells: dict = {}
        for rs in run_sets:
            for method in METHODS:
                best = None
                for root in rs.ablation_roots:
                    try:
                        got = load(repo_root / root / target / method, target, method)
                    except Exception as exc:  # noqa: BLE001
                        log(f"skip {root}/{target}/{method}: {type(exc).__name__}: {exc}")
                        got = None
                    if got is not None and (best is None or got["round"] > best["round"]):
                        got["root"] = root
                        best = got
                if best is not None:
                    cells[(rs.key, method)] = best
                    log(f"{rs.key:8s} {target:10s} {method:18s} R={best['round']:6d} n={best['n']:7d} ess/n={best['ess']:.3f}")
        if not cells:
            continue
        # One view per target and set: where the reweighted mass of that set's cells lives.
        views: dict[str, dict[str, Any]] = {}
        bins: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for rs in run_sets:
            in_set = [c for (sk, _m), c in cells.items() if sk == rs.key]
            if not in_set:
                continue
            lo = np.array([min(wquant(c["cv"][:, k], c["w"], 0.002) for c in in_set) for k in range(2)])
            hi = np.array([max(wquant(c["cv"][:, k], c["w"], 0.998) for c in in_set) for k in range(2)])
            pad = 0.08 * (hi - lo)
            lo, hi = lo - pad, hi + pad
            bins[rs.key] = (np.linspace(lo[0], hi[0], NB + 1), np.linspace(lo[1], hi[1], NB + 1))
            views[rs.key] = {"cv_x": in_set[0]["cv_x"], "cv_y": in_set[0]["cv_y"],
                             "x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])]}
        latest = views[[rs.key for rs in run_sets if rs.key in views][-1]]
        entry = {**latest, "nb": NB, "views": views, "cells": {}}
        for (set_key, method), c in cells.items():
            ex, ey = bins[set_key]
            h, _, _ = np.histogram2d(c["cv"][:, 0], c["cv"][:, 1], bins=[ex, ey], weights=c["w"])
            inside = float(h.sum() / c["w"].sum())
            with np.errstate(divide="ignore"):
                f = -np.log(h / h.max())  # no smoothing: a bin's estimate comes from its own samples
            f[~np.isfinite(f) | (f > CAP)] = np.nan
            # 1-D marginal along x, unsmoothed.
            hx = h.sum(1)
            with np.errstate(divide="ignore"):
                fx = -np.log(hx / hx.max())
            fx[~np.isfinite(fx)] = np.nan
            entry["cells"].setdefault(set_key, {})[method] = {
                "round": c["round"], "n": c["n"], "ess": round(c["ess"], 4), "inside": round(inside, 4),
                "root": c["root"], "mtime": c["mtime"],
                # rows are y (top to bottom handled in the page), columns x
                "f": [[None if np.isnan(v) else round(float(v), 1) for v in f[:, j]] for j in range(NB)],
                "fx": [None if np.isnan(v) else round(float(v), 2) for v in fx],
            }
        result[target] = entry
    return result

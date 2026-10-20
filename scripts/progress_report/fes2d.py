"""2-D reweighted FES per ablation cell, for the progress page. Read-only on run data.

Weights follow scripts/convergence_from_dump.py (board policy: per-rung burn-in,
composite cells restricted to the untempered group when the bias is per group).
Every set contributes the cells of its roots; where a set spans several roots (archives),
the cell that got furthest is used. One view (axis range) per target *and run set* is
shared by that set's methods, so panels of a set are comparable; sets whose CV definitions
differ (run sets 1-2 measured other RMSDs than set 3) do not share axes. The two plotted CVs
are the campaign's bias CVs (``study.fes.cv_names``), located by name in the dump's stored
columns, so a dump whose columns are in another order is read correctly.

Each target also gets a *full-extent* view per set (``views_full``, and ``full`` in every cell):
axes from where the samplers went (unweighted pooled samples of all the set's cells, 0.05 to
99.95%), not from where the reweighted mass is, and no cap on F. The default view clips the
high-F regions the biased cells explored.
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
FULL_Q = 0.0005  # full-extent view: unweighted pooled quantiles, so a few stray samples do not set the axes
FULL_PAD = 0.03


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


def load(cell_dir: Path, target: str, method: str, estimator: str = "snis",
         normalization: str = "pooled", bias_timing: str | None = None) -> dict[str, Any] | None:
    """Weighted CV samples of a cell from its newest CV dump, or None when it has no usable dump.

    ``estimator`` (``snis`` | ``mbar``) and ``normalization`` (``pooled`` |
    ``per_walker``) are described in :mod:`scripts.progress_report.mbar_weights`;
    ``snis`` / ``pooled`` with ``bias_timing="post"`` goes through the original code. Any other
    choice adds ``estimator_used``, ``normalization_used``, ``estimator_info``
    and ``f_se_fn`` (``(ex, ey) -> per-bin standard errors``) to the result. ``bias_timing`` (``post`` |
    ``pre``, default ``mbar_weights.DEFAULT_BIAS_TIMING``) picks the bias a sample is reweighted with: the
    dump's (after its round's deposit) or the one it was drawn under (``mbar_weights.pre_deposit_rows``).
    """
    from scripts.progress_report import mbar_weights

    timing = mbar_weights.DEFAULT_BIAS_TIMING if bias_timing is None else bias_timing
    if not mbar_weights.uses_todays_code(estimator, normalization, timing):
        return _load_alt(cell_dir, target, method, estimator, normalization, timing)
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
    cv_all = np.array([r.cv for r in rows], dtype=np.float64)
    cv = cv_all[:, [ix, iy]]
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
        # every stored column, for the page's free choice of axes (fes_pairs)
        "cv_all": cv_all[ok] if len(stored) == cv_all.shape[1] else None,
        "names": stored if len(stored) == cv_all.shape[1] else [],
        "dump": str(dump_path),
        "mtime": dump_path.stat().st_mtime,
    }


def _hist_bin(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Bin of each value as ``np.histogram`` assigns it (last edge inclusive), ``-1`` outside."""
    nb = len(edges) - 1
    i = np.searchsorted(edges, x, side="right") - 1
    i[x == edges[-1]] = nb - 1
    i[~np.isfinite(x) | (x < edges[0]) | (x > edges[-1])] = -1
    return i


def _load_alt(cell_dir: Path, target: str, method: str, estimator: str, normalization: str,
              bias_timing: str = "post") -> dict[str, Any] | None:
    """``load`` under a non-default estimator or normalisation (``mbar_weights.alt_weights``)."""
    from scripts.progress_report import mbar_weights
    from tps_cofolding.evaluation.tps.oneopes_fes import _post_burnin_indices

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
    if method in COMPOSITE_METHODS and estimator == "snis":
        per_group = str(dump.get("bias_sharing", "")).lower() == "per_group"
        cap = 0 if per_group else DEFAULT_COMPOSITE_REPLICA_IDX_MAX
        rows = p4.keep_replicas_upto(rows, max_idx=cap)
    if not rows:
        return None
    scales = p4.bias_scale_by_replica(dump) or None
    rows_w, timing = (mbar_weights.pre_deposit_rows(rows, dump_path) if bias_timing == "pre"
                      else (rows, {"bias_timing_used": "post"}))
    raw = reweight_log_weights_pooled(
        rows_w, burnin_fraction=0.0, kbt0=p4.KBT, policy=p4.SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"), bias_scale_by_replica=scales,
    )
    del rows_w
    cv_all = np.array([r.cv for r in rows], dtype=np.float64)
    cv = cv_all[:, [ix, iy]]
    keep = np.zeros(len(rows), dtype=bool)
    keep[_post_burnin_indices(rows, burnin_fraction=float(spec.burnin))] = True  # each rung's own cut
    keep &= np.isfinite(cv).all(1)
    cw = mbar_weights.alt_weights(
        rows, method=method, dump=dump, dump_path=dump_path, cell_dir=cell_dir, keep=keep, snis_raw=raw,
        estimator=estimator, normalization=normalization, bias_scale_by_replica=scales,
        log=lambda s: print(s, flush=True),
    )
    cw.info["bias_timing"] = timing
    logw = cw.log_w
    step = np.array([r.mc_step for r in rows], dtype=np.int64)
    ok = np.isfinite(logw) & np.isfinite(cv).all(1)
    if ok.sum() < 50:
        return None
    w = np.exp(logw[ok] - logw[ok].max())

    def f_se_fn(ex: np.ndarray, ey: np.ndarray) -> dict[str, Any]:
        """Per-bin standard errors of the displayed ``F - F_min`` on the bins ``ex`` x ``ey`` (page layout)."""
        bx, by = _hist_bin(cv[ok, 0], ex), _hist_bin(cv[ok, 1], ey)
        nby = len(ey) - 1
        flat = np.where((bx >= 0) & (by >= 0), bx * nby + by, -1)
        e = cw.bin_errors(ok, flat, (len(ex) - 1) * nby)
        kind = "mbar_asymptotic" if "se_rel_analytic" in e else "between_walker"
        se = e.get("se_rel_analytic", e.get("se_rel_walker"))
        out: dict[str, Any] = {"f_se_kind": kind}
        if se is not None:
            g = np.asarray(se).reshape(len(ex) - 1, nby)
            out["f_se"] = [[None if not np.isfinite(v) else round(float(v), 2) for v in g[:, j]] for j in range(nby)]
        if kind == "mbar_asymptotic" and e.get("se_rel_walker") is not None:
            g = np.asarray(e["se_rel_walker"]).reshape(len(ex) - 1, nby)
            out["f_se_walker"] = [[None if not np.isfinite(v) else round(float(v), 2) for v in g[:, j]] for j in range(nby)]
        return out

    return {
        "cv": cv[ok],
        "w": w,
        "step": step[ok],
        "rep": np.array([r.replica_idx for r in rows], dtype=np.int64)[ok],
        "walker": np.array([r.walker_idx for r in rows], dtype=np.int64)[ok],
        "round": int(step.max()),
        "n": int(ok.sum()),
        "ess": float(w.sum() ** 2 / (w @ w) / w.size),
        "cv_x": cv_x,
        "cv_y": cv_y,
        "cv_all": cv_all[ok] if len(stored) == cv_all.shape[1] else None,
        "names": stored if len(stored) == cv_all.shape[1] else [],
        "dump": str(dump_path),
        "mtime": dump_path.stat().st_mtime,
        "estimator_used": cw.estimator_used,
        "normalization_used": cw.normalization_used,
        "estimator_info": cw.info,
        "f_se_fn": f_se_fn,
        "weights": cw,  # the CellWeights behind w (rows: the dump's samples, selection: ok)
        "ok": ok,
        "bias_timing_used": timing.get("bias_timing_used"),
    }


def full_view(in_set: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    """Axis range of the full-extent view: where the samplers went, all cells pooled without weights."""
    allcv = np.concatenate([c["cv"] for c in in_set])
    lo, hi = np.quantile(allcv, FULL_Q, axis=0), np.quantile(allcv, 1 - FULL_Q, axis=0)
    pad = FULL_PAD * (hi - lo)
    return lo - pad, hi + pad


def surface(cv: np.ndarray, w: np.ndarray, ex: np.ndarray, ey: np.ndarray, cap: float) -> dict[str, Any]:
    """Page format of one reweighted surface on the given bins: ``f[y][x]``, the x marginal, the mass inside."""
    h, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[ex, ey], weights=w)
    inside = float(h.sum() / w.sum())
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.max())  # no smoothing: a bin's estimate comes from its own samples
    f[~np.isfinite(f) | (f > cap)] = np.nan
    hx = h.sum(1)
    with np.errstate(divide="ignore"):
        fx = -np.log(hx / hx.max())
    fx[~np.isfinite(fx)] = np.nan
    nb = len(ex) - 1
    return {
        "inside": round(inside, 4),
        # rows are y (top to bottom handled in the page), columns x
        "f": [[None if np.isnan(v) else round(float(v), 1) for v in f[:, j]] for j in range(nb)],
        "fx": [None if np.isnan(v) else round(float(v), 2) for v in fx],
    }


PAIR_NB = 64


def _pair_rows(c: dict[str, Any], a: int, b: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Columns ``a`` and ``b`` and the weights of the rows where both exist.

    A cell resumed with extra dump CVs reads NaN in those columns for the rounds before the resume (the CV was not
    computed then), so a pair that includes one uses only the rounds after it.
    """
    x, y, w = c["cv_all"][:, a], c["cv_all"][:, b], c["w"]
    ok = np.isfinite(x) & np.isfinite(y)
    return (x, y, w) if ok.all() else (x[ok], y[ok], w[ok])




def _pack16(a: np.ndarray, scale: float) -> str:
    """``a[y, x]`` -> zlib + base64 of little-endian uint16 (value / scale), 65535 = no value."""
    import base64
    import zlib

    q = np.full(a.shape, 65535, dtype="<u2")
    ok = np.isfinite(a)
    q[ok] = np.minimum(np.rint(a[ok] / scale), 65534).astype("<u2")
    return base64.b64encode(zlib.compress(np.ascontiguousarray(q).tobytes(), 9)).decode("ascii")


def pair_surfaces(in_set: dict[str, dict[str, Any]], names: list[str]) -> dict[str, Any]:
    """Every pair of stored CVs of one target and set, in the basin and the full-extent view.

    ``in_set`` maps method -> loaded cell (``load``). No bootstrap: each bin carries F and its effective
    sample count. Surfaces are packed rows of y (uint16: F in 0.05 kBT steps, effective samples as integers).
    """
    out: dict[str, Any] = {}
    cells = {m: c for m, c in in_set.items() if c.get("cv_all") is not None and c["names"] == names}
    if not cells:
        return out
    k = len(names)
    for a in range(k):
        for b in range(a + 1, k):  # each unordered pair once; the page transposes for swapped axes
            key = f"{names[a]}|{names[b]}"
            views: dict[str, Any] = {}
            for vname in ("basin", "full"):
                if vname == "basin":
                    rows = {m: _pair_rows(c, a, b) for m, c in cells.items()}
                    rows = {m: r for m, r in rows.items() if len(r[2]) >= 50}
                    if not rows:
                        continue
                    lo = np.array([min(wquant(r[j], r[2], 0.002) for r in rows.values()) for j in (0, 1)])
                    hi = np.array([max(wquant(r[j], r[2], 0.998) for r in rows.values()) for j in (0, 1)])
                    pad = 0.08 * (hi - lo)
                else:
                    rows = {m: _pair_rows(c, a, b) for m, c in cells.items()}
                    rows = {m: r for m, r in rows.items() if len(r[2]) >= 50}
                    if not rows:
                        continue
                    allcv = np.concatenate([np.c_[r[0], r[1]] for r in rows.values()])
                    lo, hi = np.quantile(allcv, FULL_Q, axis=0), np.quantile(allcv, 1 - FULL_Q, axis=0)
                    pad = FULL_PAD * (hi - lo)
                lo, hi = lo - pad, hi + pad
                if not (np.all(np.isfinite([lo, hi])) and np.all(hi > lo)):
                    continue
                ex, ey = np.linspace(lo[0], hi[0], PAIR_NB + 1), np.linspace(lo[1], hi[1], PAIR_NB + 1)
                vc: dict[str, Any] = {}
                for m, c in cells.items():
                    if m not in rows:
                        continue
                    x, y, w = rows[m]
                    h, _, _ = np.histogram2d(x, y, bins=[ex, ey], weights=w)
                    h2, _, _ = np.histogram2d(x, y, bins=[ex, ey], weights=w * w)
                    with np.errstate(divide="ignore", invalid="ignore"):
                        f = -np.log(h / h.max())
                        ne = np.where(h2 > 0, h * h / h2, np.nan)
                    f[~np.isfinite(f)] = np.nan
                    vc[m] = {"f": _pack16(f.T, 0.05), "ne": _pack16(ne.T, 1.0),
                             "inside": round(float(h.sum() / w.sum()), 4)}
                views[vname] = {"x": [float(lo[0]), float(hi[0])], "y": [float(lo[1]), float(hi[1])], "cells": vc}
            if views:
                out[key] = views
    return out


def wquant(x: np.ndarray, w: np.ndarray, q: float) -> float:
    o = np.argsort(x)
    c = np.cumsum(w[o])
    return float(x[o][np.searchsorted(c, q * c[-1])])


def compute(
    repo_root: Path,
    run_sets: list[RunSet],
    log: Callable[[str], None] = lambda s: print(s, flush=True),
    pairs_out: dict[str, Any] | None = None,
    estimator: str = "snis",
    normalization: str = "pooled",
    bias_timing: str | None = None,
) -> dict[str, Any]:
    """Per target: the shared and full-extent views and each cell's surfaces.

    ``pairs_out``, when given, receives every pair of stored CVs per target and set (``pair_surfaces``),
    for the page's free choice of axes. A non-default ``estimator`` / ``normalization`` (see ``load``)
    also records them per cell with the per-bin standard error of the default view's ``f`` (``f_se``).
    """
    from scripts.progress_report import mbar_weights

    alt = not mbar_weights.is_default(estimator, normalization)
    load_kw: dict[str, Any] = {"estimator": estimator, "normalization": normalization} if alt else {}
    if bias_timing is not None:
        load_kw["bias_timing"] = bias_timing
    result: dict[str, Any] = {}
    for target in TARGETS:
        cells: dict = {}
        for rs in run_sets:
            for method in METHODS:
                best = None
                for cdir, root in rs.cell_dirs(repo_root, target, method):
                    try:
                        got = load(cdir, target, method, **load_kw)
                    except Exception as exc:  # noqa: BLE001
                        log(f"skip {root}/{target}/{method}: {type(exc).__name__}: {exc}")
                        got = None
                    if got is not None and (best is None or got["round"] > best["round"]):
                        got["root"] = root
                        got["cell_dir"] = str(cdir)  # the directory itself: an override is not <root>/<target>/<method>
                        best = got
                if best is not None:
                    cells[(rs.key, method)] = best
                    log(f"{rs.key:8s} {target:10s} {method:18s} R={best['round']:6d} n={best['n']:7d} ess/n={best['ess']:.3f}")
        if not cells:
            continue
        # One view per target and set: where the reweighted mass of that set's cells lives.
        views: dict[str, dict[str, Any]] = {}
        views_full: dict[str, dict[str, Any]] = {}
        bins: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        bins_full: dict[str, tuple[np.ndarray, np.ndarray]] = {}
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
            flo, fhi = full_view(in_set)
            bins_full[rs.key] = (np.linspace(flo[0], fhi[0], NB + 1), np.linspace(flo[1], fhi[1], NB + 1))
            views_full[rs.key] = {"cv_x": in_set[0]["cv_x"], "cv_y": in_set[0]["cv_y"],
                                  "x": [float(flo[0]), float(fhi[0])], "y": [float(flo[1]), float(fhi[1])]}
        latest = views[[rs.key for rs in run_sets if rs.key in views][-1]]
        entry = {**latest, "nb": NB, "views": views, "views_full": views_full, "cells": {}}
        for (set_key, method), c in cells.items():
            entry["cells"].setdefault(set_key, {})[method] = {
                "round": c["round"], "n": c["n"], "ess": round(c["ess"], 4),
                "root": c["root"], "mtime": c["mtime"],
                "cell_dir": c.get("cell_dir"),  # fes2d_unc re-reads the dump from here (an override is not <root>/<target>/<method>)
                **surface(c["cv"], c["w"], *bins[set_key], CAP),
                "full": surface(c["cv"], c["w"], *bins_full[set_key], np.inf),
            }
            if alt:
                cell_entry = entry["cells"][set_key][method]
                cell_entry["estimator_used"] = c["estimator_used"]
                cell_entry["normalization_used"] = c["normalization_used"]
                try:
                    cell_entry.update(c["f_se_fn"](*bins[set_key]))
                except Exception as exc:  # noqa: BLE001 - an error bar must not cost the surface
                    log(f"no f_se for {set_key}/{target}/{method}: {type(exc).__name__}: {exc}")
            for heavy in ("f_se_fn", "weights"):  # the state tables are large; the surfaces are done
                c.pop(heavy, None)
        result[target] = entry
        if pairs_out is not None:
            for rs in run_sets:
                in_set = {m: c for (sk, m), c in cells.items() if sk == rs.key}
                names = next((c["names"] for c in in_set.values() if c.get("names")), [])
                if len(names) >= 2:
                    ps = pair_surfaces(in_set, names)
                    if ps:
                        t_out = pairs_out.setdefault(target, {"nb": PAIR_NB, "cvs": names, "default": [entry["cv_x"], entry["cv_y"]], "sets": {}})
                        t_out["sets"][rs.key] = ps
                        log(f"pairs {rs.key:8s} {target:10s} {len(ps)} axis pairs of {names}")
    return result

"""Run the all-pairs basin / saddle / string analysis on the cross-method MBAR surface of one condition.

The pair engine of the provisional atlas (``scripts.analysis.eftu_allpairs_20261101.pair_engine``) is used
unchanged for minima, curvature-checked saddles, strings and populations. What changes is its input: instead of
five per-method cells (each normalised on its own, combined by an ESS-weighted mean of -ln p with an i.i.d. veto
and a method-spread gate), it receives ONE cell, ``pooled``, holding every kept sample of every method with its
cross-method MBAR weight (:mod:`scripts.analysis.eftu_pooled_mbar.pool`). With one cell there is no veto, no
spread gate and no i.i.d./biased layer split; support is the pooled local ESS and the block-bootstrap error.
The bootstrap surfaces come from :mod:`scripts.analysis.eftu_pooled_mbar.bootstrap` (contiguous round blocks
resampled within each method, MBAR re-solved per replicate). The per-bin
error also carries two systematic terms from :mod:`scripts.analysis.eftu_pooled_mbar.variants` (leave-one-method-
out half-range, early/late half-difference), in place of the engine's method spread; bins whose total error
exceeds the engine's ``max_unc`` are explored but unresolved (``uncertainty_components.npz`` keeps them apart
from unexplored bins).

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.run_pairs --cond apo [--pairs dom_1exm__sw1_1exm ...] [--workers 3]
"""
from __future__ import annotations

import argparse
import json
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import OUT, ROOT

PAIR_MANIFEST = ROOT / "outputs/analysis/eftu_allpairs_20261101/inventory/pair_manifest.json"
# dump CV -> the pair engine's CV id (Å; the protein RMSDs are dumped in nm)
DUMP_TO_ID = {
    "rmsd_to_gdp_form": ("dom_1tui", 10.0), "rmsd_to_gtp_form": ("dom_1exm", 10.0),
    "rmsd_to_apo": ("pocket_1exm", 10.0), "rmsd_to_holo": ("pocket_holo", 10.0),
    "rmsd_to_gtp_switch1": ("sw1_1exm", 10.0), "rmsd_to_gdp_switch1": ("sw1_1tui", 10.0),
    "ligand_rmsd_mau_xtal": ("lig_mau", 1.0), "trna_rmsd_xtal": ("trna_1ttt", 1.0),
    "acceptor_rmsd_xtal": ("acceptor_1ttt", 1.0),
}
NUCLEOTIDE_ID = {"gdp": "lig_gdp", "aurodox": "lig_gdp", "gnp": "lig_gnp", "ternary": "lig_gnp"}
NUCLEOTIDE_STORED = {"gdp": "ligand_rmsd_gdp_xtal", "aurodox": "ligand_rmsd_gdp_xtal",
                     "gnp": "ligand_rmsd_gnp_xtal", "ternary": "ligand_rmsd_gnp_xtal"}
N_BLOCKS = 5


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def pooled_cell(cond: str, n_epochs: int = 10, tag: str = "") -> dict:
    stem = f"{cond}__K{n_epochs}" + (f"__{tag}" if tag else "")
    z = np.load(OUT / "pooled" / f"{stem}.npz")
    names = [str(n) for n in z["names"]]
    cv = np.asarray(z["cv"], dtype=np.float64)
    method = z["method"].astype(np.int64)
    step = z["step"].astype(np.int64)
    block = np.zeros(step.size, dtype=np.int64)
    for m in np.unique(method):
        sel = method == m
        lo, hi = step[sel].min(), step[sel].max() + 1
        # block j of every method shares id j: the engine's population bootstrap loops over ids 0..N_BLOCKS-1
        block[sel] = np.minimum(((step[sel] - lo) * N_BLOCKS) // max(hi - lo, 1), N_BLOCKS - 1)
    lw = np.asarray(z["log_w"], dtype=np.float64)
    w = np.exp(lw - lw.max())
    w /= w.sum()
    cell = {"lw": lw, "step": step, "walker": z["walker"].astype(np.int64), "block_id": block,
            "finite_lw_mask": np.ones(step.size, dtype=bool), "weights_norm": w,
            "source_method": method, "methods": [str(m) for m in z["methods"]],
            "meta": {"condition": cond, "estimator": "mbar_pooled_cross_method", "cell_key": f"{cond}/pooled",
                     "ess_kish": float(1.0 / np.sum(w ** 2)), "burnin_fraction": 0.4,
                     "source_cell_dir": str(OUT / "pooled" / f"{stem}.npz")}}
    for raw, (cid, scale) in DUMP_TO_ID.items():
        if raw in names:
            cell[cid] = cv[:, names.index(raw)] * scale
    if cond in NUCLEOTIDE_STORED and NUCLEOTIDE_STORED[cond] in names:
        cell["nucleotide_stored"] = cv[:, names.index(NUCLEOTIDE_STORED[cond])]
        cell[NUCLEOTIDE_ID[cond] + "_stored"] = cell["nucleotide_stored"]  # the pair engine's id for it
        core = nucleotide_core_min(cond, cell, cell["nucleotide_stored"])
        if core is not None:
            cell[NUCLEOTIDE_ID[cond]] = core
    for cid, arr in derived_cvs(cond, cell).items():
        cell[cid] = arr
    bpath = OUT / "pooled" / f"{stem}__bootstrap.npz"
    if bpath.is_file():
        cell["boot"] = []
        with np.load(bpath) as b:
            for r in sorted({k.split("_")[1] for k in b.files}):
                lb = np.asarray(b[f"lw_{r}"], dtype=np.float64)
                wb = np.exp(lb - lb.max())
                cell["boot"].append((np.asarray(b[f"idx_{r}"], dtype=np.int64), wb / wb.sum()))
    vpath = OUT / "pooled" / f"{stem}__variants.npz"
    if vpath.is_file():
        cell["variant_w"] = {}
        with np.load(vpath) as v:
            for name in v.files:
                lv = np.asarray(v[name], dtype=np.float64)
                wv = np.where(np.isfinite(lv), np.exp(lv - np.max(lv[np.isfinite(lv)])), 0.0)
                cell["variant_w"][name] = wv / wv.sum()
        # the i.i.d. draws alone (uniform weights): a direct estimate of the model law that needs no bias model,
        # the calibration of the pooled surface where they reach
        iid = (cell["source_method"] == cell["methods"].index("iid")).astype(np.float64)
        cell["variant_w"]["only_iid"] = iid / iid.sum()
    return cell


DERIVED_META = {"mc_step", "round", "walker", "row_index", "n_rows", "units", "definitions",
                "nuc_phi"}  # nuc_phi is an angle in (-pi, pi]; the engine would treat it as a plain distance


def derived_cvs(cond: str, cell: dict) -> dict[str, np.ndarray]:
    """CVs computed afterwards from the stored coordinates (``w1c_derived_cvs/cvs/<cond>__<method>.npz``: Rg,
    global RMSDs, domain distances and angles, ligand / tRNA-centred CVs), joined by (method, round, walker).
    Empty until every method of the condition has its file."""
    files = [OUT / "w1c_derived_cvs" / "cvs" / f"{cond}__{m}.npz" for m in cell["methods"]]
    if not all(f.is_file() for f in files):
        return {}
    out: dict[str, np.ndarray] = {}
    for i, f in enumerate(files):
        with np.load(f, allow_pickle=False) as z:
            keys = [k for k in z.files if k not in DERIVED_META and z[k].ndim == 1]
            lookup = {(int(r), int(w)): j for j, (r, w) in enumerate(zip(z["round"], z["walker"]))}
            sel = np.flatnonzero(cell["source_method"] == i)
            rows = np.array([lookup.get((int(cell["step"][k]), int(cell["walker"][k])), -1) for k in sel])
            if (rows < 0).any():
                raise ValueError(f"{f.name}: {int((rows < 0).sum())} pooled samples have no derived-CV row")
            # the derived file's terminal row must be the cell input's row of the same (round, walker)
            ci = np.load(OUT / "cells" / f"{cond}__{cell['methods'][i]}__K10.npz")
            term = {(int(r), int(w)): j for j, (r, w) in enumerate(zip(ci["step"], ci["walker"]))}
            want = np.array([term[(int(cell["step"][k]), int(cell["walker"][k]))] for k in sel])
            if "row_index" in z.files and not np.array_equal(np.asarray(z["row_index"])[rows], want):
                raise ValueError(f"{f.name}: derived-CV rows do not match the terminal rows of the pooled samples")
            for k in keys:
                out.setdefault(k, np.full(cell["step"].size, np.nan))[sel] = np.asarray(z[k], dtype=np.float64)[rows]
    return {k: v for k, v in out.items() if np.all(np.isfinite(v))}


def nucleotide_core_min(cond: str, cell: dict, stored: np.ndarray) -> np.ndarray | None:
    """The switch-free hard-minimum nucleotide-pose RMSD (``new_core_min``) of every pooled sample, joined by
    (method, round, walker) to ``xtal_rmsd/<cond>__<method>.npz`` (one row per terminal row, rows by round then
    walker). The join is checked against the campaign-time RMSD both files carry; ``None`` if any cell is missing."""
    out = np.full(cell["step"].size, np.nan)
    for i, m in enumerate(cell["methods"]):
        path = OUT / "xtal_rmsd" / f"{cond}__{m}.npz"
        if not path.is_file():
            return None
        with np.load(path) as x:
            rnd, core, xs = x["round"].astype(np.int64), x["new_core_min"], x["stored"]
        first = np.r_[0, np.flatnonzero(np.diff(rnd)) + 1]
        walker = np.arange(rnd.size) - np.repeat(first, np.diff(np.r_[first, rnd.size]))
        lookup = {(int(r), int(w)): j for j, (r, w) in enumerate(zip(rnd, walker))}
        sel = np.flatnonzero(cell["source_method"] == i)
        rows = np.array([lookup.get((int(cell["step"][k]), int(cell["walker"][k])), -1) for k in sel])
        if (rows < 0).any():
            raise ValueError(f"{cond}/{m}: {int((rows < 0).sum())} pooled samples have no xtal_rmsd row")
        bad = np.abs(xs[rows] - stored[sel]) > 1e-3
        if bad.any():
            raise ValueError(f"{cond}/{m}: join mismatch on {int(bad.sum())} rows (stored RMSD differs)")
        out[sel] = core[rows]
    return out


def method_cells(pooled: dict, cond: str, n_epochs: int = 10) -> dict[str, dict]:
    """Per-method views of the pooled set (pooled weights), for the representative-structure lookup only."""
    out = {}
    n = pooled["step"].size
    skip = {"lw", "step", "walker", "block_id", "finite_lw_mask", "weights_norm", "source_method"}
    cols = [(k, 1.0) for k, v in pooled.items()
            if k not in skip and isinstance(v, np.ndarray) and v.ndim == 1 and v.size == n]
    for i, m in enumerate(pooled["methods"]):
        sel = pooled["source_method"] == i
        w = pooled["weights_norm"][sel]
        rec = json.loads((OUT / "cells" / f"{cond}__{m}__K{n_epochs}.json").read_text())
        c = {"lw": pooled["lw"][sel], "step": pooled["step"][sel], "walker": pooled["walker"][sel],
             "block_id": pooled["block_id"][sel], "finite_lw_mask": np.ones(int(sel.sum()), dtype=bool),
             "weights_norm": w / w.sum(),
             "meta": {"condition": cond, "estimator": "mbar_pooled_cross_method", "cell_key": f"{cond}/{m}",
                      "source_cell_dir": rec["pin"]["cell"], "source_checkpoint": rec["pin"]["generation"]}}
        for cid, _ in cols:
            c[cid] = pooled[cid][sel]
        out[m] = c
    return out


def pair_list(cond: str) -> list[tuple[str, str, str]]:
    d = json.loads(PAIR_MANIFEST.read_text())
    rows = d["all_121_canonical_pairs_flat"] + d["all_31_persisted_nucleotide_stored_variant_pairs_flat"]
    return [(r["pair_id"], r["cv_a"], r["cv_b"]) for r in rows if r["condition"] == cond]


_CELL: dict | None = None
_ORIG: dict = {}


def systematic_terms(c: dict, lohi, cfg) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-bin half-range of -ln p over the leave-one-method-out variants, half the early/late difference, and
    the i.i.d. calibration gap |F_pooled - F_iid| where the i.i.d. draws alone reach ``cfg.min_ess``.

    Each variant is histogrammed and smoothed exactly as the pooled surface (the pair engine's ``raw_surface``);
    a variant enters a bin only where its own local ESS reaches ``cfg.min_ess``. The calibration gap is needed
    because leaving the i.i.d. method out barely moves the pooled surface where the biased methods dominate, yet
    there the i.i.d. counts disagree with it by up to 15 units (``diagnostics/iid_calibration.json``)."""
    pooled = _ORIG["raw_surface"]([c], lohi, cfg)["per"][c["method"]]
    psup = (pooled["ess"] >= cfg.min_ess) & np.isfinite(pooled["lnp"])
    # common gauge: every variant is read relative to the pooled surface's most probable bin, as the bootstrap is
    ref = np.unravel_index(int(np.nanargmax(np.where(psup, pooled["lnp"], np.nan))), psup.shape) if psup.any() else None
    lnp = {}
    for name, w in c["variant_w"].items():
        g = _ORIG["raw_surface"]([dict(c, w=w)], lohi, cfg)["per"][c["method"]]
        v = np.where(g["ess"] >= cfg.min_ess, g["lnp"], np.nan)
        # where the variant does not reach the pooled reference bin, align at its own most probable bin
        at = ref if ref is not None and np.isfinite(v[ref]) else None
        if at is None and (both := psup & np.isfinite(v)).any():
            at = np.unravel_index(int(np.nanargmax(np.where(both, v, np.nan))), v.shape)
        if at is not None:
            v = v - v[at] + pooled["lnp"][at]
        lnp[name] = v
    lomo = np.array([v for k, v in lnp.items() if k.startswith("without_")])
    with np.errstate(all="ignore"):
        n_ok = np.sum(np.isfinite(lomo), axis=0)
        half_range = np.where(n_ok >= 2, 0.5 * (np.nanmax(lomo, axis=0) - np.nanmin(lomo, axis=0)), np.nan)
        # a bin that loses support when one method is left out rests on that method alone: its method dependence
        # cannot be measured, so it carries at least one unit of systematic error instead of zero
        lost = psup & (n_ok < lomo.shape[0])
        half_range = np.where(lost, np.fmax(np.nan_to_num(half_range), 1.0), half_range)
        drift = 0.5 * np.abs(lnp["late"] - lnp["early"]) if "late" in lnp else np.full(half_range.shape, np.nan)
        drift = np.where(psup & ~np.isfinite(drift) & ("late" in lnp), 1.0, drift)  # seen in one half only
        iid_gap = np.abs(lnp["only_iid"] - pooled["lnp"]) if "only_iid" in lnp else np.full(half_range.shape, np.nan)
        iid_gap = np.where(psup, iid_gap, np.nan)
        if "only_iid" in lnp:
            # bins the i.i.d. draws cannot test inherit the gap measured at the same probability, not the gap at the
            # edge of the i.i.d. reach: the gap grows with pooled -ln p (<= 0.5 below ~14, ~5 and more beyond), and an
            # untested bin at -ln p 10 is untested only because i.i.d. expects well under one draw there. The fill is
            # the 75th percentile of tested gaps within 2 units of the bin's -ln p, made non-decreasing in -ln p (the
            # running maximum), so a bin never takes a smaller gap than a more probable one; beyond the least probable
            # tested bin it is the larger of that envelope and the edge median (tested bins within 3 units of the
            # least probable one). Floor 1: an untested bin is never exact.
            F = np.nanmax(np.where(psup, pooled["lnp"], np.nan)) - pooled["lnp"]
            tested = psup & np.isfinite(iid_gap)
            untested = psup & ~tested
            if untested.any():
                fill = np.ones(F.shape)
                if tested.any():
                    Ft, gt = F[tested], iid_gap[tested]
                    order = np.argsort(Ft)
                    Ft, gt = Ft[order], gt[order]
                    grid = np.arange(Ft[0], Ft[-1] + 0.25, 0.25)
                    env = np.full(grid.shape, np.nan)
                    for k, f in enumerate(grid):
                        lo, hi = np.searchsorted(Ft, f - 2.0), np.searchsorted(Ft, f + 2.0, side="right")
                        if hi > lo:
                            env[k] = np.percentile(gt[lo:hi], 75)
                    env = np.fmax.accumulate(np.where(np.isfinite(env), env, 0.0))
                    edge_fill = max(float(np.median(gt[Ft >= Ft[-1] - 3.0])), float(env[-1]))
                    inside = untested & (F <= Ft[-1])
                    fill[inside] = np.interp(F[inside], grid, env)
                    fill[untested & (F > Ft[-1])] = edge_fill
                iid_gap = np.where(untested, np.maximum(fill, 1.0), iid_gap)
    return half_range, drift, iid_gap


def _raw_surface_with_systematics(cells, lohi, cfg):
    """The engine's raw surface, with its method-spread term replaced by the systematic error of the pooled set:
    sqrt(leave-one-out half-range^2 + early/late half-difference^2 + i.i.d. gap^2). compute_surface adds it to the
    bootstrap error in quadrature (``unc``), which is what decides resolved vs explored-but-unresolved."""
    R = _ORIG["raw_surface"](cells, lohi, cfg)
    if len(cells) == 1 and "variant_w" in cells[0]:
        terms = systematic_terms(cells[0], lohi, cfg)
        R["spread"] = np.sqrt(sum(np.nan_to_num(t) ** 2 for t in terms))
    return R


def _bootstrap_resolved(cells, lohi, cfg):
    """Bootstrap surfaces from the MBAR-resolving block bootstrap (:mod:`.bootstrap`): each replicate's resampled
    samples with their re-solved weights, histogrammed like the pooled surface. Falls back to the engine's
    fixed-weight bootstrap when the replicates are missing."""
    if len(cells) != 1 or "boot" not in cells[0]:
        return _ORIG["bootstrap"](cells, lohi, cfg)
    c = cells[0]
    out = []
    for idx, wb in c["boot"][: max(cfg.n_boot, 0)]:
        R = _ORIG["raw_surface"]([{"method": c["method"], "xy": c["xy"][idx], "w": wb}], lohi, cfg)
        sup = (R["ess"] >= cfg.min_ess) & np.isfinite(R["F"])
        out.append(np.where(sup, R["F"], np.nan))
    return out


def _prepare_with_variants(*args, **kwargs):
    out = _ORIG["prepare"](*args, **kwargs)
    loaded = kwargs.get("loaded_cells") if "loaded_cells" in kwargs else args[3]
    for c in out.get("cells", []):
        for key in ("variant_w", "boot"):
            if key in loaded.get(c["method"], {}):
                c[key] = loaded[c["method"]][key]
    return out


def write_uncertainty_sidecar(out_dir: Path, cv_x: str, cv_y: str) -> None:
    """``uncertainty_components.npz``: bootstrap error, both systematic terms, the total, the unmasked pooled
    -ln p and the raw sample count, so a figure can tell 'explored, probability unresolved' (samples present,
    total error > the engine's max_unc) from 'unexplored' (no samples)."""
    from scripts.analysis.eftu_multicv_20261101.surface_and_topology import AnalysisConfig

    z = np.load(out_dir / "surface_and_catalogs.npz")
    xe, ye = z["xe"], z["ye"]
    lohi = (np.array([xe[0], ye[0]]), np.array([xe[-1], ye[-1]]))
    cfg = AnalysisConfig()
    c = {"method": "pooled", "xy": np.column_stack([_CELL[cv_x], _CELL[cv_y]]), "w": _CELL["weights_norm"],
         "variant_w": _CELL.get("variant_w", {})}
    R = _ORIG["raw_surface"]([c], lohi, cfg)
    half_range, drift, iid_gap = (systematic_terms(c, lohi, cfg) if c["variant_w"]
                                  else (np.full(R["F"].shape, np.nan),) * 3)
    # bootstrap SD on every bin (the engine masks its err outside the resolved region), relative to the most
    # probable resolved bin as in compute_surface; bins whose replicates mostly lose them (cover < 0.5) are unresolved
    base_err = 1.0 / np.sqrt(np.maximum(R["ess"], 1e-12))
    cover = np.ones_like(base_err)
    err = base_err
    reps = _bootstrap_resolved([{**c, "boot": _CELL["boot"]}], lohi, cfg) if "boot" in _CELL else []
    sup0 = (R["ess"] >= cfg.min_ess) & np.isfinite(R["F"])
    if reps and sup0.any():
        ref = np.unravel_index(int(np.nanargmin(np.where(sup0, R["F"], np.nan))), R["F"].shape)
        A = np.array([r - r[ref] if np.isfinite(r[ref]) else r - np.nanmin(r) for r in reps])
        cover = np.mean(np.isfinite(A), axis=0)
        with np.errstate(all="ignore"):
            sd = np.nanstd(A, axis=0)
        err = np.where(np.isfinite(sd), np.maximum(base_err, sd), base_err)
    total = np.sqrt(err ** 2 + np.nan_to_num(half_range) ** 2 + np.nan_to_num(drift) ** 2
                    + np.nan_to_num(iid_gap) ** 2)
    total = np.where(cover < 0.5, np.inf, total)
    explored_all = all_replica_counts(cv_x, cv_y, xe, ye)
    np.savez(out_dir / "uncertainty_components.npz", xe=xe, ye=ye, F_unmasked=R["F"], raw_counts=R["raw_counts"],
             ess=R["ess"], bootstrap_err=err, lomo_half_range=half_range, early_late_half_diff=drift,
             iid_calibration_gap=iid_gap,
             total_err=total, bootstrap_cover=cover, n_bootstrap=len(reps), max_unc=cfg.max_unc,
             all_replica_counts=explored_all if explored_all is not None else np.zeros_like(R["raw_counts"]))
    sup = np.load(out_dir / "surface_and_catalogs.npz")["sup"]
    unresolved = unresolved_minima(R["F"], total, sup, R["raw_counts"] > 0, xe, ye, cfg.max_unc, stat_err=err,
                                   counts=R["raw_counts"])
    (out_dir / "explored_unresolved_basins.json").write_text(json.dumps({
        "rule": "local minimum of the unmasked pooled -ln p (5x5 neighbourhood) in bins with samples but total error "
                "> max_unc, whose depth below the highest point of its 9x9 neighbourhood exceeds max(1, 3 bootstrap_err) "
                f"(its shape is resolved against statistical noise) and with >= {UNRESOLVED_MIN_SAMPLES} raw samples in "
                "its 5x5 neighbourhood; population unresolved",
        "basins": unresolved}, indent=1))


ALL_REPLICA_RAW = {"dom_1tui": "rmsd_to_gdp_form", "dom_1exm": "rmsd_to_gtp_form", "pocket_1exm": "rmsd_to_apo",
                   "pocket_holo": "rmsd_to_holo", "sw1_1exm": "rmsd_to_gtp_switch1", "sw1_1tui": "rmsd_to_gdp_switch1",
                   "lig_mau": "ligand_rmsd_mau_xtal", "trna_1ttt": "trna_rmsd_xtal", "acceptor_1ttt": "acceptor_rmsd_xtal"}


def all_replica_counts(cv_x: str, cv_y: str, xe: np.ndarray, ye: np.ndarray) -> np.ndarray | None:
    """Unweighted sample counts on the grid over every replica of every method (all 119 replicas of the composite
    runs, including burn-in rounds): where any sampler went. Only for CVs every replica dumped."""
    if cv_x not in ALL_REPLICA_RAW or cv_y not in ALL_REPLICA_RAW or _CELL is None:
        return None
    total = np.zeros((xe.size - 1, ye.size - 1))
    for m in _CELL["methods"]:
        z = np.load(OUT / "cells" / f"{_CELL['meta']['condition']}__{m}__K10.npz")
        names = [str(n) for n in z["names"]]
        rx, ry = ALL_REPLICA_RAW[cv_x], ALL_REPLICA_RAW[cv_y]
        if rx not in names or ry not in names:
            return None
        cv = z["cv_all"]
        sx = DUMP_TO_ID.get(rx, (None, 1.0))[1]
        sy = DUMP_TO_ID.get(ry, (None, 1.0))[1]
        h, _, _ = np.histogram2d(cv[:, names.index(rx)] * sx, cv[:, names.index(ry)] * sy, bins=[xe, ye])
        total += h
    return total


UNRESOLVED_MIN_SAMPLES = 10


def unresolved_minima(F, total_err, sup, explored, xe, ye, max_unc, stat_err=None, counts=None,
                      min_samples=UNRESOLVED_MIN_SAMPLES) -> list[dict]:
    """Minima of the unmasked pooled -ln p in explored but unresolved bins. A systematic error shifts the level of
    a region more than its local shape, so a minimum counts when its depth exceeds the statistical (bootstrap)
    noise, ``max(1, 3 stat_err)``; its population stays unresolved. Without ``stat_err`` the total error is used.

    With ``counts`` (raw samples per bin), a minimum also needs ``min_samples`` samples in its 5x5 neighbourhood: the
    smoothed surface of one or two heavily weighted samples is a dip about 4 units deep, and the block bootstrap,
    which drops such a sample from most replicates, cannot see that noise."""
    from scipy.ndimage import maximum_filter, minimum_filter, uniform_filter

    Fm = np.where(np.isfinite(F), F, np.inf)
    is_min = (Fm == minimum_filter(Fm, size=5, mode="nearest")) & np.isfinite(F)
    Fh = np.where(np.isfinite(F), F, -np.inf)
    rim = maximum_filter(Fh, size=9, mode="nearest")
    n5 = None if counts is None else uniform_filter(np.asarray(counts, dtype=np.float64), size=5, mode="constant") * 25
    out = []
    for i, j in zip(*np.nonzero(is_min & explored & ~sup & (total_err > max_unc))):
        if n5 is not None and n5[i, j] < min_samples - 1e-6:
            continue
        depth = float(rim[i, j] - F[i, j])
        noise = float((total_err if stat_err is None else stat_err)[i, j])
        if np.isfinite(noise) and depth >= max(1.0, 3.0 * noise):
            out.append({"xy": [float(0.5 * (xe[i] + xe[i + 1])), float(0.5 * (ye[j] + ye[j + 1]))],
                        "F_unmasked": round(float(F[i, j]), 2), "total_err": round(float(total_err[i, j]), 2),
                        "stat_err": round(noise, 2), "depth": round(depth, 2),
                        **({} if n5 is None else {"n_samples_5x5": int(round(n5[i, j]))}),
                        "label": "explored basin, population unresolved"})
    return out


def _init(cond: str, n_epochs: int, tag: str) -> None:
    global _CELL
    from scripts.analysis.eftu_allpairs_20261101 import pair_engine

    import scripts.analysis.eftu_multicv_20261101.surface_and_topology as st

    pair_engine.CANONICAL_METHODS = ("pooled",)  # one cell: the cross-method MBAR sample set
    _ORIG.setdefault("raw_surface", st.raw_surface)
    _ORIG.setdefault("prepare", pair_engine.prepare_pair_cells_from_cache)
    _ORIG.setdefault("bootstrap", pair_engine.fast_block_bootstrap_surfaces)
    pair_engine.fast_block_bootstrap_surfaces = _bootstrap_resolved
    st.raw_surface = _raw_surface_with_systematics
    pair_engine.prepare_pair_cells_from_cache = _prepare_with_variants
    _CELL = pooled_cell(cond, n_epochs, tag)
    _CELL["_by_method"] = method_cells(_CELL, cond, n_epochs)


def _run_one(cond: str, pair_id: str, cv_x: str, cv_y: str, out_root: str) -> dict:
    from scripts.analysis.eftu_allpairs_20261101 import pair_engine

    out_dir = Path(out_root) / cond / pair_id
    if (out_dir / "pair_summary.json").is_file():
        return {"pair_id": pair_id, "status": "exists"}
    if _CELL is None or cv_x not in _CELL or cv_y not in _CELL:
        miss = [c for c in (cv_x, cv_y) if _CELL is None or c not in _CELL]
        return {"pair_id": pair_id, "status": "pending_cv", "missing": miss}
    try:
        res = pair_engine.analyze_single_pair(cond, cv_x, cv_y, out_dir, loaded_cells={"pooled": _CELL, **_CELL["_by_method"]},
                                              manifest_pair_id=pair_id)
        if (out_dir / "surface_and_catalogs.npz").is_file():
            write_uncertainty_sidecar(out_dir, cv_x, cv_y)
        return {"pair_id": pair_id, "status": str(res.get("status", "done"))}
    except Exception as exc:  # noqa: BLE001 - recorded per pair, the run continues
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "error.txt").write_text(traceback.format_exc())
        return {"pair_id": pair_id, "status": "failed", "error": repr(exc)[:300]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--tag", default="")
    ap.add_argument("--pairs", nargs="*", default=None)
    ap.add_argument("--custom", nargs="*", default=[], help="extra pairs cvx__cvy of any CVs in the pooled cell")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--out-root", default=str(OUT / "pairs"))
    ap.add_argument("--allow-fixed-bootstrap", action="store_true",
                    help="run even if the MBAR-resolving bootstrap replicates are missing (fixed-weight fallback)")
    a = ap.parse_args()
    stem = f"{a.cond}__K{a.epochs}" + (f"__{a.tag}" if a.tag else "")
    if not (OUT / "pooled" / f"{stem}__bootstrap.npz").is_file() and not a.allow_fixed_bootstrap:
        raise SystemExit(f"{stem}: no MBAR-resolving bootstrap replicates; run scripts.analysis.eftu_pooled_mbar."
                         "bootstrap first or pass --allow-fixed-bootstrap")
    pairs = [p for p in pair_list(a.cond) if a.pairs is None or p[0] in a.pairs] if a.pairs is None or a.pairs \
        else []
    pairs += [(c, *c.split("__")) for c in a.custom]
    results = []
    with ProcessPoolExecutor(max_workers=a.workers, initializer=_init, initargs=(a.cond, a.epochs, a.tag)) as ex:
        futs = [ex.submit(_run_one, a.cond, pid, x, y, a.out_root) for pid, x, y in pairs]
        for f in as_completed(futs):
            r = f.result()
            results.append(r)
            log(f"{a.cond} {r['pair_id']}: {r['status']}" + (f" {r.get('error', '')}" if r["status"] == "failed" else ""))
    out = Path(a.out_root) / a.cond / "_run_status.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=1))


if __name__ == "__main__":
    main()

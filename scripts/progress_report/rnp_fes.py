"""2-D FES and bootstrap error of the Runs N' Poses cells (read-only), in the page's format.

One entry per complex; every run set that has an ``rnp_root`` with a CV dump adds a cell under its
key. The view (axis range) of a complex is shared by its cells.

The two axes are read from the dump **by name** (``stored_cv_names``, the order of the dump's ``cv``
columns), never by position: the bias CV is stored first, so the column order differs between cells
(8C3U and 8A3A bias ``sucos_protein_pocket_qcov``, 8CJG biases ``sucos_shape_pocket_qcov``) and
between the smooth-SuCOS and exact-SuCOS campaigns, and a dump's ``dump_cvs`` (the campaign's list)
need not be its column order. The similarity axis is the Runs N' Poses headline score
``sucos_shape_pocket_qcov`` for every complex; a dump without it (the smooth-SuCOS cells of before
14 Oct 2026, which store ``sucos_pocket_*`` only) is an error, not a silent change of axis.
"""
from __future__ import annotations

import json
import zlib
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

from scripts.progress_report import fes2d as base
from scripts.progress_report.common import CODE_ROOT, RNP_CELLS, RNP_METHOD, RNP_YAML_DIR, RunSet

NB, N_BLOCKS, N_BOOT, SEED = 88, 10, 200, 11
#: Horizontal axis: training-pose similarity, the exact Runs N' Poses score (rdkit_exact).
SIMILARITY_CV = "sucos_shape_pocket_qcov"
#: Vertical axis: ligand RMSD to the crystal pose (binding-site superposition, symmetry-corrected).
RMSD_CV = "ligand_rmsd_xtal"


class MissingCVColumn(KeyError):
    """A dump does not store a CV the surface is defined on; raised, never skipped."""

    def __str__(self) -> str:  # KeyError quotes its argument; keep the message readable
        return str(self.args[0]) if self.args else ""


def axis_columns(dump: dict[str, Any], names: Sequence[str] = (SIMILARITY_CV, RMSD_CV), where: str = "dump") -> list[int]:
    """Indices of ``names`` among the dump's ``cv`` columns, looked up in ``stored_cv_names``.

    Raises :class:`MissingCVColumn` when the dump has no ``stored_cv_names``, when a name is not
    stored, or when the names do not match the width of the ``cv`` rows.
    """
    stored = [str(n) for n in (dump.get("stored_cv_names") or [])]
    if not stored:
        raise MissingCVColumn(f"{where}: no stored_cv_names, so {list(names)} cannot be located by name")
    missing = [n for n in names if n not in stored]
    if missing:
        raise MissingCVColumn(f"{where}: no column {missing}; it stores {stored}")
    dup = sorted({n for n in names if stored.count(n) > 1})
    if dup:
        raise MissingCVColumn(f"{where}: column {dup} stored more than once in {stored}")
    samples = dump.get("samples") or []
    if samples:
        width = len(samples[0]["cv"])
        if width != len(stored):
            raise MissingCVColumn(f"{where}: {len(stored)} stored_cv_names for cv rows of width {width}")
    return [stored.index(n) for n in names]


def cell_rng(name: str, set_key: str) -> np.random.Generator:
    return np.random.default_rng([SEED, zlib.crc32(f"{name}/{set_key}".encode())])


def _load(cell_dir: Path, name: str) -> dict[str, Any] | None:
    dump_path = base._newest_cv_dump_json(cell_dir) if cell_dir.is_dir() else None
    if dump_path is None:
        return None
    p4 = base._shoot_fes()
    # The campaign file supplies the burn-in only; the axes come from the dump by name.
    spec = base.fes_spec_from_campaign(CODE_ROOT / RNP_YAML_DIR / f"oneopes_{name}_{RNP_METHOD}.yaml")
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    ix, iy = axis_columns(dump, where=str(dump_path))
    rows = base.filter_replica_samples(dump.get("samples") or [])
    per_group = str(dump.get("bias_sharing", "")).lower() == "per_group"
    cap = 0 if per_group else base.DEFAULT_COMPOSITE_REPLICA_IDX_MAX
    rows = p4.keep_replicas_upto(rows, max_idx=cap)
    if not rows:
        return None
    from scripts.progress_report.mbar_weights import pre_deposit_rows
    rows_pre, timing = pre_deposit_rows(rows, dump_path)
    logw = base.reweight_log_weights_pooled(
        rows_pre, burnin_fraction=float(spec.burnin), kbt0=p4.KBT, policy=p4.SNIS_POLICY,
        tempering_mode=dump.get("tempering_mode"), bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None,
    )
    cv = np.array([r.cv for r in rows], dtype=np.float64)[:, [ix, iy]]
    step = np.array([r.mc_step for r in rows], dtype=np.int64)
    ok = np.isfinite(logw) & np.isfinite(cv).all(1)
    if ok.sum() < 50:
        return None
    cv, step, lw = cv[ok], step[ok], logw[ok]
    w = np.exp(lw - lw.max())
    return {"cv": cv, "step": step, "w": w, "ess": float(w.sum() ** 2 / (w @ w)), "cv_x": SIMILARITY_CV, "cv_y": RMSD_CV,
            "lo": np.array([base.wquant(cv[:, k], w, 0.002) for k in range(2)]),
            "hi": np.array([base.wquant(cv[:, k], w, 0.998) for k in range(2)])}


def _cell(c: dict[str, Any], ex: np.ndarray, ey: np.ndarray, rng: np.random.Generator) -> tuple[dict[str, Any], str]:
    cv, step, w = c["cv"], c["step"], c["w"]
    edges = np.quantile(step, np.linspace(0, 1, N_BLOCKS + 1))
    blk = np.clip(np.searchsorted(edges, step, side="right") - 1, 0, N_BLOCKS - 1)
    H = np.zeros((N_BLOCKS, NB, NB))
    Hx = np.zeros((N_BLOCKS, NB))
    for b in range(N_BLOCKS):
        m = blk == b
        H[b], _, _ = np.histogram2d(cv[m, 0], cv[m, 1], bins=[ex, ey], weights=w[m])
        Hx[b], _ = np.histogram(cv[m, 0], bins=ex, weights=w[m])
    h, hx = H.sum(0), Hx.sum(0)
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.max())
        fx = -np.log(hx / hx.max())
    f[~np.isfinite(f)] = np.nan
    fx[~np.isfinite(fx)] = np.nan
    w2, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[ex, ey], weights=w * w)
    with np.errstate(divide="ignore", invalid="ignore"):
        neff = np.where(w2 > 0, h * h / w2, 0.0)
    ref = np.unravel_index(int(np.argmax(h)), h.shape)
    refx = int(np.argmax(hx))
    picks = rng.integers(0, N_BLOCKS, size=(N_BOOT, N_BLOCKS))
    Fs, Fxs = np.full((N_BOOT, NB, NB), np.nan), np.full((N_BOOT, NB), np.nan)
    for k in range(N_BOOT):
        mult = np.bincount(picks[k], minlength=N_BLOCKS).astype(float)
        hs = np.tensordot(mult, H, 1)
        with np.errstate(divide="ignore"):
            g = -np.log(hs)
        g[~np.isfinite(g)] = np.nan
        Fs[k] = g - g[ref]
        hxs = np.tensordot(mult, Hx, 1)
        with np.errstate(divide="ignore"):
            gx = -np.log(hxs)
        gx[~np.isfinite(gx)] = np.nan
        Fxs[k] = gx - gx[refx]
    sig = np.nanstd(Fs, axis=0)
    sig[np.isfinite(Fs).mean(0) < 0.5] = np.nan
    sigx = np.nanstd(Fxs, axis=0)
    sigx[np.isfinite(Fxs).mean(0) < 0.5] = np.nan
    ess = c["ess"]
    out = {
        "round": int(step.max()), "ess": round(ess / len(w), 4), "ess_total": round(ess, 1),
        "f": [[None if np.isnan(f[i, j]) else round(float(f[i, j]), 1) for i in range(NB)] for j in range(NB)],
        "s": [[None if np.isnan(sig[i, j]) else round(float(sig[i, j]), 2) for i in range(NB)] for j in range(NB)],
        "ne": [[int(round(neff[i, j])) for i in range(NB)] for j in range(NB)],
        "fx": [None if np.isnan(v) else round(float(v), 2) for v in fx],
        "fx_s": [None if np.isnan(v) else round(float(v), 2) for v in sigx],
    }
    n2 = int(np.sum(np.isfinite(sig) & (2 * sig <= 1) & (neff >= 4)))
    return out, f"round {int(step.max())} n {len(w)} ESS {round(ess, 1)} resolved(2σ) {n2}"


def compute(
    repo_root: Path,
    run_sets: list[RunSet],
    log: Callable[[str], None] = lambda s: print(s, flush=True),
    rng_for: Callable[[str, str], np.random.Generator] = cell_rng,
) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for name in RNP_CELLS:
        loaded: dict[str, dict[str, Any]] = {}
        for rs in run_sets:
            if not rs.rnp_root:
                continue
            try:
                got = _load(repo_root / rs.rnp_root / name / RNP_METHOD, name)
            except MissingCVColumn:
                raise  # a surface on the wrong axes must not be built, or skipped quietly
            except Exception as exc:  # noqa: BLE001
                log(f"skip {rs.rnp_root}/{name}: {type(exc).__name__}: {exc}")
                got = None
            if got is None:
                log(f"{name} [{rs.key}] no dump")
                continue
            loaded[rs.key] = got
        if not loaded:
            continue
        lo = np.min([c["lo"] for c in loaded.values()], axis=0)
        hi = np.max([c["hi"] for c in loaded.values()], axis=0)
        pad = 0.08 * (hi - lo)
        lo, hi = np.maximum(lo - pad, [0.0, 0.0]), hi + pad
        ex, ey = np.linspace(lo[0], hi[0], NB + 1), np.linspace(lo[1], hi[1], NB + 1)
        any_cell = next(iter(loaded.values()))
        entry = {"cv_x": any_cell["cv_x"], "cv_y": any_cell["cv_y"], "x": [float(lo[0]), float(hi[0])],
                 "y": [float(lo[1]), float(hi[1])], "nb": NB, "cells": {}}
        # Full-extent view: where the sampler went, unweighted (see fes2d.full_view).
        flo, fhi = base.full_view(list(loaded.values()))
        flo = np.maximum(flo, [0.0, 0.0])  # both RnP CVs are non-negative, as in the basin view
        exf, eyf = np.linspace(flo[0], fhi[0], NB + 1), np.linspace(flo[1], fhi[1], NB + 1)
        vfull = {"cv_x": any_cell["cv_x"], "cv_y": any_cell["cv_y"], "x": [float(flo[0]), float(fhi[0])], "y": [float(flo[1]), float(fhi[1])]}
        entry["views_full"] = {}
        for set_key, c in loaded.items():
            cell, msg = _cell(c, ex, ey, rng_for(name, set_key))
            full, _ = _cell(c, exf, eyf, cell_rng(name, set_key + "/full"))
            cell["full"] = {k: full[k] for k in ("f", "s", "ne", "fx", "fx_s")}
            entry["views_full"][set_key] = vfull
            entry["cells"][set_key] = {RNP_METHOD: cell}
            log(f"{name} [{set_key}] {msg} view {lo} {hi} {c['cv_x']} {c['cv_y']}")
        result[name] = entry
    return result

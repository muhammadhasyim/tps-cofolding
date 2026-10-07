"""Free energy and temperature of each rung of the composite (tempered) cells, for the progress page.

Read-only on run data, except that it reads ``<cell>/thermometry/shell.json`` written by
``scripts/tempering_thermometer.py shell``.

Per rung of every composite cell of the newest run set (and of the Runs N' Poses cells):

``surface``
    the distribution that rung samples, at its own temperature: each sample weighted by its rung's
    bias only (``s_r * V + V_mt``), *not* by the path weight that would carry it back to the base rung.
    On the target's full-extent view and plot CVs, uint16-packed like ``fes_full.json``.
``temperature``
    from the thermometer: the target temperature ``1 / beta`` of the rung, the measured noise-shell
    temperature and the harmonic theory for a soft and a stiff mode. All relative to the base rung.
``amaro``
    where the cell dumped ``amaro_force_sq`` and ``amaro_laplacian`` (or ``amaro_post.json`` exists, see
    ``amaro_post.py``): the configurational temperature ``<|grad U|^2> / <laplacian U>`` of each band of
    rungs under the same weights, in kelvin, with its round-block bootstrap distribution.

    python -m scripts.progress_report.rung_fes --out outputs/analysis/rungs/rungs.json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

import numpy as np

from scripts.progress_report import fes2d
from scripts.progress_report.common import (
    CODE_ROOT,
    DEFAULT_REPO_ROOT,
    RNP_CELLS,
    RNP_METHOD,
    RNP_YAML_DIR,
    TARGETS,
    load_run_sets,
)

COMPOSITE = ("composite_metad", "composite_explore")
NB = 88
KB_KJ = 0.0083144626  # kJ/mol/K
N_BANDS = 8  # AMARO temperature: rungs are pooled in this many bands (one walker per hot rung per round)
N_BLOCKS, N_BOOT, SEED = 10, 400, 17


def _pack16(a: np.ndarray, scale: float) -> str:
    return fes2d._pack16(a, scale)


def rung_stops(n: int) -> list[int]:
    """Rungs shown: the base, a geometric run of early rungs, then evenly to the hottest."""
    pick = {0, 1, 2, 4, 8, 16, 32, n - 1}
    pick |= {int(round(v)) for v in np.linspace(0, n - 1, 9)}
    return sorted(k for k in pick if 0 <= k < n)


def load_rows(cell_dir: Path, yaml_path: Path) -> dict[str, Any] | None:
    """All rungs of a cell's newest dump: CVs, rung, round, and the bias-only log weight (path weight left out)."""
    dump_path = fes2d._newest_cv_dump_json(cell_dir) if cell_dir.is_dir() else None
    if dump_path is None:
        return None
    p4 = fes2d._shoot_fes()
    spec = fes2d.fes_spec_from_campaign(yaml_path)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    stored = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    rows = fes2d.filter_replica_samples(dump.get("samples") or [])
    if not rows:
        return None
    logw = fes2d.reweight_log_weights_pooled(
        rows, burnin_fraction=float(spec.burnin), kbt0=p4.KBT, policy="opes_global",
        tempering_mode=dump.get("tempering_mode"), bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None,
    )
    path_w = np.array([0.0 if r.log_path_weight is None else float(r.log_path_weight) for r in rows])
    lw = logw - path_w  # the rung's own (tempered) law: bias removed, tempering kept
    cv_all = np.array([r.cv for r in rows], dtype=np.float64)
    if len(stored) == cv_all.shape[1]:
        ix, iy, cv_x, cv_y = fes2d._axes(stored, fes2d._campaign_cv_names(yaml_path)) if len(stored) >= 2 else (spec.ix, spec.iy, spec.cv_x, spec.cv_y)
    else:
        ix, iy, cv_x, cv_y = spec.ix, spec.iy, spec.cv_x, spec.cv_y
    ok = np.isfinite(lw) & np.isfinite(cv_all[:, [ix, iy]]).all(1)
    return {
        "cv": cv_all[ok][:, [ix, iy]], "cv_all": cv_all[ok], "names": stored, "cv_x": cv_x, "cv_y": cv_y,
        "lw": lw[ok], "rid": np.array([r.replica_idx for r in rows], dtype=np.int64)[ok],
        "step": np.array([r.mc_step for r in rows], dtype=np.int64)[ok],
        "walker": np.array([r.walker_idx for r in rows], dtype=np.int64)[ok],
        "round": int(max(r.mc_step for r in rows)), "dump": str(dump_path),
    }


def thermometer(cell_dir: Path) -> list[dict[str, Any]] | None:
    p = cell_dir / "thermometry" / "shell.json"
    if not p.is_file():
        return None
    keys = ("target_temperature", "shell_temperature", "theory_soft_mode_temperature", "theory_stiff_mode_temperature", "beta_scale", "shift")
    out = []
    for r in json.loads(p.read_text()).get("rungs") or []:
        out.append({k: (None if r.get(k) is None else round(float(r[k]), 4)) for k in keys})
    return out


def _surface(cv: np.ndarray, lw: np.ndarray, ex: np.ndarray, ey: np.ndarray) -> dict[str, Any] | None:
    if len(lw) < 30:
        return None
    w = np.exp(lw - lw.max())
    h, _, _ = np.histogram2d(cv[:, 0], cv[:, 1], bins=[ex, ey], weights=w)
    if h.sum() <= 0:
        return None
    with np.errstate(divide="ignore"):
        f = -np.log(h / h.max())
    f[~np.isfinite(f)] = np.nan
    hx = h.sum(1)
    with np.errstate(divide="ignore"):
        fx = -np.log(hx / hx.max())
    return {
        "f": _pack16(f.T, 0.05),
        "fx": [None if not np.isfinite(v) else round(float(v), 2) for v in fx],
        "n": int(len(w)), "ess": round(float(w.sum() ** 2 / (w @ w)), 1),
        "inside": round(float(h.sum() / w.sum()), 4),
    }


def _tconf(fsq: np.ndarray, lap: np.ndarray, lw: np.ndarray, step: np.ndarray, rng: np.random.Generator) -> dict[str, Any] | None:
    """Configurational temperature (K) of weighted samples, with a round-block bootstrap."""
    if len(lw) < 30:
        return None
    w = np.exp(lw - lw.max())
    edges = np.quantile(step, np.linspace(0, 1, N_BLOCKS + 1))
    blk = np.clip(np.searchsorted(edges, step, side="right") - 1, 0, N_BLOCKS - 1)
    a = np.array([np.sum((w * fsq)[blk == b]) for b in range(N_BLOCKS)])
    c = np.array([np.sum((w * lap)[blk == b]) for b in range(N_BLOCKS)])
    t = a.sum() / c.sum() / KB_KJ
    picks = rng.integers(0, N_BLOCKS, size=(N_BOOT, N_BLOCKS))
    boot = np.array([a[p].sum() / c[p].sum() / KB_KJ for p in picks])
    boot = boot[np.isfinite(boot)]
    return {"t": round(float(t), 1), "lo": round(float(np.quantile(boot, 0.16)), 1), "hi": round(float(np.quantile(boot, 0.84)), 1),
            "boot": [round(float(v), 1) for v in boot], "n": int(len(w)), "ess": round(float(w.sum() ** 2 / (w @ w)), 1)}


def amaro_bands(d: dict[str, Any], n_rungs: int, extra: dict[str, np.ndarray] | None, rng: np.random.Generator) -> list[dict[str, Any]] | None:
    """Configurational temperature per band of rungs, from dumped AMARO columns or a post-hoc pass."""
    if extra is not None:
        fsq, lap, rid, lw, step = extra["fsq"], extra["lap"], extra["rid"], extra["lw"], extra["step"]
    elif "amaro_force_sq" in d["names"] and "amaro_laplacian" in d["names"]:
        fsq = d["cv_all"][:, d["names"].index("amaro_force_sq")]
        lap = d["cv_all"][:, d["names"].index("amaro_laplacian")]
        rid, lw, step = d["rid"], d["lw"], d["step"]
    else:
        return None
    bands = [[0, 0]] + [[int(a), int(b)] for a, b in zip(np.linspace(1, n_rungs, N_BANDS)[:-1].round(), np.linspace(1, n_rungs, N_BANDS)[1:].round() - 1)]
    out = []
    for lo, hi in bands:
        m = (rid >= lo) & (rid <= hi) & np.isfinite(fsq) & np.isfinite(lap)
        r = _tconf(fsq[m], lap[m], lw[m], step[m], rng)
        if r:
            out.append({"rungs": [lo, hi], **r})
    return out or None


def refresh_thermometers(repo_root: Path, log: Callable[[str], None] = print, set_key: str = "af3", timeout: int = 900) -> None:
    """Run ``tempering_thermometer.py shell`` on every composite cell whose newest checkpoint is newer than its reading."""
    import subprocess
    import sys

    rs = [r for r in load_run_sets() if r.key == set_key][0]
    cells = []
    for t in TARGETS:
        for m in COMPOSITE:
            for root in rs.ablation_roots:
                if (repo_root / root / t / m).is_dir():
                    cells.append(repo_root / root / t / m)
                    break
    if rs.rnp_root:
        cells += [repo_root / rs.rnp_root / n / RNP_METHOD for n in RNP_CELLS]
    for cell in cells:
        latest, reading = cell / "checkpoints" / "LATEST", cell / "thermometry" / "shell.json"
        if not latest.is_file() or (reading.is_file() and reading.stat().st_mtime >= latest.stat().st_mtime):
            continue
        try:
            subprocess.run([sys.executable, str(CODE_ROOT / "scripts/tempering_thermometer.py"), "shell", str(cell)],
                           cwd=CODE_ROOT, capture_output=True, timeout=timeout, check=True)
            log(f"thermometer {cell.relative_to(repo_root)}")
        except Exception as exc:  # noqa: BLE001
            log(f"thermometer failed {cell}: {type(exc).__name__}")


def posthoc_amaro(cell: Path, d: dict[str, Any]) -> dict[str, np.ndarray] | None:
    """AMARO columns from ``<cell>/posthoc_cvs/step_*.npz`` (scripts/eval_cvs_on_checkpoints.py), each structure
    given the bias-only weight of its CV sample (matched by round, rung and walker; burned-in samples drop out)."""
    files = sorted((cell / "posthoc_cvs").glob("step_*.npz"))
    if not files:
        return None
    key = {(int(s), int(r), int(w)): i for i, (s, r, w) in enumerate(zip(d["step"], d["rid"], d["walker"]))}
    cols: dict[str, list[float]] = {"fsq": [], "lap": [], "rid": [], "lw": [], "step": []}
    for f in files:
        z = np.load(f)
        if "amaro_force_sq" not in z.files or "amaro_laplacian" not in z.files:
            continue
        for j in range(len(z["replica_idx"])):
            i = key.get((int(z["mc_step"][j]), int(z["replica_idx"][j]), int(z["walker_idx"][j])))
            if i is None:
                continue
            cols["fsq"].append(float(z["amaro_force_sq"][j])); cols["lap"].append(float(z["amaro_laplacian"][j]))
            cols["rid"].append(int(z["replica_idx"][j])); cols["lw"].append(float(d["lw"][i])); cols["step"].append(int(z["mc_step"][j]))
    if len(cols["lw"]) < 30:
        return None
    return {k: np.asarray(v) for k, v in cols.items()}


def compute(repo_root: Path, log: Callable[[str], None] = print, amaro_dir: Path | None = None,
            fes_json: Path | None = None, only: list[str] | None = None, set_key: str = "af3") -> dict[str, Any]:
    """``fes_json``: the page build's ``fes2d.json``, whose full-extent views the rung surfaces share."""
    rs = [r for r in load_run_sets() if r.key == set_key][0]
    fes = json.loads(fes_json.read_text()) if fes_json and fes_json.is_file() else {}
    full = {t: e.get("views_full") or {} for t, e in fes.items()}
    out: dict[str, Any] = {"set": rs.key, "nb": NB, "cells": {}}
    jobs: list[tuple[str, str, Path, Path]] = []
    for t in TARGETS:
        for m in COMPOSITE:
            for root in rs.ablation_roots:
                cell = (repo_root / root / t / m)
                if cell.is_dir():
                    jobs.append((t, m, cell, fes2d.campaign_yaml_for(t, m)))
                    break
    if rs.rnp_root:
        for name in RNP_CELLS:
            jobs.append((name, RNP_METHOD, repo_root / rs.rnp_root / name / RNP_METHOD, CODE_ROOT / RNP_YAML_DIR / f"oneopes_{name}_{RNP_METHOD}.yaml"))
    for t, m, cell, yaml_path in jobs:
        if only and t not in only:
            continue
        try:
            d = load_rows(cell, yaml_path)
        except Exception as exc:  # noqa: BLE001 - one bad cell must not stop the page
            log(f"skip {t}/{m}: {type(exc).__name__}: {exc}")
            continue
        if d is None:
            continue
        n_rungs = int(d["rid"].max()) + 1
        view = (full.get(t) or {}).get(rs.key)
        if not view:
            lo, hi = np.quantile(d["cv"], 0.0005, axis=0), np.quantile(d["cv"], 0.9995, axis=0)
            pad = 0.03 * (hi - lo)
            view = {"x": [float(lo[0] - pad[0]), float(hi[0] + pad[0])], "y": [float(lo[1] - pad[1]), float(hi[1] + pad[1])]}
        ex, ey = np.linspace(view["x"][0], view["x"][1], NB + 1), np.linspace(view["y"][0], view["y"][1], NB + 1)
        surfs = {}
        for k in rung_stops(n_rungs):
            s = _surface(d["cv"][d["rid"] == k], d["lw"][d["rid"] == k], ex, ey)
            if s:
                surfs[str(k)] = s
        extra = posthoc_amaro(cell, d)
        rng = np.random.default_rng([SEED, len(t), len(m), n_rungs])
        rec = {"round": d["round"], "n_rungs": n_rungs, "cv_x": d["cv_x"], "cv_y": d["cv_y"], "view": view,
               "surf": surfs, "therm": thermometer(cell), "amaro": amaro_bands(d, n_rungs, extra, rng),
               "amaro_source": "post-hoc on saved structures" if extra is not None else ("dumped" if "amaro_force_sq" in d["names"] else None)}
        out["cells"].setdefault(t, {})[m] = rec
        log(f"rungs {t:10s} {m:18s} R={d['round']} rungs={n_rungs} surfaces={len(surfs)} therm={'yes' if rec['therm'] else 'no'} amaro={'yes' if rec['amaro'] else 'no'}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-root", type=Path, default=DEFAULT_REPO_ROOT)
    ap.add_argument("--out", type=Path, default=Path("outputs/analysis/rungs/rungs.json"))
    ap.add_argument("--amaro-dir", type=Path, default=Path("outputs/analysis/rungs/amaro"))
    ap.add_argument("--fes-json", type=Path, default=None, help="page build's fes2d.json (full-extent views)")
    ap.add_argument("--only", nargs="*", default=None, help="targets to compute (default all)")
    a = ap.parse_args()
    res = compute(a.repo_root, amaro_dir=a.amaro_dir if a.amaro_dir.is_dir() else None, fes_json=a.fes_json, only=a.only)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(res, separators=(",", ":"), allow_nan=False))
    print(f"wrote {a.out} ({a.out.stat().st_size / 1e6:.2f} MB, {sum(len(v) for v in res['cells'].values())} cells)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python
"""Exploration and convergence against compute, per cell, on the extended basin map.

For every target whose basin map (``outputs/analysis/basin_structures/selection.json``) has two or more
basins, and every cell of it, the newest CV dump is replayed to what the cell would have reported at earlier
rounds R (each sample carries its round and the bias it was drawn under):

``coverage(R)``   share of the map's in-basin bins visited by the cell's untempered samples up to R, and the
                  basins visited. Exploration: all samples count, burn-in included.
``dF_k(R)``       -ln(p_k / p_1) for each secondary basin k, with the board's weights and per-rung burn-in at R,
                  and a 68% round-block bootstrap band.
``n_eff_k``       effective independent samples behind p_k at the final round, p(1-p) / Var_boot(p): what the
                  cell's samples are worth for that population once their correlation is counted. Per GPU-hour it
                  is the rate at which a sampler buys precision; an i.i.d. sampler pays N.

GPU-hours at R come from the Slurm logs' ``MC round N done in Xs`` lines (array logs: every round; campaign
logs: every 10th, the rest filled with the median). The reference dF_k is the i.i.d. cell's final estimate where
it holds at least ``MIN_REF`` samples in basin k after burn-in; a cell has converged on dF_k at the GPU-hours
after which its estimate stays within ``TOL`` kBT of it.

    pixi run python -m scripts.progress_report.convergence_basins [--targets mek1 PF0708 ...]
"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from pathlib import Path
from typing import Any

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.progress_report.basin_structures import ARCHIVE_ROOTS  # noqa: E402
from scripts.progress_report.common import METHODS, load_run_sets  # noqa: E402

SEL = _REPO / "outputs/analysis/basin_structures/selection.json"
OUT = _REPO / "outputs/analysis/convergence_basins"
LOG_DIR = _REPO / "logs/slurm"
MIN_REF = 30
TOL = 0.5  # kBT
N_POINTS = 60
N_BLOCKS = 20
N_BOOT = 300
_ROUND_RE = re.compile(r"OneOPES MC round (\d+) done in ([0-9.]+)s")
_OUTPUT_RE = re.compile(r"OUTPUT=(\S+)")


# ------------------------------------------------------------------------------------------- timing
def _log_index() -> list[tuple[str, float, Path]]:
    """``(OUTPUT path, mtime, file holding the round lines)`` for every array and campaign log."""
    out = []
    for f in list(LOG_DIR.glob("ablation_*.out")) + list(LOG_DIR.glob("campaign_*.out")):
        try:
            head = f.read_text(errors="replace")[:6000]
        except OSError:
            continue
        m = _OUTPUT_RE.search(head)
        if not m:
            continue
        src = f.with_suffix(".err") if f.name.startswith("ablation_") else f
        if src.is_file():
            out.append((str(Path(m.group(1)).resolve()), src.stat().st_mtime, src))
    return out


def round_seconds(index: list[tuple[str, float, Path]], cell: Path, until: float | None) -> dict[int, float]:
    """``round -> seconds`` for the run that wrote ``cell``; a log that starts at round 1 restarts the record."""
    want = str(cell.resolve())
    times: dict[int, float] = {}
    for _, _, src in sorted((x for x in index if x[0] == want and (until is None or x[1] <= until)), key=lambda x: x[1]):
        first = True
        with src.open(errors="replace") as fh:
            for line in fh:
                if "done in" not in line:
                    continue
                m = _ROUND_RE.search(line)
                if not m:
                    continue
                r = int(m.group(1))
                if first and r <= 10:
                    times.clear()
                first = False
                times[r] = float(m.group(2))
    return times


def gpu_hours(times: dict[int, float], rounds: np.ndarray) -> tuple[np.ndarray, float]:
    r_max = int(rounds.max()) if rounds.size else 0
    within = [t for r, t in times.items() if r <= r_max]
    med = float(np.median(within)) if within else float("nan")
    per = np.array([times.get(r, med) for r in range(1, r_max + 1)])
    cum = np.concatenate([[0.0], np.cumsum(per)]) / 3600.0
    return cum[rounds.astype(int)], med


# -------------------------------------------------------------------------------------------- cells
def load_rows(target: str, method: str, cell: Path) -> dict[str, Any] | None:
    from scripts.plot_ablation_5x11_system_fes import COMPOSITE_METHODS, DEFAULT_COMPOSITE_REPLICA_IDX_MAX, _newest_cv_dump_json, _shoot_fes
    from scripts.progress_report.fes2d import campaign_yaml_for, fes_spec_from_campaign
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples, reweight_log_weights_pooled

    dump_path = _newest_cv_dump_json(cell) if cell.is_dir() else None
    if dump_path is None:
        return None
    p4 = _shoot_fes()
    spec = fes_spec_from_campaign(campaign_yaml_for(target, method))
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    names = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    rows = filter_replica_samples(dump.get("samples") or [])
    if method in COMPOSITE_METHODS:
        per_group = str(dump.get("bias_sharing", "")).lower() == "per_group"
        rows = p4.keep_replicas_upto(rows, max_idx=0 if per_group else DEFAULT_COMPOSITE_REPLICA_IDX_MAX)
    if len(rows) < 50:
        return None
    raw = reweight_log_weights_pooled(rows, burnin_fraction=0.0, kbt0=p4.KBT, policy=p4.SNIS_POLICY,
                                      tempering_mode=dump.get("tempering_mode"),
                                      bias_scale_by_replica=p4.bias_scale_by_replica(dump) or None)
    return {"dump": dump_path, "names": names, "burnin": float(spec.burnin),
            "step": np.array([r.mc_step for r in rows], dtype=np.int64),
            "ridx": np.array([r.replica_idx for r in rows], dtype=np.int64),
            "cv": np.array([r.cv for r in rows], dtype=np.float64), "raw": np.asarray(raw, dtype=np.float64)}


def burnin_mask(step: np.ndarray, ridx: np.ndarray, r_cut: int, frac: float) -> np.ndarray:
    keep = np.zeros(step.shape, dtype=bool)
    live = step <= r_cut
    for rid in np.unique(ridx[live]):
        idx = np.flatnonzero(live & (ridx == rid))
        order = idx[np.argsort(step[idx], kind="stable")]
        keep[order[min(order.size, int(math.ceil(frac * order.size))):]] = True
    return keep


def basin_of(cv: np.ndarray, names: list[str], T: dict) -> np.ndarray:
    """Basin label (0 = none) of each sample on the target's map."""
    nb = int(T["nb"])
    lab = np.asarray(T["labels"])
    ix, iy = names.index(T["cv_x"]), names.index(T["cv_y"])
    ex, ey = np.linspace(T["x"][0], T["x"][1], nb + 1), np.linspace(T["y"][0], T["y"][1], nb + 1)
    bx, by = np.searchsorted(ex, cv[:, ix]) - 1, np.searchsorted(ey, cv[:, iy]) - 1
    ok = (bx >= 0) & (bx < nb) & (by >= 0) & (by < nb) & np.isfinite(cv[:, ix]) & np.isfinite(cv[:, iy])
    out = np.zeros(len(cv), dtype=int)
    out[ok] = lab[bx[ok], by[ok]]
    flat = np.full(len(cv), -1)
    flat[ok] = bx[ok] * nb + by[ok]
    return out, flat


def populations(w: np.ndarray, lab: np.ndarray, nbas: int) -> np.ndarray:
    return np.array([w[lab == k].sum() for k in range(1, nbas + 1)])


def block_boot(w: np.ndarray, lab: np.ndarray, step: np.ndarray, nbas: int, seed: int) -> np.ndarray:
    """Bootstrap replicates of the basin populations, resampling blocks of consecutive rounds: (N_BOOT, nbas)."""
    edges = np.quantile(step, np.linspace(0, 1, N_BLOCKS + 1))
    blk = np.clip(np.searchsorted(edges, step, side="right") - 1, 0, N_BLOCKS - 1)
    per = np.stack([np.bincount(blk, weights=w * (lab == k), minlength=N_BLOCKS) for k in range(1, nbas + 1)], 1)
    tot = np.bincount(blk, weights=w, minlength=N_BLOCKS)
    pick = np.random.default_rng(seed).integers(0, N_BLOCKS, size=(N_BOOT, N_BLOCKS))
    num, den = per[pick].sum(1), tot[pick].sum(1)[:, None]
    return np.where(den > 0, num / np.where(den > 0, den, 1), np.nan)


def analyse(target: str, method: str, cell: Path, T: dict, index, until: float | None) -> dict[str, Any] | None:
    d = load_rows(target, method, cell)
    if d is None:
        return None
    nbas = len(T["basins"])
    step, ridx, raw = d["step"], d["ridx"], d["raw"]
    lab, flat = basin_of(d["cv"], d["names"], T)
    r_now = int(step.max())
    rounds = np.unique(np.linspace(max(1, r_now // N_POINTS), r_now, N_POINTS).astype(int))
    times = round_seconds(index, cell if until is None else Path(str(cell).replace("_barrier250", "")), until)
    gh, med_s = gpu_hours(times, rounds)
    # exploration: first round each in-basin bin and each basin was reached (all samples, no burn-in)
    nb = int(T["nb"])
    labels = np.asarray(T["labels"]).reshape(-1)
    inbasin = np.flatnonzero(labels > 0)
    first_bin = np.full(nb * nb, np.iinfo(np.int64).max)
    ok = flat >= 0
    np.minimum.at(first_bin, flat[ok], step[ok])
    first_basin = [int(step[lab == k].min()) if (lab == k).any() else None for k in range(1, nbas + 1)]
    cov = [float((first_bin[inbasin] <= r).mean()) for r in rounds]
    found = [int(sum(1 for f in first_basin if f is not None and f <= r)) for r in rounds]
    # basin free energies at each R
    dF = {k: [] for k in range(2, nbas + 1)}
    lo = {k: [] for k in range(2, nbas + 1)}
    hi = {k: [] for k in range(2, nbas + 1)}
    for r in rounds:
        m = burnin_mask(step, ridx, int(r), d["burnin"]) & np.isfinite(raw)
        if m.sum() < 20:
            for k in dF:
                dF[k].append(None); lo[k].append(None); hi[k].append(None)
            continue
        w = np.exp(raw[m] - raw[m].max())
        p = populations(w, lab[m], nbas)
        bs = block_boot(w, lab[m], step[m], nbas, int(r))
        for k in dF:
            if p[0] > 0 and p[k - 1] > 0:
                dF[k].append(float(-math.log(p[k - 1] / p[0])))
                with np.errstate(divide="ignore", invalid="ignore"):
                    b = -np.log(bs[:, k - 1] / bs[:, 0])
                b = b[np.isfinite(b)]
                q = np.quantile(b, [0.16, 0.84]) if b.size > N_BOOT // 2 else [np.nan, np.nan]
                lo[k].append(None if not np.isfinite(q[0]) else float(q[0]))
                hi[k].append(None if not np.isfinite(q[1]) else float(q[1]))
            else:
                dF[k].append(None); lo[k].append(None); hi[k].append(None)
    # effective independent samples behind each population at the final round
    m = burnin_mask(step, ridx, r_now, d["burnin"]) & np.isfinite(raw)
    w = np.exp(raw[m] - raw[m].max())
    p_now = populations(w, lab[m], nbas) / w.sum()
    var = np.nanvar(block_boot(w, lab[m], step[m], nbas, 7), axis=0)
    n_eff = [float(p * (1 - p) / v) if v > 0 and 0 < p < 1 else None for p, v in zip(p_now, var)]
    n_basin = [int((lab[m] == k).sum()) for k in range(1, nbas + 1)]
    return {
        "target": target, "method": method, "cell": str(cell), "dump": str(d["dump"]), "round_now": r_now,
        "n_logged_rounds": len(times), "median_round_s": med_s, "gpu_hours_now": float(gh[-1]) if gh.size else None,
        "rounds": rounds.tolist(), "gpu_hours": gh.tolist(), "coverage": cov, "basins_found": found,
        "first_basin_round": first_basin,
        "first_basin_gpu_h": [None if f is None else float(gpu_hours(times, np.array([f]))[0][0]) for f in first_basin],
        "dF": {str(k): v for k, v in dF.items()}, "dF_lo": {str(k): v for k, v in lo.items()},
        "dF_hi": {str(k): v for k, v in hi.items()},
        "p_now": p_now.tolist(), "n_basin_samples": n_basin, "n_samples": int(m.sum()), "n_eff": n_eff,
        "ess_over_n": float(w.sum() ** 2 / (w @ w) / w.size),
    }


def convergence_time(gh: list[float], series: list, ref: float, tol: float) -> float | None:
    """GPU-hours after which the estimate stays within ``tol`` of ``ref`` (None if it never does)."""
    good = [s is not None and abs(s - ref) <= tol for s in series]
    if not good or not good[-1]:
        return None
    i = len(good) - 1
    while i > 0 and good[i - 1]:
        i -= 1
    return float(gh[i])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--targets", nargs="*", default=None)
    ap.add_argument("--set", default="af3")
    args = ap.parse_args()
    sel = json.loads(SEL.read_text())
    rs = [r for r in load_run_sets() if r.key == args.set][0]
    roots = [Path(r) if Path(r).is_absolute() else _REPO / r for r in rs.ablation_roots] + [Path(a) for a in ARCHIVE_ROOTS]
    index = _log_index()
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for t, T in sel.items():
        if len(T["basins"]) < 2 or (args.targets and t not in args.targets):
            continue
        print(f"== {t}: {len(T['basins'])} basins on {T['cv_x']} / {T['cv_y']}", flush=True)
        cells = {}
        for m in METHODS:
            best = None
            for root in roots:
                cell = root / t / m
                occ = cell / "occupancy.json"
                if not occ.is_file():
                    continue
                r = json.loads(occ.read_text()).get("completed_round") or 0
                if best is None or r > best[1]:
                    best = (cell, r, any(a in str(root) for a in ARCHIVE_ROOTS))
            if best is None:
                continue
            until = (best[0] / "occupancy.json").stat().st_mtime + 3600 if best[2] else None
            res = analyse(t, m, best[0], T, index, until)
            if res is not None:
                res["archived"] = best[2]
                cells[m] = res
                print(f"   {m:18s} R={res['round_now']:5d} GPUh={res['gpu_hours_now'] or float('nan'):7.1f} "
                      f"coverage {res['coverage'][-1]:.2f} basins {res['basins_found'][-1]}/{len(T['basins'])} "
                      f"p {np.round(res['p_now'], 4).tolist()} n_eff {[None if v is None else round(v) for v in res['n_eff']]}", flush=True)
        ref = {}
        iid = cells.get("iid")
        for k in range(2, len(T["basins"]) + 1):
            if iid and iid["n_basin_samples"][k - 1] >= MIN_REF and iid["dF"][str(k)][-1] is not None:
                ref[str(k)] = {"dF": iid["dF"][str(k)][-1], "lo": iid["dF_lo"][str(k)][-1], "hi": iid["dF_hi"][str(k)][-1],
                               "source": "iid", "n": iid["n_basin_samples"][k - 1]}
        for c in cells.values():
            c["t_conv"] = {k: convergence_time(c["gpu_hours"], c["dF"][k], r["dF"], TOL) for k, r in ref.items()}
            c["n_eff_per_gpu_h"] = [None if (v is None or not c["gpu_hours_now"]) else v / c["gpu_hours_now"] for v in c["n_eff"]]
        doc = {"target": t, "cv_x": T["cv_x"], "cv_y": T["cv_y"], "n_basins": len(T["basins"]),
               "pop": [b["pop"] for b in T["basins"]], "ref": ref, "tol": TOL, "cells": cells}
        (OUT / f"{t}.json").write_text(json.dumps(doc))
        summary[t] = {"ref": ref, "cells": {m: {k: c[k] for k in ("round_now", "gpu_hours_now", "coverage", "basins_found",
                                                                    "first_basin_gpu_h", "t_conv", "n_eff", "n_eff_per_gpu_h", "p_now", "archived")}
                                            for m, c in cells.items()}}
        for k, r in ref.items():
            print(f"   reference dF_{k} = {r['dF']:.2f} kBT (i.i.d., {r['n']} samples in basin {k}); time to within {TOL} kBT: "
                  + ", ".join(f"{m} {c['t_conv'][k]:.1f} GPUh" if c["t_conv"].get(k) is not None else f"{m} not yet" for m, c in cells.items()))
    for s in summary.values():
        for c in s["cells"].values():
            c["coverage"] = c["coverage"][-1]
            c["basins_found"] = c["basins_found"][-1]
    (OUT / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", OUT)


if __name__ == "__main__":
    main()

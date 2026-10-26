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
logs: every 10th, the rest filled with the median), in A100-equivalent hours: almost every round ran on an A100;
rounds on another GPU type are scaled by the cell's own A100/other median round-time ratio when it ran on both,
else by the ratio of the same arm across targets (the i.i.d. ConforNet cells that ran on L40S: about 0.7). The reference dF_k is the i.i.d. cell's final estimate where
it holds at least ``MIN_REF`` samples in basin k after burn-in; a cell has converged on dF_k at the GPU-hours
after which its estimate stays within ``TOL`` kBT of it. ``p_var`` (the bootstrap variance of each p_k at the final
round, unguarded) lets a reader add the squared bias against that reference to the variance: a biased cell can be
precise and wrong.

    pixi run python -m scripts.progress_report.convergence_basins [--targets mek1 PF0708 ...]
"""
from __future__ import annotations

import argparse
import json
import math
import os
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
#: Directories searched for Slurm logs (``--log-dirs``); a file name found in two of them is read once.
LOG_DIRS: list[Path] = [LOG_DIR]
MIN_REF = 20
TOL = 0.5  # kBT
N_POINTS = 60
N_BLOCKS = 20
N_BOOT = 300
FACTORS: dict[str, dict[str, float]] = {}
_ROUND_RE = re.compile(r"OneOPES MC round (\d+) done in ([0-9.]+)s")
_OUTPUT_RE = re.compile(r"OUTPUT=(\S+)")
HEAD_BYTES = 6000  # the head of a log searched for OUTPUT=


# ------------------------------------------------------------------------------------------- timing
GPU_KIND = {"ga": "A100", "gl": "L40S", "gh": "H200", "gb": "B200"}


def _log_index() -> list[dict[str, Any]]:
    """Every array and campaign log: the OUTPUT it ran, its round times, and the GPU type of its node."""
    import subprocess

    out = []
    files: dict[str, Path] = {}
    for d in LOG_DIRS:
        for f in list(Path(d).glob("ablation_*.out")) + list(Path(d).glob("campaign_*.out")):
            files.setdefault(f.name, f)
    for f in files.values():
        try:
            text = f.read_text(errors="replace")
            head = text[:HEAD_BYTES]
        except OSError:
            continue
        m = _OUTPUT_RE.search(head)
        j = re.search(r"_(\d+(?:_\d+)?)\.out$", f.name)
        if not m or not j:
            continue
        src = f.with_suffix(".err") if f.name.startswith("ablation_") else f
        if not src.is_file():
            continue
        rounds = []
        with src.open(errors="replace") as fh:
            for line in fh:
                if "done in" in line:
                    r = _ROUND_RE.search(line)
                    if r:
                        rounds.append((int(r.group(1)), float(r.group(2))))
        # a slim log of the reproducibility package records its node (scripts/repro/slim_logs.py)
        nd = re.match(r"NODE=(\S+)", text)
        out.append({"output": str(Path(m.group(1)).resolve()), "mtime": src.stat().st_mtime, "job": j.group(1),
                    "rounds": rounds, "gpu": "?", "node": nd.group(1) if nd else None})
    ids = sorted({x["job"] for x in out if not x["node"]})
    node: dict[str, str] = {x["job"]: x["node"] for x in out if x["node"]}
    for i in range(0, len(ids), 200):
        r = subprocess.run(["sacct", "-j", ",".join(ids[i:i + 200]), "-X", "-n", "-P", "-o", "JobID,NodeList"],
                           capture_output=True, text=True, timeout=300)
        for line in r.stdout.splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                node[a] = b
    for x in out:
        x["gpu"] = GPU_KIND.get(node.get(x["job"], "")[:2], "?")
    return out


def gpu_factors(index: list[dict[str, Any]]) -> dict[str, dict[str, float]]:
    """``cell output -> {gpu type: A100-equivalent factor}``: own ratio if the cell ran on both, else the arm's."""
    from collections import defaultdict

    med: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for x in index:
        med[x["output"]][x["gpu"]] += [t for _, t in x["rounds"]]
    arm: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for cell, d in med.items():
        for g, ts in d.items():
            if ts:
                arm[Path(cell).name][g].append(float(np.median(ts)))
    out: dict[str, dict[str, float]] = {}
    for cell, d in med.items():
        out[cell] = {"A100": 1.0}
        for g, ts in d.items():
            if g == "A100" or not ts:
                continue
            if d.get("A100"):
                out[cell][g] = float(np.median(d["A100"]) / np.median(ts))
            elif arm[Path(cell).name].get("A100") and arm[Path(cell).name].get(g):
                out[cell][g] = float(np.median(arm[Path(cell).name]["A100"]) / np.median(arm[Path(cell).name][g]))
            else:
                out[cell][g] = 1.0
    return out


def round_seconds(index: list[dict[str, Any]], cell: Path, until: float | None,
                  factors: dict[str, dict[str, float]] | None = None) -> dict[int, float]:
    """A100-equivalent ``round -> seconds`` for the run that wrote ``cell``; a log starting at round 1 restarts it."""
    want = str(cell.resolve())
    fac = (factors or {}).get(want, {})
    times: dict[int, float] = {}
    for x in sorted((x for x in index if x["output"] == want and (until is None or x["mtime"] <= until)), key=lambda x: x["mtime"]):
        f = fac.get(x["gpu"], 1.0)
        for i, (r, t) in enumerate(x["rounds"]):
            if i == 0 and r <= 10:
                times.clear()
            times[r] = t * f
    return times


def gpu_hours(times: dict[int, float], rounds: np.ndarray) -> tuple[np.ndarray, float]:
    r_max = int(rounds.max()) if rounds.size else 0
    within = [t for r, t in times.items() if r <= r_max]
    med = float(np.median(within)) if within else float("nan")
    per = np.array([times.get(r, med) for r in range(1, r_max + 1)])
    cum = np.concatenate([[0.0], np.cumsum(per)]) / 3600.0
    return cum[rounds.astype(int)], med


# -------------------------------------------------------------------------------------------- cells
def load_rows(target: str, method: str, cell: Path, estimator: str = "snis",
              normalization: str = "pooled", bias_timing: str | None = None) -> dict[str, Any] | None:
    """A cell's samples with their log weights before burn-in (``raw``), or None.

    ``estimator`` / ``normalization`` / ``bias_timing``: see :mod:`scripts.progress_report.mbar_weights`;
    ``snis`` / ``pooled`` / ``post`` goes through the original code (``bias_timing`` defaults to
    ``mbar_weights.DEFAULT_BIAS_TIMING``). Otherwise ``raw`` holds the weights at the final round after each rung's
    burn-in (``-inf`` before it, so ``burnin_mask(...) & isfinite(raw)`` at the final round still selects the
    estimate), and the dict adds ``estimator_used``, ``normalization_used``, ``estimator_info``, ``valid`` (rows
    with a weight), ``reweight_at(mask) -> log weights of the rows in mask`` (MBAR re-solved for that selection),
    ``bin_errors(mask, bin_index, n_bins, reference)`` and ``lineage`` (seed lineage per row, or None).
    """
    from scripts.progress_report import mbar_weights

    timing = mbar_weights.DEFAULT_BIAS_TIMING if bias_timing is None else bias_timing
    if not mbar_weights.uses_todays_code(estimator, normalization, timing):
        return _load_rows_alt(target, method, cell, estimator, normalization, timing)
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


def _load_rows_alt(target: str, method: str, cell: Path, estimator: str, normalization: str,
                   bias_timing: str = "post") -> dict[str, Any] | None:
    """``load_rows`` under another estimator, normalisation or bias timing (``mbar_weights``)."""
    from scripts.plot_ablation_5x11_system_fes import COMPOSITE_METHODS, DEFAULT_COMPOSITE_REPLICA_IDX_MAX, _newest_cv_dump_json, _shoot_fes
    from scripts.progress_report import mbar_weights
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
    if method in COMPOSITE_METHODS and estimator == "snis":  # MBAR pools every rung
        per_group = str(dump.get("bias_sharing", "")).lower() == "per_group"
        rows = p4.keep_replicas_upto(rows, max_idx=0 if per_group else DEFAULT_COMPOSITE_REPLICA_IDX_MAX)
    if len(rows) < 50:
        return None
    scales = p4.bias_scale_by_replica(dump) or None
    rows_w, timing = (mbar_weights.pre_deposit_rows(rows, dump_path) if bias_timing == "pre"
                      else (rows, {"bias_timing_used": "post"}))
    raw = np.asarray(reweight_log_weights_pooled(rows_w, burnin_fraction=0.0, kbt0=p4.KBT, policy=p4.SNIS_POLICY,
                                                 tempering_mode=dump.get("tempering_mode"),
                                                 bias_scale_by_replica=scales), dtype=np.float64)
    step = np.array([r.mc_step for r in rows], dtype=np.int64)
    ridx = np.array([r.replica_idx for r in rows], dtype=np.int64)
    burnin = float(spec.burnin)
    keep = burnin_mask(step, ridx, int(step.max()), burnin)
    cw = mbar_weights.alt_weights(rows, method=method, dump=dump, dump_path=dump_path, cell_dir=cell, keep=keep,
                                  snis_raw=raw, estimator=estimator, normalization=normalization,
                                  bias_scale_by_replica=scales, log=lambda s: print(s, flush=True))
    cw.info["bias_timing"] = timing
    del rows_w
    return {"dump": dump_path, "names": names, "burnin": burnin, "step": step, "ridx": ridx,
            "cv": np.array([r.cv for r in rows], dtype=np.float64), "raw": cw.log_w,
            "estimator_used": cw.estimator_used, "normalization_used": cw.normalization_used,
            "estimator_info": cw.info, "valid": cw.valid, "reweight_at": cw.reweight_at,
            "bin_errors": cw.bin_errors, "lineage": cw.walker,
            "alt_estimator": not mbar_weights.is_default(estimator, normalization),
            "bias_timing_used": timing.get("bias_timing_used")}


def bias_frozen_before_burnin(target: str, method: str, cell: Path) -> bool:
    """True when an OPES cell's bias froze before the burn-in cut of its last round, so SNIS is the MBAR estimate."""
    from scripts.progress_report.fes2d import campaign_yaml_for, fes_spec_from_campaign

    occ = cell / "occupancy.json"
    if not occ.is_file():
        return False
    o = json.loads(occ.read_text())
    if not o.get("frozen") or o.get("update_until") is None:
        return False
    burnin = float(fes_spec_from_campaign(campaign_yaml_for(target, method)).burnin)
    return int(o["update_until"]) <= burnin * int(o.get("completed_round") or 0)


def paper_estimator(target: str, method: str, cell: Path, est_kw: dict[str, str], mbar_opes: bool) -> dict[str, str]:
    """Loader keywords of the paper's estimator: epoch MBAR for an OPES cell whose bias still moved after burn-in."""
    if mbar_opes and method.startswith("opes") and not bias_frozen_before_burnin(target, method, cell):
        return {**est_kw, "estimator": "mbar"}
    return est_kw


def _cut_weights(d: dict[str, Any], m: np.ndarray) -> np.ndarray:
    """Linear weights of the rows in ``m``, shifted to a maximum of one."""
    lw = d["reweight_at"](m) if "reweight_at" in d else d["raw"][m]
    return np.exp(lw - lw.max())


def basin_free_energy_errors(d: dict[str, Any], m: np.ndarray, lab: np.ndarray, nbas: int) -> dict[str, Any] | None:
    """``dF_k = -log(p_k / p_1)`` of the rows in ``m`` with their analytic and between-walker errors.

    Only for a ``load_rows`` result under a non-default estimator or normalisation (``bin_errors``); basins are the
    bins (label ``k`` -> bin ``k - 1``), basin 1 the reference.
    """
    if "bin_errors" not in d:
        return None
    e = d["bin_errors"](m, lab[m] - 1, nbas, reference=0)
    out: dict[str, Any] = {"p": [float(v) for v in e["p"]]}
    for key in ("f_rel", "se_rel_analytic", "se_rel_walker"):
        if key in e:
            out[key] = [None if not np.isfinite(v) else float(v) for v in e[key][1:]]
    return out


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


def analyse(target: str, method: str, cell: Path, T: dict, index, until: float | None,
            estimator: str = "snis", normalization: str = "pooled",
            bias_timing: str | None = None) -> dict[str, Any] | None:
    from scripts.progress_report import mbar_weights

    timing = mbar_weights.DEFAULT_BIAS_TIMING if bias_timing is None else bias_timing
    alt = not mbar_weights.uses_todays_code(estimator, normalization, timing)
    report_alt = not mbar_weights.is_default(estimator, normalization)
    d = load_rows(target, method, cell, estimator, normalization, timing) if alt else load_rows(target, method, cell)
    if d is None:
        return None
    usable = d["valid"] if alt else np.isfinite(d["raw"])
    nbas = len(T["basins"])
    step, ridx, raw = d["step"], d["ridx"], d["raw"]
    lab, flat = basin_of(d["cv"], d["names"], T)
    r_now = int(step.max())
    rounds = np.unique(np.linspace(max(1, r_now // N_POINTS), r_now, N_POINTS).astype(int))
    times = round_seconds(index, cell if until is None else Path(str(cell).replace("_barrier250", "")), until, FACTORS)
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
        m = burnin_mask(step, ridx, int(r), d["burnin"]) & usable
        if m.sum() < 20:
            for k in dF:
                dF[k].append(None); lo[k].append(None); hi[k].append(None)
            continue
        w = _cut_weights(d, m)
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
    m = burnin_mask(step, ridx, r_now, d["burnin"]) & usable
    w = _cut_weights(d, m)
    p_now = populations(w, lab[m], nbas) / w.sum()
    var = np.nanvar(block_boot(w, lab[m], step[m], nbas, 7), axis=0)
    n_basin = [int((lab[m] == k).sum()) for k in range(1, nbas + 1)]
    # an effective count needs the basin to be sampled: below 10 samples the bootstrap variance is ~0 and meaningless
    # ... and a weight: a basin holding samples but ~0 reweighted population (p ~ 1e-10) has var ~ 0 as well
    n_eff = [float(p * (1 - p) / v) if v > 0 and min(p, 1 - p) > 1e-4 and nb_k >= 10 else None
             for p, v, nb_k in zip(p_now, var, n_basin)]
    extra: dict[str, Any] = {}
    if alt:
        extra["bias_timing"] = d["bias_timing_used"]
    if report_alt:  # the estimator behind the weights, and the final-round dF_k with analytic / between-walker errors
        extra = {**extra, "estimator": estimator, "normalization": normalization, "estimator_used": d["estimator_used"],
                 "normalization_used": d["normalization_used"], "estimator_info": d["estimator_info"],
                 "dF_err": basin_free_energy_errors(d, m, lab, nbas)}
    return {**extra, **{
        "target": target, "method": method, "cell": str(cell), "dump": str(d["dump"]), "round_now": r_now,
        "n_logged_rounds": len(times), "median_round_s": med_s, "gpu_hours_now": float(gh[-1]) if gh.size else None,
        "rounds": rounds.tolist(), "gpu_hours": gh.tolist(), "coverage": cov, "basins_found": found,
        "first_basin_round": first_basin,
        "first_basin_gpu_h": [None if f is None else float(gpu_hours(times, np.array([f]))[0][0]) for f in first_basin],
        "dF": {str(k): v for k, v in dF.items()}, "dF_lo": {str(k): v for k, v in lo.items()},
        "dF_hi": {str(k): v for k, v in hi.items()},
        "p_now": p_now.tolist(), "p_var": [float(v) for v in var], "n_basin_samples": n_basin, "n_samples": int(m.sum()),
        "n_eff": n_eff,
        "ess_over_n": float(w.sum() ** 2 / (w @ w) / w.size),
    }}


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
    ap.add_argument("--selection", type=Path, default=SEL)
    ap.add_argument("--reuse", type=Path, help="Reuse unchanged cell estimates from a prior build on the same basin map")
    ap.add_argument("--out", type=Path, default=OUT, help=f"output directory (default {OUT})")
    ap.add_argument("--mbar-opes", action="store_true",
                    help="epoch MBAR for OPES cells whose bias moved after burn-in (the paper's estimator)")
    ap.add_argument("--log-dirs", nargs="*", type=Path, default=None, help=f"Slurm log directories (default {LOG_DIR})")
    from scripts.progress_report.mbar_weights import add_estimator_args, estimator_kwargs
    from tps_cofolding.evaluation.tps.epoch_mbar import ReplayMismatchError

    add_estimator_args(ap)
    args = ap.parse_args()
    if args.log_dirs:
        LOG_DIRS[:] = args.log_dirs
    est_kw = estimator_kwargs(args)
    sel = json.loads(args.selection.read_text())
    rs = [r for r in load_run_sets() if r.key == args.set][0]
    snapshot_path = os.environ.get("TPS_FES_SNAPSHOT")
    pinned_cells = json.loads(Path(snapshot_path).read_text())["cells"] if snapshot_path else None
    index = _log_index()
    FACTORS.update(gpu_factors(index))
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    summary = {}
    for t, T in sel.items():
        if len(T["basins"]) < 2 or (args.targets and t not in args.targets):
            continue
        print(f"== {t}: {len(T['basins'])} basins on {T['cv_x']} / {T['cv_y']}", flush=True)
        cells = {}
        prior_path = args.reuse / f"{t}.json" if args.reuse else None
        previous = json.loads(prior_path.read_text()) if prior_path and prior_path.exists() else {}
        for m in METHODS:
            best = None
            configured = [p for p, _label in rs.cell_dirs(_REPO, t, m)]
            candidates = configured if rs.cell_overrides.get(f"{t}/{m}") else configured + [Path(a) / t / m for a in ARCHIVE_ROOTS]
            for cell in candidates:
                root = cell.parents[1]
                occ = cell / "occupancy.json"
                pinned = pinned_cells.get(str(cell.resolve())) if pinned_cells is not None else None
                if pinned_cells is not None and pinned is None:
                    continue
                if pinned:
                    r = pinned["dump_step"]
                elif occ.is_file():
                    r = json.loads(occ.read_text()).get("completed_round") or 0
                else:
                    continue
                if best is None or r > best[1]:
                    best = (cell, r, any(a in str(root) for a in ARCHIVE_ROOTS))
            if best is None:
                continue
            until = (best[0] / "occupancy.json").stat().st_mtime + 3600 if best[2] else None
            kw = paper_estimator(t, m, best[0], est_kw, args.mbar_opes)
            try:
                old = previous.get("cells", {}).get(m)
                same = old and old["round_now"] == best[1] and Path(old["cell"]).resolve() == best[0].resolve()
                same = same and previous.get("n_basins") == len(T["basins"]) and previous.get("cv_x") == T["cv_x"] and previous.get("cv_y") == T["cv_y"]
                same = same and (m == "iid" or old.get("bias_timing") in ("pre", "mixed"))
                same = same and (kw.get("estimator") != "mbar" or old.get("estimator_used") == "mbar")
                if same:
                    res = old
                    print(f"   {m}: reusing unchanged pinned round {best[1]}", flush=True)
                else:
                    res = analyse(t, m, best[0], T, index, until, **kw)
            except ReplayMismatchError as e:
                print(f"   {m}: epoch replay failed ({e}); SNIS with the bias before each draw", flush=True)
                res = analyse(t, m, best[0], T, index, until, **est_kw)
                if res is not None:
                    res["replay_failed"] = str(e)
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
               "pop": [b["pop"] for b in T["basins"]], "ref": ref, "tol": TOL, "cells": cells, **est_kw}
        (out / f"{t}.json").write_text(json.dumps(doc))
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
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote", out)


if __name__ == "__main__":
    main()

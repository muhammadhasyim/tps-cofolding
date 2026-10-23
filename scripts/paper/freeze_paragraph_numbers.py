#!/usr/bin/env python
"""Numbers of the paper's occupancy-freeze paragraph (Results, "The error falls ..."), at the frozen matrix.

For the OPES cells of 1a9u (the matrix cells, whose bias froze after 33-35 rounds, and the same cells run without
the freeze), chignolin and MAP2K1-FZC: the round the bias froze, the last round, the share of the cell's samples
(unweighted, all rungs, burn-in included) inside the region the i.i.d. reference resolves -- the same region and
grid as ``convergence_agnostic`` (even i.i.d. walkers after burn-in, fine grid, smoothed counts >= MIN_REF) -- in
windows of rounds, the Kish effective sample size of the kept samples under the paper's estimator, and the
free-energy error against the reference as ``convergence_agnostic`` defines it.

    python -m scripts.paper.freeze_paragraph_numbers --out outputs/analysis/matrix_freeze_20261020/freeze_paragraph.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

_REPO = Path(__file__).resolve().parents[2]
for p in (_REPO, _REPO / "src"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from scripts.progress_report import convergence_agnostic as ca  # noqa: E402
from scripts.progress_report import convergence_basins as cb  # noqa: E402
from scripts.progress_report.basin_fes_by_method import cell_dir  # noqa: E402

NOFREEZE = _REPO / "outputs/ablation_5x11_af3_nofreeze"
WINDOWS = ((1, 25), (100, 200), (800, None))
CELLS = {"1a9u": ("opes_metad", "opes_explore"), "chignolin": ("opes_metad", "opes_explore"),
         "mek1": ("opes_metad", "opes_explore")}


def fine_bins(d: dict, T: dict) -> np.ndarray:
    ix, iy = d["names"].index(T["cv_x"]), d["names"].index(T["cv_y"])
    fx = np.floor((d["cv"][:, ix] - T["x"][0]) / (T["x"][1] - T["x"][0]) * ca.NF).astype(int)
    fy = np.floor((d["cv"][:, iy] - T["y"][0]) / (T["y"][1] - T["y"][0]) * ca.NF).astype(int)
    ok = (fx >= 0) & (fx < ca.NF) & (fy >= 0) & (fy < ca.NF) & np.isfinite(d["cv"][:, ix]) & np.isfinite(d["cv"][:, iy])
    return np.where(ok, fx * ca.NF + fy, -1)


def reference(t: str, T: dict) -> tuple[np.ndarray, np.ndarray]:
    """(omega, F_ref) on the fine grid, exactly as convergence_agnostic builds them."""
    iid = cb.load_rows(t, "iid", cell_dir(t, "iid", T.get("archived") or []))
    dump = json.loads(Path(iid["dump"]).read_text())
    walker = np.array([int(r.get("walker_idx", 0)) for r in dump["samples"]])
    even = walker % 2 == 0
    keep = cb.burnin_mask(iid["step"][even], iid["ridx"][even], int(iid["step"].max()), iid["burnin"])
    g = fine_bins(iid, T)[even][keep]
    counts = ca.smooth(np.bincount(g[g >= 0], minlength=ca.NF * ca.NF).astype(float).reshape(ca.NF, ca.NF),
                       ca.SIG_F, norm=False)
    omega = counts >= ca.MIN_REF
    with np.errstate(divide="ignore"):
        f_ref = -np.log(counts / counts.sum())
    return omega, f_ref


def cell_numbers(t: str, m: str, cell: Path, T: dict, omega: np.ndarray, f_ref: np.ndarray) -> dict | None:
    from tps_cofolding.evaluation.tps.epoch_mbar import ReplayMismatchError

    kw = cb.paper_estimator(t, m, cell, {}, True)
    try:
        d = cb.load_rows(t, m, cell, **kw)
    except ReplayMismatchError as e:
        print(f"{t} {m}: epoch replay failed ({e}); SNIS", flush=True)
        d = cb.load_rows(t, m, cell)
    if d is None:
        return None
    g = fine_bins(d, T)
    inside = (g >= 0) & omega.reshape(-1)[np.clip(g, 0, None)]
    step = d["step"]
    share = {}
    for lo, hi in WINDOWS:
        sel = (step >= lo) & (step <= (hi if hi is not None else step.max()))
        share[f"{lo}-{hi if hi is not None else 'end'}"] = float(inside[sel].mean()) if sel.any() else None
    r_end = int(step.max())
    last = (step > 0.6 * r_end)
    share["last_40pct"] = float(inside[last].mean()) if last.any() else None
    usable = d["valid"] if "valid" in d else np.isfinite(d["raw"])
    keep = cb.burnin_mask(step, d["ridx"], r_end, d["burnin"]) & usable
    lw = d["reweight_at"](keep) if "reweight_at" in d else d["raw"][keep]
    w = np.exp(lw - lw.max())
    ess = float(w.sum() ** 2 / (w @ w))
    gk = g[keep]
    hf = np.bincount(gk[gk >= 0], weights=w[gk >= 0], minlength=ca.NF * ca.NF).reshape(ca.NF, ca.NF)
    with np.errstate(divide="ignore"):
        fx = -np.log(ca.smooth(hf, ca.SIG_F))
    seen = omega & np.isfinite(fx)
    dev = (fx - f_ref)[seen]
    dev = dev - dev.mean() if dev.size else dev
    e2 = np.concatenate([np.minimum(dev ** 2, ca.MISS_KBT ** 2), np.full(int((omega & ~seen).sum()), ca.MISS_KBT ** 2)])
    occ = cell / "occupancy.json"
    o = json.loads(occ.read_text()) if occ.is_file() else {}
    return {"cell": str(cell), "round_end": r_end, "update_until": o.get("update_until"), "frozen": o.get("frozen"),
            "estimator": d.get("estimator_used", "snis"), "share_in_reference_region": share, "kish_ess": ess,
            "n_kept": int(keep.sum()), "err_kbt": float(np.sqrt(e2.mean())) if e2.size else None}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    S = json.loads(ca.SEL.read_text())
    doc = {}
    for t, methods in CELLS.items():
        T = S[t]
        omega, f_ref = reference(t, T)
        doc[t] = {"n_resolved": int(omega.sum())}
        for m in methods:
            for tag, cell in (("matrix", cell_dir(t, m, T.get("archived") or [])), ("nofreeze", NOFREEZE / t / m)):
                if not cell.is_dir():
                    continue
                r = cell_numbers(t, m, cell, T, omega, f_ref)
                if r is not None:
                    doc[t][f"{m}/{tag}"] = r
                    print(t, m, tag, json.dumps({k: v for k, v in r.items() if k != "cell"}), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(doc, indent=1))


if __name__ == "__main__":
    main()

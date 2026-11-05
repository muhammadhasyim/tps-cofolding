"""Cross-method MBAR of one EF-Tu condition: every method's samples, one set of weights for the model law.

States, all on the two bias CVs ``s`` (every method of a condition biases the same pair):

* i.i.d.: ``u = 0`` (the model law itself);
* every biased cell (OPES MetaD/Explore, and replica 0 of Composite MetaD/Explore, whose base replica carries no
  path or multithermal term): one state per replayed epoch bank that holds kept samples, ``u_k = beta V_k(s)``.

Every bank is evaluated on every kept sample of every method, MBAR is solved once (gauge ``f_iid = 0``), and each
sample's weight for the unbiased law is ``W_n = 1 / sum_b N_b e^{f_b - u_b(s_n)}``, normalised over the pooled
set. Method disagreement is not a gate here; it is measured separately (leave-one-method-out).

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.pool --cond apo [--epochs 10] [--leave-out opes_explore]
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from scripts.analysis.eftu_pooled_mbar.cells import BIAS_CVS, METHODS, OUT

def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_cell(cond: str, method: str, n_epochs: int) -> dict | None:
    base = OUT / "cells" / f"{cond}__{method}__K{n_epochs}"
    if not base.with_suffix(".npz").is_file():
        return None
    z = np.load(base.with_suffix(".npz"))
    rec = json.loads(base.with_suffix(".json").read_text())
    keep = z["keep"]
    d = {"method": method, "rec": rec, "names": [str(n) for n in z["names"]],
         "step": z["step"][keep], "walker": z["walker"][keep], "cv": z["cv"][keep],
         "state": z["state_of_sample"][keep]}
    if method != "iid":
        from tps_cofolding.physics.bias.opes_gpu import TorchOPESBias

        sds = torch.load(OUT / "cells" / f"{cond}__{method}__banks_K{n_epochs}.pt", weights_only=False)
        d["banks"] = [TorchOPESBias.from_state_dict(sd) for sd in sds]
    return d


def pool_condition(cond: str, n_epochs: int = 10, leave_out: tuple[str, ...] = (), tag: str = "") -> Path:
    from tps_cofolding.evaluation.tps.epoch_mbar import evaluate_bank_kbt
    from tps_cofolding.physics.mbar import (
        mbar_log_weights,
        mbar_overlap_matrix,
        solve_mbar_free_energies,
    )

    cells = [c for m in METHODS if m not in leave_out and (c := load_cell(cond, m, n_epochs)) is not None]
    missing = [m for m in METHODS if m not in leave_out and m not in {c["method"] for c in cells}]
    if missing:
        raise FileNotFoundError(f"{cond}: cell inputs missing for {missing}")
    names = cells[0]["names"]
    for c in cells:
        if c["names"] != names:
            raise ValueError(f"{cond}: CV names of {c['method']} differ from {cells[0]['method']}")
    s = np.concatenate([c["cv"][:, :2] for c in cells])
    n_total = s.shape[0]
    method_of = np.concatenate([np.full(len(c["step"]), i, dtype=np.int8) for i, c in enumerate(cells)])
    # sampled states: i.i.d. first (gauge), then each biased cell's epochs that hold kept samples
    labels, n_k, rows, state_of = [], [], [], np.empty(n_total, dtype=np.int64)
    offset = 0
    for i, c in enumerate(cells):
        n_c = len(c["step"])
        if c["method"] == "iid":
            k = len(labels)
            labels.append("iid")
            n_k.append(n_c)
            rows.append(None)
            state_of[offset:offset + n_c] = k
        else:
            for e in np.unique(c["state"]):
                k = len(labels)
                lab = c["rec"]["state_labels"][int(e)]
                labels.append(f"{c['method']}: {lab}")
                sel = c["state"] == e
                n_k.append(int(sel.sum()))
                rows.append((i, int(e)))
                state_of[offset:offset + n_c][sel] = k
        offset += n_c
    if "iid" in leave_out:
        log(f"{cond}: i.i.d. left out; gauge is the first state")
    t0 = time.time()
    u = np.zeros((len(labels), n_total), dtype=np.float64)
    for k, r in enumerate(rows):
        if r is None:
            continue
        ci, e = r
        u[k] = evaluate_bank_kbt(cells[ci]["banks"][e], s)
    log(f"{cond}: u_kn {u.shape} built in {time.time() - t0:.0f}s")
    n_k = np.asarray(n_k, dtype=np.float64)
    t0 = time.time()
    sol = solve_mbar_free_energies(u, n_k, backend="numpy")
    log(f"{cond}: MBAR solved in {time.time() - t0:.0f}s (converged={sol.converged}, |g|={sol.gradient_norm:.2e}, "
        f"{sol.n_iterations} iterations)")
    log_w = mbar_log_weights(u, n_k, sol.free_energies, backend="numpy")
    overlap = mbar_overlap_matrix(u, n_k, sol.free_energies)
    w = np.exp(log_w - log_w.max())
    per_method = {}
    for i, c in enumerate(cells):
        m = method_of == i
        wm = w[m]
        per_method[c["method"]] = {
            "n": int(m.sum()),
            "weight_share": float(wm.sum() / w.sum()),
            "kish_ess": float(wm.sum() ** 2 / (wm @ wm)) if wm.size else 0.0,
            "round": int(c["rec"]["pin"]["round"]),
            "generation": c["rec"]["pin"]["generation"],
        }
    # smallest overlap of each state with any other state
    off = overlap - np.diag(np.diag(overlap))
    report = {
        "condition": cond, "n_epochs": n_epochs, "leave_out": list(leave_out), "n_samples": int(n_total),
        "n_states": len(labels), "labels": labels, "n_k": n_k.tolist(), "f_k": sol.free_energies.tolist(),
        "converged": bool(sol.converged), "gradient_norm": float(sol.gradient_norm),
        "kish_ess_total": float(w.sum() ** 2 / (w @ w)), "per_method": per_method,
        "max_offdiag_overlap_by_state": off.max(axis=1).tolist(),
        "bias_cvs": list(BIAS_CVS), "cv_names": names,
    }
    out_dir = OUT / "pooled"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{cond}__K{n_epochs}" + (f"__{tag}" if tag else "")
    np.savez(out_dir / f"{stem}.npz", log_w=log_w, method=method_of,
             methods=np.array([c["method"] for c in cells]), state=state_of,
             step=np.concatenate([c["step"] for c in cells]), walker=np.concatenate([c["walker"] for c in cells]),
             cv=np.concatenate([c["cv"] for c in cells]).astype(np.float32), names=np.array(names),
             f_k=sol.free_energies, n_k=n_k, overlap=overlap)
    (out_dir / f"{stem}.json").write_text(json.dumps(report, indent=1))
    if not leave_out:  # the full matrix, reused by the leave-one-method-out and single-method variants
        np.save(out_dir / f"{stem}__u_kn.npy", u.astype(np.float32))
    log(f"{cond}: Kish ESS {report['kish_ess_total']:.0f} of {n_total}; "
        + ", ".join(f"{m} {v['weight_share']:.2f}" for m, v in per_method.items()))
    return out_dir / f"{stem}.json"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cond", required=True)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--leave-out", nargs="*", default=[])
    a = ap.parse_args()
    tag = "lomo_" + "_".join(a.leave_out) if a.leave_out else ""
    pool_condition(a.cond, a.epochs, tuple(a.leave_out), tag)


if __name__ == "__main__":
    main()

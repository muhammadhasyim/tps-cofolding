"""Per-cell inputs of the cross-method MBAR: pinned generation, replica-0 rows, epoch banks.

For one EF-Tu cell (condition x method) this pins the newest complete checkpoint generation, reads its CV dump,
keeps the replica-0 rows (every row of an i.i.d. cell), applies the paper's burn-in (first 40% of rounds of a
biased cell, none for i.i.d.) and, for a biased cell, replays the deposit journal into epoch banks
(``mbar_weights.opes_epoch_table``: K epochs evenly spaced in rounds plus the final bank, every replayed row
checked against the bias it recorded). The banks are what the condition-level MBAR evaluates on every other
method's samples (:mod:`scripts.analysis.eftu_pooled_mbar.pool`).

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.cells --cell apo/opes_metad [--epochs 10]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "outputs/analysis/eftu_atlas_mbar_20261103"
CONDS = ("apo", "gdp", "gnp", "ternary", "aurodox")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
BIAS_CVS = ("rmsd_to_gdp_form", "rmsd_to_gtp_form")
BURNIN = 0.4
PIN_1NOV = ROOT / "outputs/analysis/eftu_expanded_20261101/manifest.json"


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while block := fh.read(chunk):
            h.update(block)
    return h.hexdigest()


def candidate_cell_dirs(cond: str, method: str) -> list[Path]:
    """The in-tree cell and the copy the 1 Nov pin used (an off-site backup for some cells)."""
    dirs = [ROOT / f"outputs/eftu_switch_af3/eftu_{cond}/{method}"]
    if PIN_1NOV.is_file():
        rec = json.loads(PIN_1NOV.read_text())["by_cell_key"].get(f"{cond}/{method}")
        if rec and Path(rec["cell"]) not in dirs:
            dirs.append(Path(rec["cell"]))
    return [d for d in dirs if d.is_dir()]


def generation_ok(gen: Path, biased: bool) -> str | None:
    """``None`` if the generation is complete, else why not."""
    if not (gen / "all_replicas_cv_dump.json").is_file():
        return "no all_replicas_cv_dump.json"
    if not (gen / "manifest.json").is_file():
        return "no manifest.json"
    if biased:
        j = gen / "rank_000" / "deposit_journal.jsonl"
        if not j.is_file() or j.stat().st_size == 0:
            return "empty or missing rank_000/deposit_journal.jsonl"
        if not (gen / "rank_000" / "state.pt").is_file():
            return "no rank_000/state.pt (live bank)"
    return None


def pin_cell(cond: str, method: str) -> dict:
    """Newest complete generation over the candidate copies (ties: the in-tree copy)."""
    biased = method != "iid"
    best, rejected = None, []
    for order, cell in enumerate(candidate_cell_dirs(cond, method)):
        for gen in sorted((cell / "checkpoints").glob("step_*")):
            step = int(gen.name.split("_")[1].split("-")[0])
            why = generation_ok(gen, biased)
            if why:
                rejected.append({"generation": str(gen), "reason": why})
                continue
            if best is None or step > best[0] or (step == best[0] and order < best[1]):
                best = (step, order, cell, gen)
    if best is None:
        raise FileNotFoundError(f"{cond}/{method}: no complete generation; rejected {rejected[-3:]}")
    step, _, cell, gen = best
    return {"cell": str(cell), "generation": str(gen), "round": step, "rejected": rejected}


def live_bank(gen: Path, cond: str, method: str):
    """Replica 0's live bank at the pinned generation: ``state.pt``, or the exported ``live_opes_bank.json`` of the
    same generation in an earlier analysis snapshot (older ``state.pt`` schemas the loader no longer reads)."""
    from tps_cofolding.evaluation.tps.epoch_mbar import live_bank_from_state_pt, load_live_bank
    from tps_cofolding.evaluation.tps.oneopes_checkpoint import CheckpointError

    try:
        return live_bank_from_state_pt(gen / "rank_000" / "state.pt", group=0), "state.pt"
    except CheckpointError as exc:
        pattern = f"outputs/analysis/*/snapshot/eftu_{cond}/{method}/checkpoints/{gen.name}/live_opes_bank.json"
        found = sorted(ROOT.glob(pattern))
        if not found:
            raise FileNotFoundError(f"{gen}: {exc}; no exported live_opes_bank.json ({pattern})") from exc
        return load_live_bank(found[0]), str(found[0].relative_to(ROOT))


def epoch_banks(gen: Path, cond: str, method: str, step: np.ndarray, walker: np.ndarray, s: np.ndarray,
                n_epochs: int, *, swaps: bool):
    """Replica 0's bank history replayed from the deposit journal, cut into ``n_epochs`` epochs plus the final bank.

    Every journal row's recorded pre-deposit bias is checked against the replay. In a replica-exchange cell an
    accepted swap recentres the walker slot's adaptive-sigma average (``notify_walker_discontinuity``); the journal
    does not log swaps, but a swap after round ``t``'s deposit shows as a dump CV (post-swap path) that differs from
    the journal CV of the same ``(round, walker)``, so the replay applies the reset there. Without it the replayed
    composite bank departs at the first deposit (16.7 kT on apo Comp MetaD); with it it matches to 6e-12 kT.
    """
    from tps_cofolding.evaluation.tps.epoch_mbar import (
        assign_epoch_states,
        epoch_layout,
        evaluate_bank_kbt,
        fresh_bank_like,
        load_journal_records,
        replay_tolerance_kbt,
    )

    live, source = live_bank(gen, cond, method)
    max_step = int(step.max())
    if live.update_until is not None:
        raise ValueError(f"{cond}/{method}: bank froze at {live.update_until}; the EF-Tu banks never froze")
    recs = load_journal_records(gen / "rank_000" / "deposit_journal.jsonl", max_step=max_step, replica_idx=0)
    by: dict[int, list[int]] = {}
    for i, r in enumerate(recs):
        by.setdefault(int(r.mc_step), []).append(i)
    jsteps = sorted(by)
    starts, reps = epoch_layout(jsteps[0], jsteps[-1], n_epochs, available_steps=jsteps)
    dump_cv = {(int(a), int(b)): c for a, b, c in zip(step, walker, s)}
    bank = fresh_bank_like(live)
    kbt = float(bank.kbt)
    tol = replay_tolerance_kbt(live)
    snaps, worst, worst_step, n_swaps, n_checked = {}, 0.0, None, 0, 0
    want = {int(r) for r in reps}
    t0 = time.time()
    for t in jsteps:
        idx = by[t]
        cvt = torch.as_tensor([recs[i].cv for i in idx], dtype=bank.dtype, device=bank.device)
        if t in want:
            snaps[t] = bank.snapshot()
        replayed = (bank.batch_evaluate(cvt) / kbt).detach().cpu().numpy()
        recorded = np.asarray([recs[i].explore_bias_kbt for i in idx], dtype=np.float64)
        err = float(np.max(np.abs(replayed - recorded)))
        n_checked += len(idx)
        if err > worst:
            worst, worst_step = err, t
        if err > tol:
            raise RuntimeError(f"{cond}/{method}: replay differs from the journal by {err:.3e} kT at round {t} "
                               f"(tolerance {tol:.1e}, {n_swaps} swap resets so far)")
        heights = [recs[i].height_scale_live for i in idx]
        scales = None if all(h is None or float(h) == 1.0 for h in heights) else torch.as_tensor(
            [1.0 if h is None else float(h) for h in heights], dtype=bank.dtype, device=bank.device)
        wids = [int(recs[i].walker_idx) for i in idx]
        bank.update_batch(cvt, t, height_scales=scales, walker_ids=wids)
        if swaps:
            for i, w in zip(idx, wids):
                d = dump_cv.get((t, w))
                if d is not None and float(np.max(np.abs(np.asarray(d) - np.asarray(recs[i].cv[:2])))) > 1e-6:
                    bank.notify_walker_discontinuity(w)
                    n_swaps += 1
    # the replayed final bank against the live one, on the kept samples' CVs
    rng = np.random.default_rng(0)
    pick = rng.choice(len(s), size=min(20_000, len(s)), replace=False)
    live_err = float(np.max(np.abs(evaluate_bank_kbt(bank, s[pick]) - evaluate_bank_kbt(live, s[pick]))))
    if live_err > tol:
        raise RuntimeError(f"{cond}/{method}: replayed final bank differs from the live bank by {live_err:.3e} kT")
    banks = [snaps[int(r)] for r in reps] + [bank]
    labels = [f"epoch {e} [{int(starts[e])}..] @ round {int(r)}" for e, r in enumerate(reps)] + [
        f"final bank (round {jsteps[-1]})"]
    state = assign_epoch_states(step, starts, jsteps[-1])
    info = {"n_epochs": int(len(starts)), "epoch_starts": starts.tolist(), "epoch_rounds": reps.tolist(),
            "live_bank": source, "n_journal_rows": len(recs), "n_checked": n_checked,
            "journal_max_abs_err_kbt": worst, "journal_worst_round": worst_step, "swap_resets": n_swaps,
            "final_vs_live_max_abs_err_kbt": live_err, "tolerance_kbt": tol, "replay_seconds": time.time() - t0}
    log(f"{cond}/{method}: replayed {len(recs)} rows to round {jsteps[-1]} in {info['replay_seconds']:.0f}s, "
        f"max |dV| {worst:.2e} kT, final vs live {live_err:.2e} kT, {n_swaps} swap resets")
    return banks, labels, state, info


def build_cell(cond: str, method: str, n_epochs: int) -> Path:
    from scripts.plot_ablation_5x11_system_fes import _shoot_fes
    from scripts.progress_report.convergence_basins import burnin_mask
    from tps_cofolding.evaluation.tps.oneopes_fes import filter_replica_samples

    out_dir = OUT / "cells"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{cond}__{method}"
    pin = pin_cell(cond, method)
    gen = Path(pin["generation"])
    dump_path = gen / "all_replicas_cv_dump.json"
    log(f"{tag}: round {pin['round']} from {gen}")
    pin["dump_sha256"] = sha256(dump_path)
    dump = json.loads(dump_path.read_text(encoding="utf-8"))
    names = [str(n) for n in (dump.get("stored_cv_names") or dump.get("dump_cvs") or [])]
    if tuple(names[:2]) != BIAS_CVS:
        raise ValueError(f"{tag}: leading CVs are {names[:2]}, expected the bias CVs {BIAS_CVS}")
    rows_all = filter_replica_samples(dump.get("samples") or [])
    scales = _shoot_fes().bias_scale_by_replica(dump) or {}
    del dump
    ridx_all = np.fromiter((int(r.replica_idx) for r in rows_all), dtype=np.int16, count=len(rows_all))
    cv_all = np.asarray([r.cv for r in rows_all], dtype=np.float32)
    rows = [r for r in rows_all if int(r.replica_idx) == 0]
    del rows_all
    step = np.fromiter((int(r.mc_step) for r in rows), dtype=np.int64, count=len(rows))
    walker = np.fromiter((int(r.walker_idx) for r in rows), dtype=np.int64, count=len(rows))
    cv = np.asarray([r.cv for r in rows], dtype=np.float64)
    lpw = np.array([0.0 if r.log_path_weight is None else float(r.log_path_weight) for r in rows])
    mt = np.array([0.0 if r.multithermal_bias_kbt is None else float(r.multithermal_bias_kbt) for r in rows])
    frac = 0.0 if method == "iid" else BURNIN
    keep = burnin_mask(step, np.zeros_like(step), int(step.max()), frac)
    rec = {"pin": pin, "names": names, "n_rows_replica0": int(len(rows)), "n_kept": int(keep.sum()),
           "burnin_fraction": frac, "max_abs_log_path_weight": float(np.abs(lpw).max()),
           "max_abs_multithermal": float(np.abs(mt).max())}
    if rec["max_abs_log_path_weight"] > 1e-9 or rec["max_abs_multithermal"] > 1e-9:
        raise ValueError(f"{tag}: replica-0 rows carry a path or multithermal term ({rec}); "
                         "the cross-method states assume the untempered base law")
    state_of_sample = np.zeros(len(rows), dtype=np.int64)
    if method != "iid":
        a0 = float(scales.get(0, 1.0)) if isinstance(scales, dict) else 1.0
        if abs(a0 - 1.0) > 1e-12:
            raise ValueError(f"{tag}: replica-0 bias scale {a0} != 1")
        banks, labels, state_of_sample, info = epoch_banks(
            gen, cond, method, step, walker, cv[:, :2], n_epochs, swaps=method.startswith("composite"),
        )
        rec["epochs"] = info
        rec["state_labels"] = labels
        torch.save([b.state_dict() for b in banks], out_dir / f"{tag}__banks_K{n_epochs}.pt")
    np.savez(out_dir / f"{tag}__K{n_epochs}.npz", step=step, walker=walker, cv=cv, names=np.array(names),
             keep=keep, state_of_sample=state_of_sample, ridx_all=ridx_all, cv_all=cv_all)
    path = out_dir / f"{tag}__K{n_epochs}.json"
    path.write_text(json.dumps(rec, indent=1, default=str))
    log(f"{tag}: {rec['n_kept']} kept of {rec['n_rows_replica0']} replica-0 rows; "
        f"{len(rec.get('state_labels', [])) or 1} state(s)")
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--cell", required=True, help="<cond>/<method>")
    ap.add_argument("--epochs", type=int, default=10)
    a = ap.parse_args()
    cond, method = a.cell.split("/")
    build_cell(cond, method, a.epochs)


if __name__ == "__main__":
    main()

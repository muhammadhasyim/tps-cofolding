#!/usr/bin/env python3
"""Diagnose TPS MC logs: accept rates, rejection causes, energy, and clashes.

Reads ``tps_mc.jsonl`` (optionally with new ``reject_reason`` / ``delta_u_kj_mol``
fields) and, when present, ``tps_terminal_ensemble.npz`` for accepted-structure
energy and clash statistics.

Usage::

    python scripts/diagnose_tps_mc.py outputs/tps_fes/ubiquitin_boltz2_amaro_sde64_1M
    python scripts/diagnose_tps_mc.py --all-active
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

_ACTIVE_RUNS = (
    ("chignolin", Path("outputs/chignolin_hill_fes/boltz2_amaro_prod_1M")),
    ("ubiquitin", Path("outputs/tps_fes/ubiquitin_boltz2_amaro_sde64_1M")),
    ("1a9u", Path("outputs/mdd_tps_fes/1a9u_pocket_rmsd_explore")),
)


def _classify_legacy(row: dict[str, Any]) -> str:
    if row.get("reject_reason"):
        return str(row["reject_reason"])
    lr = row.get("log_ratio")
    if lr == float("-inf"):
        return "non_reactive"
    if row.get("accepted"):
        return "accept"
    if isinstance(lr, float) and math.isfinite(lr):
        return "metropolis"
    if isinstance(lr, float) and math.isnan(lr):
        return "nan"
    return "unknown"


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return float("nan")
    s = sorted(vals)
    i = int(round((len(s) - 1) * p))
    return float(s[i])


def _summarize_mc(rows: list[dict[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    accepts = sum(1 for r in rows if r.get("accepted"))
    by_reason: dict[str, int] = {}
    by_move_reason: dict[str, dict[str, int]] = {}
    delta_u_rej: list[float] = []
    delta_u_acc: list[float] = []
    clash_rej: list[int] = []
    clash_acc: list[int] = []
    nan_lr = 0
    for r in rows:
        reason = _classify_legacy(r)
        by_reason[reason] = by_reason.get(reason, 0) + 1
        move = str(r.get("move", "?"))
        by_move_reason.setdefault(move, {})
        by_move_reason[move][reason] = by_move_reason[move].get(reason, 0) + 1
        lr = r.get("log_ratio")
        if isinstance(lr, float) and math.isnan(lr):
            nan_lr += 1
        du = r.get("delta_u_kj_mol")
        if isinstance(du, (int, float)) and math.isfinite(du):
            (delta_u_acc if r.get("accepted") else delta_u_rej).append(float(du))
        cc = r.get("clash_count")
        if isinstance(cc, (int, float)):
            (clash_acc if r.get("accepted") else clash_rej).append(int(cc))
    finite_rej = [
        float(r["log_ratio"])
        for r in rows
        if not r.get("accepted") and isinstance(r.get("log_ratio"), float) and math.isfinite(r["log_ratio"])
    ]
    return {
        "n_steps": n,
        "accepts": accepts,
        "accept_rate": accepts / n if n else 0.0,
        "nan_log_ratio": nan_lr,
        "by_reason": dict(sorted(by_reason.items())),
        "by_move_reason": by_move_reason,
        "finite_reject_log_ratio": {
            "n": len(finite_rej),
            "min": min(finite_rej) if finite_rej else None,
            "p50": _pct(finite_rej, 0.5),
            "p90": _pct(finite_rej, 0.9),
        },
        "delta_u_kj_mol": {
            "accepted": {
                "n": len(delta_u_acc),
                "mean": float(np.mean(delta_u_acc)) if delta_u_acc else None,
                "p50": _pct(delta_u_acc, 0.5),
            },
            "rejected_metropolis": {
                "n": len(delta_u_rej),
                "mean": float(np.mean(delta_u_rej)) if delta_u_rej else None,
                "p50": _pct(delta_u_rej, 0.5),
                "frac_delta_u_positive": (
                    sum(1 for x in delta_u_rej if x > 0) / len(delta_u_rej) if delta_u_rej else None
                ),
            },
        },
        "clash_count": {
            "accepted": {
                "n": len(clash_acc),
                "mean": float(np.mean(clash_acc)) if clash_acc else None,
                "p50": _pct([float(x) for x in clash_acc], 0.5),
            },
            "rejected_metropolis": {
                "n": len(clash_rej),
                "mean": float(np.mean(clash_rej)) if clash_rej else None,
                "p50": _pct([float(x) for x in clash_rej], 0.5),
                "frac_clash_gt_4": (
                    sum(1 for x in clash_rej if x > 4) / len(clash_rej) if clash_rej else None
                ),
            },
        },
    }


def _summarize_terminals(run_dir: Path) -> dict[str, Any] | None:
    npz_path = run_dir / "tps_terminal_ensemble.npz"
    if not npz_path.is_file():
        return None
    try:
        data = np.load(npz_path, allow_pickle=True)
    except (OSError, EOFError, ValueError) as exc:
        return {"path": str(npz_path), "error": f"could not read npz: {exc}"}
    out: dict[str, Any] = {"path": str(npz_path), "n_frames": int(data["coords"].shape[0])}
    if "terminal_energies_kj_mol" in data.files:
        e = np.asarray(data["terminal_energies_kj_mol"], dtype=np.float64)
        out["terminal_energies_kj_mol"] = {
            "mean": float(e.mean()),
            "min": float(e.min()),
            "max": float(e.max()),
            "p50": float(np.median(e)),
        }
    try:
        import torch
        from tps_cofolding.backends.boltz.cv_geometric import clash_count

        coords = np.asarray(data["coords"], dtype=np.float32)
        clashes: list[int] = []
        for frame in coords:
            shim = type("_CoordShim", (), {})()
            shim.coordinates = frame
            clashes.append(int(clash_count(shim).reshape(()).item()))
        out["accepted_clash_count"] = {
            "mean": float(np.mean(clashes)),
            "p50": float(np.median(clashes)),
            "max": int(max(clashes)),
            "frac_gt_4": float(np.mean(np.asarray(clashes) > 4)),
        }
    except Exception as exc:  # noqa: BLE001
        out["accepted_clash_count_error"] = str(exc)
    return out


def _print_report(name: str, run_dir: Path) -> None:
    print("=" * 72)
    print(name)
    print(f"dir: {run_dir}")
    mc_path = run_dir / "tps_mc.jsonl"
    if not mc_path.is_file():
        print("  tps_mc.jsonl: MISSING")
        return
    rows = _load_jsonl(mc_path)
    summary = _summarize_mc(rows)
    print(f"  steps: {summary['n_steps']}  accepts: {summary['accepts']} ({100*summary['accept_rate']:.1f}%)")
    print(f"  NaN log_ratio: {summary['nan_log_ratio']}")
    print("  rejection / outcome breakdown:")
    for reason, count in summary["by_reason"].items():
        pct = 100 * count / summary["n_steps"] if summary["n_steps"] else 0
        print(f"    {reason}: {count} ({pct:.1f}%)")
    print("  by move × reason:")
    for move, reasons in sorted(summary["by_move_reason"].items()):
        parts = ", ".join(f"{k}={v}" for k, v in sorted(reasons.items()))
        print(f"    {move}: {parts}")
    fr = summary["finite_reject_log_ratio"]
    if fr["n"]:
        print(
            f"  finite reject log_ratio (Metropolis): n={fr['n']} "
            f"min={fr['min']:.2f} p50={fr['p50']:.2f}"
        )
    du = summary["delta_u_kj_mol"]
    if du["rejected_metropolis"]["n"]:
        r = du["rejected_metropolis"]
        print(
            f"  ΔU on rejected (reactive) proposals: n={r['n']} mean={r['mean']:.1f} kJ/mol "
            f"p50={r['p50']:.1f}  fraction with ΔU>0: {100*(r['frac_delta_u_positive'] or 0):.1f}%"
        )
    if du["accepted"]["n"]:
        a = du["accepted"]
        print(f"  ΔU on accepted proposals: n={a['n']} mean={a['mean']:.1f} p50={a['p50']:.1f} kJ/mol")
    cc = summary["clash_count"]
    if cc["rejected_metropolis"]["n"]:
        r = cc["rejected_metropolis"]
        print(
            f"  clash_count (reactive rejects): mean={r['mean']:.1f} p50={r['p50']:.0f} "
            f"frac>4: {100*(r['frac_clash_gt_4'] or 0):.1f}%"
        )
    if cc["accepted"]["n"]:
        a = cc["accepted"]
        print(f"  clash_count (reactive accepts): mean={a['mean']:.1f} p50={a['p50']:.0f}")
    terminals = _summarize_terminals(run_dir)
    if terminals:
        print("  accepted terminal ensemble:")
        if "error" in terminals:
            print(f"    {terminals['error']}")
        else:
            print(f"    frames: {terminals['n_frames']}")
            if "terminal_energies_kj_mol" in terminals:
                e = terminals["terminal_energies_kj_mol"]
                print(f"    AMARO U (kJ/mol): mean={e['mean']:.1f} p50={e['p50']:.1f} range=[{e['min']:.1f}, {e['max']:.1f}]")
            if "accepted_clash_count" in terminals:
                c = terminals["accepted_clash_count"]
                print(
                    f"    clash_count: mean={c['mean']:.1f} p50={c['p50']:.0f} "
                    f"max={c['max']} frac>4={100*c['frac_gt_4']:.1f}%"
                )
    has_diag = any("reject_reason" in r for r in rows)
    if not has_diag:
        print("  note: log predates reject_reason/delta_u fields; -inf => non_reactive (legacy)")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, nargs="*", help="TPS output directory(s)")
    parser.add_argument(
        "--all-active",
        action="store_true",
        help="Diagnose the three currently active production/exploration runs",
    )
    args = parser.parse_args()
    if args.all_active:
        for name, path in _ACTIVE_RUNS:
            _print_report(name, Path(path))
        return 0
    if not args.run_dir:
        parser.error("provide run_dir(s) or --all-active")
    for run_dir in args.run_dir:
        _print_report(run_dir.name, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

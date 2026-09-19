#!/usr/bin/env python
"""Resume/state helpers for the autonomous ConforNet SHOOT_BATCH campaign."""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any

OOM_RE = re.compile(r"out of memory|cuda oom|CUDA error: out of memory", re.I)


def read_summary_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def campaign_key(target: str, method: str = "") -> str:
    """Stable resume id for one (target, ablation method) cell."""
    method = (method or "composite_metad").strip()
    return f"{target}:{method}"


def completed_targets(summary_csv: Path) -> set[str]:
    """Cells with util_gate_pass=true and a shoot_batch recorded (target:method)."""
    done: set[str] = set()
    for row in read_summary_rows(summary_csv):
        if row.get("util_gate_pass", "").lower() != "true":
            continue
        if not (row.get("shoot_batch") or "").strip():
            continue
        target = row.get("target", "")
        method = (row.get("method") or "composite_metad").strip()
        if target:
            done.add(campaign_key(target, method))
    return done


def load_state(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {"targets": {}}
    return json.loads(path.read_text(encoding="utf-8"))


def save_state(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(state, indent=2) + "\n", encoding="utf-8")


def update_target_state(
    state: dict[str, Any],
    target: str,
    *,
    phase: str,
    shoot_batch: int | None = None,
    result: str | None = None,
    notes: str = "",
) -> dict[str, Any]:
    targets = dict(state.get("targets") or {})
    entry = dict(targets.get(target) or {})
    entry["phase"] = phase
    if shoot_batch is not None:
        entry["shoot_batch"] = shoot_batch
    if result is not None:
        entry["result"] = result
    if notes:
        entry["notes"] = notes
    targets[target] = entry
    state["targets"] = targets
    return state


def known_oom_batches(log_root: Path, target: str, method: str = "") -> set[int]:
    """Batch sizes that already OOM'd in prior *_batch_*.log files."""
    oom: set[int] = set()
    method = (method or "").strip()
    patterns = (
        [f"{target}_{method}_batch_*.log"] if method else [f"{target}_batch_*.log"]
    )
    paths: list[Path] = []
    for pattern in patterns:
        paths.extend(sorted(log_root.glob(pattern)))
    for path in paths:
        text = path.read_text(encoding="utf-8", errors="replace")
        if not OOM_RE.search(text):
            continue
        match = re.search(r"_batch_(\d+)\.log$", path.name)
        if match:
            oom.add(int(match.group(1)))
    return oom


def filter_batches(
    batches: list[int],
    *,
    skip_batches: set[int],
    oom_batches: set[int],
) -> list[int]:
    """Descending ladder with known-OOM and explicit skips removed."""
    out = [b for b in batches if b not in skip_batches and b not in oom_batches]
    return sorted(out, reverse=True)


def _shoot_batch_from_sweep_file(path: Path) -> int | None:
    if not path.is_file():
        return None
    rows = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(rows, list) or not rows:
        return None
    value = rows[0].get("shoot_batch")
    if value is None:
        return None
    return int(value)


def certified_shoot_batch_for_target(
    target: str,
    *,
    report_root: Path,
    summary_csv: Path,
) -> int | None:
    """Largest batch already sized for ``target`` (skip per-method VRAM probes).

    Certification comes from the target-level VRAM sweep artifact or any
    ablation summary row with ``util_gate_pass=true`` for that target.
    """
    from_sweep = _shoot_batch_from_sweep_file(report_root / target / "shoot_batch_sweep.json")
    if from_sweep is not None:
        return from_sweep
    for row in read_summary_rows(summary_csv):
        if row.get("target", "").strip() != target:
            continue
        if row.get("util_gate_pass", "").lower() != "true":
            continue
        raw = (row.get("shoot_batch") or "").strip()
        if raw:
            return int(raw)
    return None


def promote_target_certification(
    report_root: Path,
    target: str,
    shoot_batch: int,
    row: dict[str, Any],
) -> Path:
    """Persist target-level ``shoot_batch_sweep.json`` for later cells and Slurm."""
    out_dir = report_root / target
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = dict(row)
    payload["shoot_batch"] = int(shoot_batch)
    path = out_dir / "shoot_batch_sweep.json"
    path.write_text(json.dumps([payload], indent=2) + "\n", encoding="utf-8")
    return path


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_done = sub.add_parser("completed-targets")
    p_done.add_argument("--summary-csv", type=Path, required=True)

    p_filt = sub.add_parser("filter-batches")
    p_filt.add_argument("--batches", type=int, nargs="+", required=True)
    p_filt.add_argument("--log-root", type=Path, required=True)
    p_filt.add_argument("--target", required=True)
    p_filt.add_argument("--method", default="")
    p_filt.add_argument("--skip", type=int, nargs="*", default=[])

    p_cert = sub.add_parser("certified-batch")
    p_cert.add_argument("--target", required=True)
    p_cert.add_argument("--report-root", type=Path, required=True)
    p_cert.add_argument("--summary-csv", type=Path, required=True)

    p_upd = sub.add_parser("update-state")
    p_upd.add_argument("--state", type=Path, required=True)
    p_upd.add_argument("--target", required=True)
    p_upd.add_argument("--phase", required=True)
    p_upd.add_argument("--shoot-batch", type=int, default=None)
    p_upd.add_argument("--result", default=None)
    p_upd.add_argument("--notes", default="")

    args = parser.parse_args(argv)
    if args.cmd == "completed-targets":
        for name in sorted(completed_targets(args.summary_csv)):
            print(name)
        return 0
    if args.cmd == "filter-batches":
        batches = filter_batches(
            args.batches,
            skip_batches=set(args.skip),
            oom_batches=known_oom_batches(args.log_root, args.target, args.method),
        )
        print(" ".join(str(b) for b in batches))
        return 0
    if args.cmd == "certified-batch":
        batch = certified_shoot_batch_for_target(
            args.target,
            report_root=args.report_root,
            summary_csv=args.summary_csv,
        )
        if batch is not None:
            print(batch)
        return 0
    if args.cmd == "update-state":
        state = load_state(args.state)
        update_target_state(
            state,
            args.target,
            phase=args.phase,
            shoot_batch=args.shoot_batch,
            result=args.result,
            notes=args.notes,
        )
        save_state(args.state, state)
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

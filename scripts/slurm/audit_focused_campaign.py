#!/usr/bin/env python3
"""Audit focused-paper campaign cells and optionally reset stale metadata."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
from collections import Counter
from pathlib import Path

MODELS = ("boltz2", "of3p", "protenix", "decaf", "confornet_phi")
TARGETS = ("chignolin", "cryptic", "1qy1", "1a9u", "slc39")
SAMPLERS = ("iid", "opes", "opes_pt")


def _slurm_jobs(user: str) -> dict[str, str]:
    try:
        out = subprocess.check_output(
            ["squeue", "-u", user, "-h", "-o", "%j %T"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}
    jobs: dict[str, str] = {}
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("fp_"):
            jobs[parts[0]] = parts[1]
    return jobs


def _latest_ckpt_step(cell_dir: Path) -> int | None:
    latest = cell_dir / "checkpoints" / "LATEST"
    if not latest.is_file():
        return None
    text = latest.read_text(encoding="utf-8").strip()
    m = re.search(r"step_0*([0-9]+)", text)
    if not m:
        return None
    return int(m.group(1))


def _latest_ess_n(cell_dir: Path) -> float | None:
    dumps = sorted(
        cell_dir.glob("checkpoints/**/replica0_cv_dump.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for dump in dumps[:3]:
        try:
            payload = json.loads(dump.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        for key in ("post_transient_ess_over_n", "ess_over_n"):
            val = payload.get(key)
            if val is not None:
                return float(val)
    return None


def _cell_done(cell_dir: Path, target_rounds: int) -> bool:
    meta_path = cell_dir / "cell_meta.json"
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if meta.get("status") == "done":
            return True
    step = _latest_ckpt_step(cell_dir)
    return step is not None and step >= target_rounds


def _job_name(model: str, target: str, sampler: str) -> str:
    return f"fp_{model}_{target}_{sampler}"


def audit_cells(
    out_root: Path,
    *,
    user: str,
    target_rounds: int,
    reset_stale: bool,
) -> list[dict[str, object]]:
    jobs = _slurm_jobs(user)
    rows: list[dict[str, object]] = []
    for model in MODELS:
        for target in TARGETS:
            for sampler in SAMPLERS:
                cell_dir = out_root / model / target / sampler
                cell = f"{model}/{target}/{sampler}"
                jname = _job_name(model, target, sampler)
                meta_path = cell_dir / "cell_meta.json"
                meta = (
                    json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta_path.is_file()
                    else {}
                )
                slurm_state = jobs.get(jname)
                ckpt_step = _latest_ckpt_step(cell_dir)
                ess_n = _latest_ess_n(cell_dir)
                done = _cell_done(cell_dir, target_rounds)
                if done:
                    state = "done"
                elif slurm_state in {"RUNNING", "PENDING", "CONFIGURING", "COMPLETING"}:
                    state = f"slurm_{slurm_state.lower()}"
                elif meta.get("status") == "running" and ckpt_step is not None:
                    state = "healthy_running"
                elif meta.get("status") == "running" and slurm_state is None:
                    state = "stale_running"
                    if reset_stale and meta_path.is_file():
                        meta["status"] = "failed"
                        meta["stale_reset"] = True
                        meta_path.write_text(
                            json.dumps(meta, indent=2) + "\n",
                            encoding="utf-8",
                        )
                elif meta.get("status") == "failed":
                    state = "failed"
                else:
                    state = "needs_submit"
                rows.append(
                    {
                        "cell": cell,
                        "state": state,
                        "ckpt_step": ckpt_step,
                        "ess_over_n": ess_n,
                        "slurm": slurm_state,
                        "needs_submit": state in {
                            "needs_submit",
                            "failed",
                            "stale_running",
                        },
                    }
                )
    return rows


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path("outputs/focused_paper"),
    )
    p.add_argument("--user", default=None)
    p.add_argument("--n-rounds", type=int, default=500_000)
    p.add_argument(
        "--reset-stale",
        action="store_true",
        help="Mark stale running cells (no SLURM job, no checkpoint) as failed",
    )
    args = p.parse_args(argv)
    user = args.user or subprocess.check_output(["whoami"], text=True).strip()
    rows = audit_cells(
        args.out_root,
        user=user,
        target_rounds=int(args.n_rounds),
        reset_stale=bool(args.reset_stale),
    )
    counts = Counter(str(r["state"]) for r in rows)
    print("=== focused campaign audit ===")
    for key, val in sorted(counts.items()):
        print(f"  {key}: {val}")
    print("\n=== submit needed ===")
    for row in rows:
        if row["needs_submit"]:
            ess = row["ess_over_n"]
            ess_s = f"{ess:.4f}" if isinstance(ess, float) else "n/a"
            print(
                f"{row['cell']:40s} {row['state']:16s} "
                f"ckpt={row['ckpt_step']} ess/n={ess_s}"
            )
    print("\n=== running ESS/n (sample) ===")
    for row in rows:
        if str(row["state"]).startswith(("slurm_running", "healthy_running")):
            ess = row["ess_over_n"]
            if isinstance(ess, float):
                print(
                    f"{row['cell']:40s} step={row['ckpt_step']} ess/n={ess:.4f}"
                )
    need = sum(1 for r in rows if r["needs_submit"])
    return 0 if need == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""One-shot focused-paper campaign monitor for agent loop ticks."""

from __future__ import annotations

import json
import re
import subprocess
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs" / "focused_paper"
LOG_DIR = ROOT / "logs" / "slurm"
MODELS = ("boltz2", "of3p", "protenix", "decaf", "confornet_phi")
TARGETS = ("chignolin", "cryptic", "1qy1", "1a9u", "slc39")
SAMPLERS = ("iid", "opes", "opes_pt")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")


def _slurm_jobs(user: str) -> dict[str, tuple[str, str]]:
    try:
        out = subprocess.check_output(
            ["squeue", "-u", user, "-h", "-o", "%j %T %M"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return {}
    jobs: dict[str, tuple[str, str]] = {}
    for line in out.strip().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].startswith("fp_"):
            jobs[parts[0]] = (parts[1], parts[2] if len(parts) > 2 else "?")
    return jobs


def _ckpt_step(cell_dir: Path) -> int | None:
    latest = cell_dir / "checkpoints" / "LATEST"
    if not latest.is_file():
        return None
    m = re.search(r"step_0*([0-9]+)", latest.read_text(encoding="utf-8").strip())
    return int(m.group(1)) if m else None


def _latest_ess(cell_dir: Path) -> tuple[int | None, float | None]:
    dumps = sorted(
        cell_dir.glob("checkpoints/**/replica0_cv_dump.json"),
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )
    for dump in dumps[:2]:
        try:
            j = json.loads(dump.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            continue
        step_m = re.search(r"step_0*([0-9]+)", str(dump))
        step = int(step_m.group(1)) if step_m else None
        ess = j.get("post_transient_ess_over_n", j.get("ess_over_n"))
        if ess is not None:
            return step, float(ess)
    return None, None


def _recent_failures(since_job: int = 14820000) -> list[str]:
    try:
        out = subprocess.check_output(
            [
                "sacct",
                "-u",
                subprocess.check_output(["whoami"], text=True).strip(),
                "--starttime=today",
                "--format=JobID,JobName%32,State,ExitCode,Elapsed",
                "-n",
            ],
            text=True,
            stderr=subprocess.DEVNULL,
        )
    except (subprocess.CalledProcessError, FileNotFoundError):
        return []
    fails = []
    for line in out.strip().splitlines():
        if ".batch" in line or ".extern" in line:
            continue
        parts = line.split()
        if len(parts) < 4:
            continue
        jid = parts[0]
        if not jid.isdigit() or int(jid) < since_job:
            continue
        if parts[2] == "FAILED":
            fails.append(line.strip())
    return fails[-10:]


def _tail_mc_round(job_ids: list[str], n: int = 1) -> dict[str, str]:
    hints: dict[str, str] = {}
    for jid in job_ids:
        err_files = sorted(LOG_DIR.glob(f"fp_{jid}_*.err"), reverse=True)
        if not err_files:
            continue
        lines = [
            ln.strip()
            for ln in err_files[0].read_text(encoding="utf-8", errors="replace").splitlines()
            if "OneOPES MC round" in ln or "iid baseline complete" in ln or "Traceback" in ln
        ]
        if lines:
            hints[jid] = lines[-1][:140]
    return hints


def main() -> int:
    user = subprocess.check_output(["whoami"], text=True).strip()
    jobs = _slurm_jobs(user)
    slurm_counts = Counter(st for st, _ in jobs.values())

    done = 0
    failed_meta = 0
    running_cells: list[tuple[str, int | None, float | None]] = []
    for model in MODELS:
        for target in TARGETS:
            for sampler in SAMPLERS:
                cell_dir = OUT / model / target / sampler
                cell = f"{model}/{target}/{sampler}"
                meta_path = cell_dir / "cell_meta.json"
                meta = (
                    json.loads(meta_path.read_text(encoding="utf-8"))
                    if meta_path.is_file()
                    else {}
                )
                if meta.get("status") == "done" or (cell_dir / "terminal_ensemble.npz").is_file():
                    done += 1
                elif meta.get("status") == "failed":
                    failed_meta += 1
                jname = f"fp_{model}_{target}_{sampler}"
                if jobs.get(jname, ("", ""))[0] == "RUNNING":
                    step, ess = _latest_ess(cell_dir)
                    if step is None:
                        step = _ckpt_step(cell_dir)
                    running_cells.append((cell, step, ess))

    running_ids = [jid for jid, (st, _) in jobs.items() if st == "RUNNING" and jid.startswith("fp_")]
    # map back to numeric job ids from squeue - need job id not name
    try:
        sq = subprocess.check_output(
            ["squeue", "-u", user, "-h", "-o", "%i %j %T"],
            text=True,
            stderr=subprocess.DEVNULL,
        )
        run_jids = [ln.split()[0] for ln in sq.splitlines() if len(ln.split()) >= 3 and ln.split()[2] == "RUNNING" and ln.split()[1].startswith("fp_")]
    except subprocess.CalledProcessError:
        run_jids = []

    mc_hints = _tail_mc_round(run_jids[:8])
    new_fails = _recent_failures()

    report = {
        "timestamp": _now(),
        "done": done,
        "slurm": dict(slurm_counts),
        "failed_meta": failed_meta,
        "needs_submit": 75 - done - sum(slurm_counts.values()),
        "running_ess": [
            {"cell": c, "step": s, "ess_n": e} for c, s, e in sorted(running_cells)
        ],
        "recent_failures": new_fails,
        "mc_hints": mc_hints,
    }

    out_path = OUT / "monitor_latest.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"=== FOCUSED CAMPAIGN MONITOR @ {report['timestamp']} ===")
    print(f"done={done}/75  slurm={dict(slurm_counts)}  failed_meta={failed_meta}")
    if new_fails:
        print("\n--- NEW FAILURES (post-resubmit) ---")
        for f in new_fails:
            print(f"  {f}")
    else:
        print("recent_failures: none since job 14820000")
    print("\n--- RUNNING cells (ESS/n) ---")
    for c, s, e in sorted(running_cells):
        en = f"{e:.4f}" if e is not None else "n/a"
        print(f"  {c:40s} step={s} ess/n={en}")
    if mc_hints:
        print("\n--- MC progress (sample logs) ---")
        for jid, hint in sorted(mc_hints.items()):
            print(f"  {jid}: {hint}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

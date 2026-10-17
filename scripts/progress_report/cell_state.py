"""Round reached and sampler of every cell of every run set (read-only on the run roots)."""
from __future__ import annotations

import json
import re
import time
from pathlib import Path
from typing import Any

from scripts.progress_report.common import (
    METHODS,
    RNP_CELLS,
    RNP_METHOD,
    RUNNING_MAX_AGE_MIN,
    TARGETS,
    RunSet,
    sampler_info,
    set_started,
)

#: A cell that stopped before round 25 counts as "stopped early" this long; after that it is just stopped.
EARLY_MAX_AGE_MIN = 12 * 60
#: A cell that reached this many rounds (the stored round or its newest checkpoint) counts as done, whatever its launch ``n_rounds``.
DONE_ROUNDS = 5000


def _array_index(target: str, method: str) -> int:
    """Index of a cell in the ablation launcher array (``scripts/ablation_matrix.decode_cell``); -1 for a target
    of a separate study block (e.g. the EF-Tu switch study), whose cells run as named jobs, not array tasks."""
    if target not in TARGETS:
        return -1
    return TARGETS.index(target) * len(METHODS) + METHODS.index(method)


def _step_of(name: str) -> int | None:
    try:
        return int(name.split("_")[1].split("-")[0])
    except (IndexError, ValueError):
        return None


def read_samplers(ckpt_dir: Path) -> dict[str, Any] | None:
    """Sampler of a cell from its checkpoint manifests: the newest one, plus every distinct one seen.

    ``compatibility.kernel_integrator`` (and ``compatibility.sampler_params`` when present) of each
    ``checkpoints/step_*/manifest.json``. Returns None when no manifest can be read.
    """
    found: list[tuple[int, float, dict[str, Any]]] = []
    for man in ckpt_dir.glob("step_*/manifest.json"):
        step = _step_of(man.parent.name)
        try:
            comp = json.loads(man.read_text(encoding="utf-8")).get("compatibility") or {}
            mtime = man.stat().st_mtime
        except (OSError, ValueError, AttributeError):
            continue
        info = sampler_info(comp.get("kernel_integrator"), comp.get("sampler_params"))
        found.append((-1 if step is None else step, mtime, info))
    if not found:
        return None
    found.sort(key=lambda t: (t[0], t[1]))
    newest = dict(found[-1][2])
    distinct = list(dict.fromkeys(f[2]["label"] for f in found))
    if len(distinct) > 1:
        newest["mixed"] = distinct
    return newest


def classify(rec: dict[str, Any], frozen: bool) -> str:
    """One of none, done, archived, running, early, stopped (the page colours its pills by it); set_state adds queue and requeue."""
    if not rec.get("exists"):
        return "none"
    if rec.get("status") == "done":
        return "done"
    if frozen:
        return "archived"
    if max(rec.get("round") or 0, rec.get("checkpoint_round") or 0) >= DONE_ROUNDS:
        return "done"
    age = rec.get("age_min")
    if age is not None and age <= RUNNING_MAX_AGE_MIN:
        return "running"
    # A job that died young is worth a look; one dead for longer is superseded.
    if (rec.get("round") or 0) < 25 and (age is None or age <= EARLY_MAX_AGE_MIN):
        return "early"
    return "stopped"


#: ``{output directory relative to the repo root: epoch seconds}`` of cells stopped on purpose. File age alone calls a cell
#: that wrote a minute before it was stopped "running" for RUNNING_MAX_AGE_MIN; a cell listed here stays "stopped" until
#: it writes again (a restart), so the entry clears itself.
MANUAL_STOPS = Path("logs/local/slurm_monitor/manual_stops.json")


def _manual_stops(repo_root: Path) -> dict[str, float]:
    try:
        return {str(repo_root / k): float(v) for k, v in json.loads((repo_root / MANUAL_STOPS).read_text()).items()}
    except (OSError, ValueError):
        return {}


def _pending_array_tasks(job_name: str) -> set[int]:
    """Array indices of ``job_name`` tasks that are pending in Slurm (empty when squeue is unavailable)."""
    import os
    import subprocess

    try:
        out = subprocess.run(
            ["squeue", "-h", "-r", "-u", os.environ.get("USER", ""), "-n", job_name, "-t", "PENDING", "-o", "%K"],
            capture_output=True, text=True, timeout=20, check=False,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return set()
    pending: set[int] = set()
    for tok in out.split():
        try:
            pending.add(int(tok))
        except ValueError:
            continue
    return pending


def _log_heartbeat(log: Path, now: float) -> dict[str, Any]:
    """Round and age of a cell that writes no occupancy.json, from the newest ``round N done`` line of its log."""
    try:
        with log.open("rb") as fh:
            fh.seek(0, 2)
            fh.seek(max(0, fh.tell() - 200_000))
            text = fh.read().decode("utf-8", "replace")
        rounds = re.findall(r"round (\d+) done", text)
        return {"round": int(rounds[-1]) if rounds else None, "age_min": round((now - log.stat().st_mtime) / 60)}
    except OSError:
        return {}


def cell_record(cell: Path, now: float, heartbeat_log: Path | None = None) -> dict[str, Any]:
    rec: dict[str, Any] = {"exists": cell.is_dir()}
    if not rec["exists"]:
        return rec
    occ = cell / "occupancy.json"
    if not occ.is_file() and heartbeat_log is not None:
        rec.update(_log_heartbeat(heartbeat_log, now))
    if occ.is_file():
        try:
            d = json.loads(occ.read_text())
        except (OSError, ValueError):
            d = {}
        rec.update(
            round=d.get("completed_round"),
            frozen=d.get("frozen"),
            update_until=d.get("update_until"),
            r0_occupancy=d.get("r0_occupancy"),
            age_min=round((now - occ.stat().st_mtime) / 60),
        )
    ck = cell / "checkpoints"
    if ck.is_dir():
        steps = [s for s in (_step_of(p.name) for p in ck.iterdir() if p.name.startswith("step_")) if s is not None]
        rec["checkpoint_round"] = max(steps) if steps else None
        sampler = read_samplers(ck)
        if sampler is not None:
            rec["sampler"] = sampler
    meta = cell / "cell_meta.json"
    if meta.is_file():
        try:
            rec["status"] = json.loads(meta.read_text()).get("status")
        except (OSError, ValueError):
            pass
    return rec


def _best(records: list[dict[str, Any]]) -> dict[str, Any]:
    """Of the same cell in several roots (a set may span archives), the one that got furthest."""
    live = [r for r in records if r.get("exists")]
    if not live:
        return {"exists": False}
    return max(live, key=lambda r: (r.get("round") or -1, r.get("checkpoint_round") or -1))


_NAMES_CACHE: dict[str, tuple[float, set[str]]] = {}


def _job_names(state: str) -> set[str]:
    """Names of the user's Slurm jobs in ``state`` (empty when squeue is unavailable).

    One squeue per minute serves every run set of a build, and a failed call is retried: a single timeout under load
    used to leave a later run set with no queued cells.
    """
    import os
    import subprocess

    hit = _NAMES_CACHE.get(state)
    if hit is not None and time.time() - hit[0] < 60:
        return set(hit[1])
    for _ in range(3):
        try:
            res = subprocess.run(
                ["squeue", "-h", "-u", os.environ.get("USER", ""), "-t", state, "-o", "%j"],
                capture_output=True, text=True, timeout=30, check=False,
            )
        except (OSError, subprocess.SubprocessError):
            continue
        if res.returncode == 0:
            names = {line.strip() for line in res.stdout.splitlines() if line.strip()}
            _NAMES_CACHE[state] = (time.time(), names)
            return set(names)
    return set()


def _pending_job_names() -> set[str]:
    return _job_names("PENDING")


def _running_job_names() -> set[str]:
    """A cell whose job runs but has not written yet (model loading, first round) is running, not stopped early."""
    return _job_names("RUNNING")


def _lambda_alive_outputs(repo_root: Path) -> set[str]:
    """Output directories of cells alive on Lambda (lambda/running.json, written by scripts/lambda/fleet_status.py)."""
    import json

    try:
        run = json.loads((repo_root / "lambda" / "running.json").read_text())
        man = {c["id"]: c["output"] for c in json.loads((repo_root / "lambda" / "manifest.json").read_text())["cells"]}
    except (OSError, ValueError, KeyError):
        return set()
    return {man[c["id"]] for c in run.get("cells", []) if c.get("alive") and c["id"] in man}


def set_state(repo_root: Path, rs: RunSet, now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    out: dict[str, Any] = {"started": set_started(repo_root, rs), "cells": {}, "rnp": {}}
    lambda_alive = _lambda_alive_outputs(repo_root)
    manual_stops = _manual_stops(repo_root)
    pending = _pending_array_tasks(rs.job_name) if rs.job_name else set()
    # An overridden cell may be launched by another array (say the nofreeze rerun's); its pending tasks count for it.
    pending_by_job = {jn: _pending_array_tasks(jn) for jn in {o["job_name"] for o in rs.cell_overrides.values() if o["job_name"]}}
    names = _pending_job_names() if (rs.cell_job_pattern or rs.rnp_job_pattern) else set()
    running_names = _running_job_names() if (rs.cell_job_pattern or rs.rnp_job_pattern) else set()
    for t in rs.targets or TARGETS:
        for m in METHODS:
            recs = []
            cell_dirs = rs.cell_dirs(repo_root, t, m)
            for cdir, root in cell_dirs:
                hb = rs.log_heartbeats.get(f"{t}/{m}")
                r = cell_record(cdir, now, (repo_root / hb) if hb else None)
                if r.get("exists"):
                    r["root"] = root
                recs.append(r)
            best = _best(recs)
            over = rs.cell_overrides.get(f"{t}/{m}")
            if over:
                best["override"] = over["dir"]
            best["state"] = classify(best, rs.frozen)
            if best["state"] == "running" and best.get("age_min") is not None and best.get("root"):
                stopped_at = manual_stops.get(str(repo_root / best["root"] / t / m))
                if stopped_at is not None and now - best["age_min"] * 60 <= stopped_at + 120:
                    best["state"] = "stopped"
            waiting = _array_index(t, m) in (pending_by_job[over["job_name"]] if over and over["job_name"] else pending) or (
                rs.cell_job_pattern is not None
                and rs.cell_job_pattern.format(target=t, method=m) in names
            )
            if waiting and (repo_root / "lambda" / "offloaded.txt").is_file():
                # A cell running on Lambda is not waiting for Slurm: its Torch job is cancelled or exits at once.
                off = set((repo_root / "lambda" / "offloaded.txt").read_text().split())
                if any(str(cdir) in off for cdir, _root in cell_dirs):
                    waiting = False
            if best["state"] in ("none", "stopped", "early") and waiting:
                # A cell that ran and has a job pending is requeued; one that never ran is queued.
                best["state"] = "requeue" if best.get("exists") else "queue"
            if (
                best["state"] in ("none", "stopped", "early")
                and rs.cell_job_pattern is not None
                and rs.cell_job_pattern.format(target=t, method=m) in running_names
            ):
                best["state"] = "running"; best["exists"] = True
            if any(str(cdir) in lambda_alive for cdir, _root in cell_dirs):
                # Some cells (single-ladder OPES) never write occupancy.json, so file age cannot show they run.
                best["state"] = "running"; best["exists"] = True
            out["cells"][f"{t}/{m}"] = best
    if rs.rnp_root:
        for name in RNP_CELLS:
            r = cell_record(repo_root / rs.rnp_root / name / RNP_METHOD, now)
            if r.get("exists"):
                r["root"] = rs.rnp_root
            r["state"] = classify(r, rs.frozen)
            if (
                r["state"] in ("none", "stopped", "early")
                and rs.rnp_job_pattern is not None
                and rs.rnp_job_pattern.format(name=name) in names
            ):
                r["state"] = "requeue" if r.get("exists") else "queue"
            if r["state"] in ("none", "stopped", "early") and rs.rnp_job_pattern is not None and rs.rnp_job_pattern.format(name=name) in running_names:
                r["state"] = "running"; r["exists"] = True
            out["rnp"][name] = r
    return out


def collect(repo_root: Path, run_sets: list[RunSet], now: float | None = None) -> dict[str, Any]:
    now = time.time() if now is None else now
    return {
        "generated": time.strftime("%Y-%m-%d %H:%M %Z", time.localtime(now)),
        "sets": {rs.key: set_state(repo_root, rs, now) for rs in run_sets},
    }


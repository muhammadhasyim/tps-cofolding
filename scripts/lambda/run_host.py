#!/usr/bin/env python3
"""Start, inspect or stop this host's share of lambda/plan.json (run ON the Lambda instance).

    run_host.py start  <host_label> [--smoke]   one detached process per GPU
    run_host.py status <host_label>
    run_host.py stop   <host_label>              USR1 -> checkpoint, then exit

--smoke runs the first cell for 2 rounds into outputs/lambda_smoke/ to prove the environment
works before the real cells launch.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RUN_DIR = ROOT / "lambda" / "run"


def load(label: str):
    plan = json.loads(Path(os.environ.get("LAMBDA_PLAN", ROOT / "lambda" / "plan.json")).read_text())
    cells = {c["id"]: c for c in json.loads((ROOT / "lambda" / "manifest.json").read_text())["cells"]}
    host = next(h for h in plan["hosts"] if h["label"] == label)
    return [(a["gpu"], cells[a["id"]]) for a in host["cells"]]


def cuda_header_dir() -> str | None:
    # The pixi envs ship no cuda.h and the Lambda image may not either; PyTorch wheels carry one.
    for env in ("default", "of3p"):
        for p in (ROOT.parent.parent.parent / ".pixi/envs" / env).glob("lib/python*/site-packages/nvidia/cuda_runtime/include/cuda.h"):
            return str(p.parent)
    return None


def start(label: str, smoke: bool) -> None:
    # An unfinished bootstrap once let a cell start with a freshly built, wrong environment and local outputs.
    if not (ROOT / ".pixi" / "envs").is_symlink():
        raise SystemExit("REFUSING TO START: .pixi/envs is not a link to the shared environments; the bootstrap did not finish (look for 'bootstrap ok').")
    for _, cell in load(label):
        root = Path(cell["output"]).parents[1]
        if not smoke and not root.is_symlink():
            raise SystemExit(f"REFUSING TO START: {root} is not linked to the shared filesystem; the bootstrap did not finish.")
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    assigned = load(label)[:1] if smoke else load(label)
    for gpu, cell in assigned:
        pidfile = RUN_DIR / f"{cell['id'].replace('/', '__')}.pid"
        if pidfile.exists() and Path(f"/proc/{pidfile.read_text().strip()}").exists():
            print(f"skip {cell['id']}: already running"); continue
        env = {**os.environ, **cell["env"], "CUDA_VISIBLE_DEVICES": str(gpu), "SLURM_JOB_ID": f"lambda-{gpu}"}
        env["PATH"] = "/scratch/mh7373/.pixi/bin:" + env["PATH"]
        env.pop("SLURM_ARRAY_TASK_ID", None)
        if hdr := cuda_header_dir():
            env.setdefault("CUDA_HEADER_DIR", hdr)
        for k in [k for k in env if k.startswith(("PMIX_", "PMI_"))]:
            env.pop(k)
        if smoke:
            env.update(N_ROUNDS="2", OUTPUT=str(ROOT / "outputs" / "lambda_smoke" / cell["id"]), RESUME="never")
        log = ROOT / "logs" / "lambda" / (cell["id"].replace("/", "__") + ("_smoke" if smoke else "") + ".log")
        log.parent.mkdir(parents=True, exist_ok=True)
        with open(log, "ab") as fh:
            p = subprocess.Popen(["bash", cell["script"]], env=env, stdout=fh, stderr=subprocess.STDOUT,
                                 start_new_session=True, cwd=env.get("RUN_ROOT", str(ROOT)))
        pidfile.write_text(str(p.pid))
        print(f"gpu{gpu} pid={p.pid} {cell['id']} -> {log}")


def preflight(label: str) -> None:
    """Run one cell per target for 2 rounds, one after another, and report what each needs.

    Missing-file errors surface before any GPU memory is used, so this finds absent inputs
    (MSAs, caches, checkpoints) on a cheap GPU. CUDA OOM is reported separately: on a small card it
    only means the cell needs a bigger one.
    """
    seen: dict[str, tuple[int, dict]] = {}
    skip = set(filter(None, os.environ.get("PREFLIGHT_SKIP", "").split(",")))
    for gpu, cell in load(label):
        if cell["target"] in skip:
            continue
        pref = "composite_metad" in cell["id"]
        if cell["target"] not in seen or (pref and "composite_metad" not in seen[cell["target"]][1]["id"]):
            seen[cell["target"]] = (gpu, cell)
    rows = []
    for target, (gpu, cell) in seen.items():
        out = ROOT / "outputs" / "lambda_smoke" / cell["id"]
        log = ROOT / "logs" / "lambda" / (cell["id"].replace("/", "__") + "_preflight.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        env = {**os.environ, **cell["env"], "CUDA_VISIBLE_DEVICES": str(gpu), "SLURM_JOB_ID": f"preflight-{gpu}",
               "N_ROUNDS": "2", "OUTPUT": str(out), "RESUME": "never"}
        env["PATH"] = "/scratch/mh7373/.pixi/bin:" + env["PATH"]
        env.pop("SLURM_ARRAY_TASK_ID", None)
        if hdr := cuda_header_dir():
            env.setdefault("CUDA_HEADER_DIR", hdr)
        for k in [k for k in env if k.startswith(("PMIX_", "PMI_"))]:
            env.pop(k)
        t0 = time.time()
        # Stop as soon as the cell reaches path seeding: by then every input file has been read and the
        # kernel is built, and seeding 148 paths is the slow part (~13 min on a 24 GB A10).
        stop_at = os.environ.get("PREFLIGHT_STOP_AT", "OneOPES: seeding")
        with open(log, "wb") as fh:
            proc = subprocess.Popen(["bash", cell["script"]], env=env, stdout=fh, stderr=subprocess.STDOUT,
                                    cwd=env.get("RUN_ROOT", str(ROOT)), start_new_session=True)
            reached = False
            while proc.poll() is None and time.time() - t0 < 1200:
                time.sleep(3)
                if stop_at and stop_at in log.read_text(errors="replace"):
                    reached = True
                    break
            if proc.poll() is None:
                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
            rc = 0 if reached else (proc.wait() if proc.poll() is not None else -1)
        text = log.read_text(errors="replace")
        lines = [l for l in text.splitlines() if l.strip()]
        why = "reached seeding" if reached else ("ok" if rc == 0 else ("CUDA OOM" if "out of memory" in text else (lines[-1][:160] if lines else "no output")))
        rows.append((target, cell["id"], rc, why, time.time() - t0))
        print(f"{'OK  ' if rc == 0 else 'FAIL'} {target:18s} {cell['id']:55s} {time.time() - t0:5.0f}s  {why}", flush=True)
    print(f"preflight: {sum(r[2] == 0 for r in rows)}/{len(rows)} ok")


def descendants(root: int) -> list[int]:
    """root and every process below it, found from /proc (the cell's python is not in the bash script's process group)."""
    children: dict[int, list[int]] = {}
    for d in Path("/proc").iterdir():
        if d.name.isdigit():
            try:
                ppid = int((d / "stat").read_text().rsplit(")", 1)[1].split()[1])
            except (OSError, ValueError, IndexError):
                continue
            children.setdefault(ppid, []).append(int(d.name))
    out, todo = [], [root]
    while todo:
        pid = todo.pop()
        out.append(pid)
        todo += children.get(pid, [])
    return out


def stop_now(label: str) -> None:
    """End every live cell of this host at once: TERM all its processes, then KILL what is left."""
    for cell, pid, alive in pids(label):
        if not alive:
            continue
        tree = descendants(pid)
        for p in tree:
            try:
                os.kill(p, signal.SIGTERM)
            except OSError:
                pass
        time.sleep(8)
        left = [p for p in tree if Path(f"/proc/{p}").exists()]
        for p in left:
            try:
                os.kill(p, signal.SIGKILL)
            except OSError:
                pass
        time.sleep(2)
        still = [p for p in tree if Path(f"/proc/{p}").exists()]
        print(f"{cell['id']}: {len(tree)} processes ended" + (f", STILL ALIVE: {still}" if still else ""))


def pids(label: str):
    for _, cell in load(label):
        pf = RUN_DIR / f"{cell['id'].replace('/', '__')}.pid"
        if pf.exists():
            pid = int(pf.read_text())
            yield cell, pid, Path(f"/proc/{pid}").exists()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["start", "status", "stop", "preflight"])
    ap.add_argument("label")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--now", action="store_true", help="stop: kill the cell's whole process tree instead of asking it to checkpoint")
    a = ap.parse_args()
    if a.action == "preflight":
        preflight(a.label)
    elif a.action == "start":
        start(a.label, a.smoke)
    elif a.action == "status":
        for cell, pid, alive in pids(a.label):
            ck = Path(cell["output"]) / "checkpoints" / "LATEST"
            print(f"{'UP  ' if alive else 'DOWN'} {pid:>7} {cell['id']:60s} {ck.read_text().strip() if ck.exists() else '-'}")
    elif a.now:
        stop_now(a.label)
    else:
        for cell, pid, alive in pids(a.label):
            if alive:
                os.killpg(os.getpgid(pid), signal.SIGUSR1); print(f"USR1 -> {cell['id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

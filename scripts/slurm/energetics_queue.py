"""Serial queue for the energetics stages (scripts.progress_report.energetics_ensemble) inside one GPU job or wrap.

Runs ``--stage`` on each ``target:method`` cell in order as soon as its ``selection.json`` exists (the selections of
the OPES cells are drawn on the side), waits up to ``--wait-minutes`` for a missing one, and returns when every cell
has been run or the wait ran out. Every stage is resumable, so a rerun picks up where a killed job stopped.

    python -m scripts.slurm.energetics_queue --stage amaro --python <python> --cells kinase:composite_metad ...
"""
from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs/analysis/energetics_freeze_20261020"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["amaro", "amber"], required=True)
    ap.add_argument("--python", required=True)
    ap.add_argument("--cells", nargs="+", required=True)
    ap.add_argument("--wait-minutes", type=float, default=240.0)
    ap.add_argument("--extra", nargs=argparse.REMAINDER, default=[], help="arguments passed to the stage after --extra")
    a = ap.parse_args()
    pending, waited = list(a.cells), 0.0
    env = dict(os.environ, PYTHONPATH=f"{ROOT}/src:{ROOT}")
    while pending:
        ready = [c for c in pending if (OUT / c.split(":")[0] / c.split(":")[1] / "selection.json").is_file()]
        if not ready:
            if waited >= a.wait_minutes * 60:
                print(f"no selection after {a.wait_minutes:.0f} min for: {pending}", flush=True)
                return
            time.sleep(60)
            waited += 60
            continue
        waited = 0.0
        c = ready[0]
        pending.remove(c)
        print(time.strftime("%H:%M:%S"), a.stage, c, flush=True)
        subprocess.run([a.python, "-P", "-m", "scripts.progress_report.energetics_ensemble", a.stage, "--cells", c,
                        *a.extra], cwd=ROOT, env=env, check=False)
    print("queue done", flush=True)


if __name__ == "__main__":
    main()

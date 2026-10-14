#!/usr/bin/env python3
"""Ask every Lambda host what its cells are doing; write lambda/running.json (run on Torch).

    python scripts/lambda/fleet_status.py           # reads lambda/hosts.json
The progress page reads running.json (host labels only; IPs stay in hosts.json).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
KEY = os.environ.get("LAMBDA_KEY", str(Path.home() / ".ssh" / "id_ed25519_lambda"))
REMOTE = r'''
import json, os, subprocess
from pathlib import Path
wt = Path("/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2")
cells = {c["id"]: c for c in json.loads((wt / "lambda/manifest.json").read_text())["cells"]}
smi = subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total,utilization.gpu", "--format=csv,noheader,nounits"],
                     capture_output=True, text=True).stdout.strip().splitlines()
gpus = {int(l.split(",")[0]): [x.strip() for x in l.split(",")[1:]] for l in smi}
out = []
for pf in sorted((wt / "lambda/run").glob("*.pid")) if (wt / "lambda/run").is_dir() else []:
    cid = pf.stem.replace("__", "/")
    if cid not in cells:
        continue
    alive = Path(f"/proc/{pf.read_text().strip()}").exists()
    ck = Path(cells[cid]["output"]) / "checkpoints" / "LATEST"
    step = None
    if ck.exists():
        try: step = int(ck.read_text().strip().split("-")[0].replace("step_", ""))
        except ValueError: pass
    occ = Path(cells[cid]["output"]) / "occupancy.json"
    gpu = int(cells[cid]["env"].get("CUDA_VISIBLE_DEVICES", 0)) if False else 0
    g = gpus.get(gpu, ["?", 0, 0, 0])
    import time
    live = None
    if occ.exists():
        try: live = json.loads(occ.read_text()).get("completed_round")
        except ValueError: pass
    hours = max((time.time() - pf.stat().st_mtime) / 3600, 1e-6)
    out.append({"id": cid, "alive": alive, "checkpoint_round": step, "gpu_name": g[0], "mem_used_mib": int(g[1]), "mem_total_mib": int(g[2]), "util": int(g[3]),
                "occupancy_age_s": (None if not occ.exists() else int(time.time() - occ.stat().st_mtime)),
                "live_round": live, "started_h_ago": round(hours, 2), "rounds_per_h": (round(live / hours, 1) if live else None)})
print(json.dumps(out))
'''


def main() -> int:
    hosts = json.loads((ROOT / "lambda" / "hosts.json").read_text())
    cells, errors = [], {}
    for label, h in hosts.items():
        try:
            r = subprocess.run(["ssh", "-i", KEY, "-o", "BatchMode=yes", "-o", "ConnectTimeout=15", f"ubuntu@{h['ip']}", "python3", "-"],
                               input=REMOTE, capture_output=True, text=True, timeout=60)
            for c in json.loads(r.stdout):
                c.update(host=label, gpu_short=h["gpu_short"])
                cells.append(c)
            if r.returncode:
                errors[label] = r.stderr[-200:]
        except (subprocess.SubprocessError, ValueError) as exc:
            errors[label] = str(exc)[:200]
    # Cells running on Lambda must not also run on Torch: scripts/slurm/lib/offload_guard.sh reads this list.
    # Entries are only ever added here; remove one by hand when its cell has finished and been pulled back.
    guard = ROOT / "lambda" / "offloaded.txt"
    manifest = {c["id"]: c["output"] for c in json.loads((ROOT / "lambda" / "manifest.json").read_text())["cells"]}
    have = set(guard.read_text().split("\n")) if guard.exists() else set()
    have |= {manifest[c["id"]] for c in cells if c["alive"] and c["id"] in manifest}
    guard.write_text("\n".join(sorted(x for x in have if x)) + "\n")
    (ROOT / "lambda" / "running.json").write_text(json.dumps({"updated": time.strftime("%d %b %Y, %H:%M %Z"), "cells": cells, "errors": errors}, indent=1))
    for c in cells:
        print(f"{c['host']:9s} {'UP  ' if c['alive'] else 'DOWN'} {c['id'].split('/',1)[1]:32s} {c['gpu_name'].replace('NVIDIA ',''):17s} {c['mem_used_mib']/1024:5.1f}/{c['mem_total_mib']/1024:.0f} GiB util {c['util']:3d}%  round {c['live_round']}  ({c['rounds_per_h']}/h over {c['started_h_ago']} h)  ckpt {c['checkpoint_round']}")
    for k, v in errors.items():
        print(f"{k}: ERROR {v}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())

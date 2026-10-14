#!/usr/bin/env python3
"""Build lambda/manifest.json from the pending Slurm jobs of this repo.

Each pending campaign/array task becomes one cell. The cell keeps the exact
``--export`` environment and script of the original ``sbatch`` line (read back
from sacct), so a cell run on Lambda is the same job as the one on Torch.
Cells whose output directory already holds checkpoints are marked
``fresh=false`` and skipped unless --include-resumable is given.

    python scripts/lambda/build_manifest.py            # writes lambda/manifest.json
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# GPU memory in use (GiB) read from nvidia-smi on running Torch cells, 2026-10-08.
# Targets absent here are unmeasured and are only placed on 80 GB cards.
MEASURED_GIB = {"1a9u": 15, "mek1": 31, "p38_apo": 42, "p38_gg5": 40, "p38_sb2_gg5": 42, "rnp_8a3a_kyr": 71, "rnp_8c3u_t9c": 69}


def sh(cmd: str) -> str:
    return subprocess.run(cmd, shell=True, capture_output=True, text=True).stdout


def parse_export(submit_line: str) -> dict[str, str]:
    m = re.search(r"--export=(\S+)", submit_line)
    env: dict[str, str] = {}
    for item in (m.group(1).split(",") if m else []):
        if "=" in item:
            k, v = item.split("=", 1)
            env[k] = v
    return env


def array_ids(jobid: str, submit_line: str) -> list[int]:
    if "_[" in jobid:
        ids: list[int] = []
        for part in jobid.split("[")[1].rstrip("]").split(","):
            part = part.split("%")[0]
            if "-" in part:
                a, b = part.split("-")
                ids += range(int(a), int(b) + 1)
            else:
                ids.append(int(part))
        return ids
    return [int(re.search(r"--array=(\d+)", submit_line).group(1))]


def matrix_cells() -> dict[int, tuple[str, str]]:
    py = os.environ.get("MATRIX_PYTHON", "python3")
    out = sh(f"cd {ROOT} && PYTHONPATH=src {py} scripts/ablation_matrix.py --list")
    cells = {}
    for line in out.splitlines():
        p = line.split()
        if len(p) >= 3 and p[0].isdigit():
            cells[int(p[0])] = (p[1], p[2])
    return cells


def checkpoint_steps(output: Path) -> int:
    ck = output / "checkpoints"
    return len([d for d in ck.iterdir() if d.name.startswith("step_")]) if ck.is_dir() else 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "lambda" / "manifest.json"))
    ap.add_argument("--include-resumable", action="store_true")
    args = ap.parse_args()

    matrix = matrix_cells()
    cells = []
    for line in sh("squeue -u $USER -t PD -h -o '%i|%j|%Z'").splitlines():
        jobid, name, workdir = line.split("|")
        if str(ROOT) not in workdir:
            continue
        base = jobid.split("_")[0]
        sl = sh(f"sacct -j {base} -X -n -P -o SubmitLine%4000 | head -1").strip()
        env = parse_export(sl)
        script = sl.split()[-1]
        if "OUTPUT" in env:
            items = [(name, env["OUTPUT"], {})]
        else:
            items = []
            for i in array_ids(jobid, sl):
                target, method = matrix[i]
                items.append((f"{name}[{i}]", f"{env['OUT_ROOT']}/{target}/{method}", {"CELL_INDEX": str(i)}))
        for cell_name, output, extra in items:
            steps = checkpoint_steps(Path(output))
            target = Path(output).parent.name
            cells.append({
                "id": f"{Path(output).parent.parent.name}/{target}/{Path(output).name}",
                "slurm_job": jobid, "name": cell_name, "script": script,
                "env": {**env, **extra}, "output": output,
                "target": target, "model_id": env.get("MODEL_ID"), "pixi_env": env.get("PIXI_ENV"),
                "mem_gib": MEASURED_GIB.get(target), "checkpoint_steps": steps, "fresh": steps == 0,
            })
    if not args.include_resumable:
        cells = [c for c in cells if c["fresh"]]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps({"root": str(ROOT), "cells": cells}, indent=1))
    print(f"{len(cells)} cells -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

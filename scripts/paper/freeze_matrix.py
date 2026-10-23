"""Freeze the Boltz-2 matrix for the paper (user, 20 Oct 2026).

For every cell: the LATEST checkpoint, the newest checkpoint holding a CV dump (what the analyses read), and the
completed round. The regular files at the cell root and at the top of that checkpoint directory are hard-linked into
outputs/analysis/matrix_freeze_20261020/, so the frozen inputs survive the keep-last-1 pruning if a cell runs on.
State files (rank_*/state.pt) and structure dumps are not linked. Nothing is moved, deleted or overwritten.
"""
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path("/scratch/mh7373/tps-cofolding/outputs")
FREEZE = ROOT / "analysis/matrix_freeze_20261020"
TARGETS = ("chignolin", "mek1", "1a9u", "kinase", "cryptic", "p38_gg5", "p38_sb2_gg5", "p38_apo", "cryptic_swing")
METHODS = ("iid", "opes_metad", "opes_explore", "composite_metad", "composite_explore")
CELLS = [("ablation_5x11_af3", t, m) for t in TARGETS for m in METHODS]
CELLS += [("ablation_5x11_af3_nofreeze", "1a9u", m) for m in ("opes_metad", "opes_explore")]


def newest_dump_dir(ck: Path):
    best = None
    for d in ck.glob("step_*"):
        if (d / "all_replicas_cv_dump.json").is_file():
            n = int(d.name.split("_")[1].split("-")[0])
            if best is None or n > best[0]:
                best = (n, d)
    return best


def link_files(src: Path, dst: Path) -> int:
    dst.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in src.iterdir():
        if f.is_file() and not f.is_symlink():
            tgt = dst / f.name
            if not tgt.exists():
                os.link(f, tgt)
                n += 1
    return n


def main() -> None:
    write = "--write" in sys.argv
    manifest = {"frozen_at": time.strftime("%Y-%m-%d %H:%M:%S %Z"), "cells": {}}
    for root, t, m in CELLS:
        cell = ROOT / root / t / m
        if not cell.is_dir():
            continue
        ck = cell / "checkpoints"
        latest = (ck / "LATEST").read_text().strip() if (ck / "LATEST").is_file() else None
        occ = json.loads((cell / "occupancy.json").read_text()) if (cell / "occupancy.json").is_file() else {}
        nd = newest_dump_dir(ck)
        rec = {"cell": str(cell), "latest": latest, "completed_round": occ.get("completed_round"),
               "dump_step": nd[0] if nd else None, "dump_dir": str(nd[1]) if nd else None}
        if write and nd:
            dst = FREEZE / root / t / m
            rec["linked_cell_files"] = link_files(cell, dst)
            rec["linked_dump_files"] = link_files(nd[1], dst / "checkpoints" / nd[1].name)
        manifest["cells"][f"{root}/{t}/{m}"] = rec
        print(f"{root:28s} {t:13s} {m:18s} latest={latest} dump_step={rec['dump_step']} completed={rec['completed_round']}")
    if write:
        FREEZE.mkdir(parents=True, exist_ok=True)
        (FREEZE / "manifest.json").write_text(json.dumps(manifest, indent=1))
        print("wrote", FREEZE / "manifest.json")


if __name__ == "__main__":
    main()

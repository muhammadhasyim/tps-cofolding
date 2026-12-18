#!/usr/bin/env python
"""The settings of one cell as its run used them, for `run_cell.sh` and `submit.sh`.

A cell is named by its case, target and method as in `reproduce/index.yaml`. Its campaign, walkers per model call
and round ceiling come from `reproduce/launch/cells/<case>.tsv`, its seed from the index. Where the ceiling of a
cell was changed between submissions (`null` in the cell list) the runs ended with a ceiling of 5,000 rounds,
which is used. `--rounds` replaces the ceiling (for instance to stop at the round the paper analysed).

    python reproduce/launch/cell.py matrix chignolin iid                  # KEY=value lines
    python reproduce/launch/cell.py matrix chignolin iid --command        # the tps-cofolding run command
    python reproduce/launch/cell.py --list [--case matrix]                # every cell: case target method

Paths are relative to the repository root, which is where the commands are meant to run.
"""
from __future__ import annotations

import argparse
import csv
import shlex
import sys
from pathlib import Path

import yaml

REPRODUCE = Path(__file__).resolve().parents[1]
FINAL_CEILING = 5000


def cells() -> list[dict]:
    return yaml.safe_load((REPRODUCE / "index.yaml").read_text(encoding="utf-8"))["cells"]


def settings(
    case: str,
    target: str,
    method: str,
    *,
    rounds: int | None = None,
    output_root: str = "runs",
    campaigns_dir: str = "reproduce/campaigns",
) -> dict:
    index = [c for c in cells() if (c["case"], c["target"], c["method"]) == (case, target, method)]
    if not index:
        raise SystemExit(f"no cell {case}/{target}/{method} in reproduce/index.yaml (see --list)")
    cell = index[0]
    with (REPRODUCE / "launch" / "cells" / f"{case}.tsv").open(encoding="utf-8") as fh:
        rows = [r for r in csv.DictReader(fh, delimiter="\t") if (r["target"], r["method"]) == (target, method)]
    if len(rows) != 1:
        raise SystemExit(f"{case}/{target}/{method}: expected one row in launch/cells/{case}.tsv, found {len(rows)}")
    row = rows[0]
    if f"reproduce/campaigns/{row['campaign']}" != cell["campaign"]:
        raise SystemExit(f"{case}/{target}/{method}: the cell list and the index name different campaigns")
    campaign_rel = (
        cell["campaign"]
        if campaigns_dir == "reproduce/campaigns"
        else f"{campaigns_dir.rstrip('/')}/{row['campaign']}"
    )
    ceiling = rounds if rounds is not None else (FINAL_CEILING if row["n_rounds_target"] == "null"
                                                 else int(row["n_rounds_target"]))
    return {
        "CASE": case,
        "TARGET": target,
        "METHOD": method,
        "CAMPAIGN": campaign_rel,
        "SEED": int(cell["seed"]),
        "WALKERS_PER_CALL": int(row["shoot_batch"]),
        "ROUNDS": ceiling,
        "ANALYSED_ROUND": cell.get("analysed_round"),
        "OUTPUT": f"{output_root}/{case}/{target}/{method}",
    }


def command(s: dict, *, dry_run: bool = False) -> list[str]:
    cmd = ["tps-cofolding", "run", s["CAMPAIGN"], "--output", s["OUTPUT"], "--rounds", str(s["ROUNDS"]),
           "--seed", str(s["SEED"]), "--walkers-per-call", str(s["WALKERS_PER_CALL"])]
    return cmd + (["--dry-run"] if dry_run else [])


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cell", nargs="*", help="case target method")
    ap.add_argument("--rounds", type=int, help="round ceiling in place of the cell list's")
    ap.add_argument("--output-root", default="runs", help="folder the run folder <case>/<target>/<method> goes in")
    ap.add_argument("--campaigns-dir", default="reproduce/campaigns",
                    help="campaign folder in place of reproduce/campaigns (e.g. reproduce/campaigns_unified)")
    ap.add_argument("--command", action="store_true", help="print the tps-cofolding run command")
    ap.add_argument("--list", action="store_true", help="list the cells")
    ap.add_argument("--case", help="with --list: only this case")
    a = ap.parse_args(argv)
    if a.list:
        for c in cells():
            if a.case in (None, c["case"]):
                print(c["case"], c["target"], c["method"])
        return 0
    if len(a.cell) != 3:
        ap.error("give case, target and method (or --list)")
    s = settings(*a.cell, rounds=a.rounds, output_root=a.output_root, campaigns_dir=a.campaigns_dir)
    if a.command:
        print(shlex.join(command(s)))
    else:
        for key, value in s.items():
            print(f"{key}={'' if value is None else value}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python
"""Slim copies of the Slurm logs the paper's compute axes and replica-exchange panel read, for the reproducibility
package: every ``ablation_*.out`` / ``campaign_*.out`` of the given log directories (with the ``.err`` of each
ablation log), keeping the head of the ``.out`` (where ``OUTPUT=`` is) with that path made relative to the
repository and a first line ``NODE=<node>`` from ``sacct`` (so the GPU type is known without Slurm), and of the round
logs only the ``OneOPES MC round ... done in`` lines (round times and exchange counters). Read by
``convergence_basins._log_index`` and ``fig_tempering.log_index`` unchanged, run from the repository root.

    python -m scripts.repro.slim_logs <out_dir> <log_dir> [<log_dir> ...]
"""
from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

HEAD = 6000
PREFIXES = ("/scratch/mh7373/tps-cofolding/.claude/worktrees/score-tempering-v2/", "/scratch/mh7373/tps-cofolding/")
OUTPUT_RE = re.compile(r"OUTPUT=(\S+)")


def relative(text: str) -> str:
    def fix(m: re.Match) -> str:
        p = m.group(1)
        for pre in PREFIXES:
            if p.startswith(pre):
                return "OUTPUT=" + p[len(pre):]
        return m.group(0)
    return OUTPUT_RE.sub(fix, text)


def nodes(jobs: list[str]) -> dict[str, str]:
    out = {}
    for i in range(0, len(jobs), 200):
        r = subprocess.run(["sacct", "-j", ",".join(jobs[i:i + 200]), "-X", "-n", "-P", "-o", "JobID,NodeList"],
                           capture_output=True, text=True, timeout=300)
        for line in r.stdout.splitlines():
            if "|" in line:
                a, b = line.split("|", 1)
                out[a] = b
    return out


def main() -> None:
    out_dir, dirs = Path(sys.argv[1]), [Path(d) for d in sys.argv[2:]]
    out_dir.mkdir(parents=True, exist_ok=True)
    files: dict[str, Path] = {}
    for d in dirs:
        for f in list(d.glob("ablation_*.out")) + list(d.glob("campaign_*.out")):
            files.setdefault(f.name, f)
    jobs = {}
    for name in files:
        j = re.search(r"_(\d+(?:_\d+)?)\.out$", name)
        if j:
            jobs[name] = j.group(1)
    node = nodes(sorted(set(jobs.values())))
    n_in = n_out = 0
    for name, f in sorted(files.items()):
        raw = f.read_text(errors="replace")
        n_in += len(raw)
        cut = raw.find("\n", HEAD)  # the head ends at a line boundary, so no round line is split
        cut = len(raw) if cut < 0 else cut + 1
        head = relative(raw[:cut])
        nd = node.get(jobs.get(name, ""), "")
        rounds = [ln for ln in raw[cut:].splitlines(keepends=True) if "OneOPES MC round" in ln and "done in" in ln]
        body = (f"NODE={nd}\n" if nd else "") + head + "".join(rounds)
        (out_dir / name).write_text(body)
        n_out += len(body)
        if name.startswith("ablation_"):
            err = f.with_suffix(".err")
            if err.is_file():
                e = err.read_text(errors="replace")
                n_in += len(e)
                keep = "".join(ln for ln in e.splitlines(keepends=True) if "OneOPES MC round" in ln and "done in" in ln)
                (out_dir / err.name).write_text(keep)
                n_out += len(keep)
    print(f"{len(files)} logs, {n_in / 1e6:.0f} MB -> {n_out / 1e6:.1f} MB")


if __name__ == "__main__":
    main()

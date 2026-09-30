"""Walker CVs of the Runs N' Poses cells, parsed from the live_cv log lines of their Slurm jobs (read-only).

The log of a cell is the newest ``logs/slurm/campaign_<cell>_<jobid>.out`` (and its ``.err``, when
there is one) whose header says it wrote to ``<rnp_root>/<cell>/composite_metad``.
"""
from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np

from scripts.progress_report.common import RNP_CELLS, RNP_METHOD, RunSet

RUNG = re.compile(r"r(\d+)\[γ=([0-9.]+)\]=\[([0-9.eE+-]+),([0-9.eE+-]+)\]")
ROUND = re.compile(r"OneOPES MC round (\d+) done in ([0-9.]+)s .*swap=([0-9.]+)")
OUTPUT = re.compile(r"^\s*(?:.*\s)?OUTPUT=(\S+)", re.M)


def find_log_stem(repo_root: Path, rnp_root: str, name: str) -> Path | None:
    """Newest job log (without suffix) that wrote to ``<rnp_root>/<name>/composite_metad``."""
    want = f"{rnp_root.rstrip('/')}/{name}/{RNP_METHOD}"
    best: tuple[float, Path] | None = None
    for out in (repo_root / "logs/slurm").glob(f"campaign_{name}_*.out"):
        try:
            head = out.read_text(errors="replace")[:20000]
            m = OUTPUT.search(head)
            mtime = out.stat().st_mtime
        except OSError:
            continue
        if not m:
            continue
        got = m.group(1)
        got = got[len(str(repo_root)) + 1:] if got.startswith(str(repo_root) + "/") else got
        if got.rstrip("/") != want:
            continue
        if best is None or mtime > best[0]:
            best = (mtime, out.with_suffix(""))
    return None if best is None else best[1]


def parse(stem: Path) -> dict[str, Any] | None:
    snaps: list[tuple[int, list[tuple[int, float, float, float]]]] = []
    rounds: list[tuple[int, float, float]] = []
    for suffix in (".out", ".err"):
        p = stem.with_name(stem.name + suffix)
        if not p.is_file():
            continue
        last_round = 0
        for line in p.open(errors="replace"):
            m = ROUND.search(line)
            if m:
                last_round = int(m.group(1))
                rounds.append((last_round, float(m.group(2)), float(m.group(3))))
            if "live_cv" in line:
                rows = [(int(a), float(b), float(c), float(d)) for a, b, c, d in RUNG.findall(line)]
                if rows:
                    snaps.append((last_round, rows))
    if not snaps:
        return None
    g1 = np.array([(s, r) for _, rows in snaps for _, g, s, r in rows if g >= 0.995])
    hot = np.array([(s, r) for _, rows in snaps for _, g, s, r in rows if g < 0.995])
    if not len(g1):
        return None
    if not len(hot):
        hot = np.full((1, 2), np.nan)
    last = snaps[-1][1]
    times = [t for r, t, _ in rounds if r > 20]
    edges = np.linspace(0, 40, 41)
    hot_ok = hot[np.isfinite(hot[:, 1])]
    return {
        "n_snapshots": len(snaps),
        "round_last": rounds[-1][0] if rounds else None,
        "median_round_s": float(np.median(times)) if times else None,
        "swap": rounds[-1][2] if rounds else None,
        "n_g1": int(len(g1)), "n_hot": int(len(hot_ok)),
        "rmsd_edges": edges.tolist(),
        "rmsd_hist_g1": np.histogram(g1[:, 1], bins=edges)[0].tolist(),
        "rmsd_hist_hot": np.histogram(hot_ok[:, 1], bins=edges)[0].tolist(),
        "g1_rmsd_min": float(g1[:, 1].min()), "g1_rmsd_median": float(np.median(g1[:, 1])),
        "g1_frac_below_2A": float((g1[:, 1] < 2.0).mean()),
        "all_rmsd_min": float(min(g1[:, 1].min(), hot_ok[:, 1].min() if len(hot_ok) else np.inf)),
        "g1_sucos_max": float(g1[:, 0].max()), "g1_sucos_median": float(np.median(g1[:, 0])),
        "last_g1": [[s, r] for _, g, s, r in last if g >= 0.995],
        "scatter_g1": [[round(s, 3), round(r, 2)] for s, r in g1[:: max(1, len(g1) // 400)]],
        "scatter_hot": [[round(s, 3), round(r, 2)] for s, r in hot_ok[:: max(1, len(hot_ok) // 600)]],
    }


def collect(repo_root: Path, run_sets: list[RunSet]) -> dict[str, dict[str, Any]]:
    """``{set key: {cell: histogram data}}``; a cell without a readable log is left out."""
    out: dict[str, dict[str, Any]] = {}
    for rs in run_sets:
        if not rs.rnp_root:
            continue
        for name in RNP_CELLS:
            stem = find_log_stem(repo_root, rs.rnp_root, name)
            if stem is None:
                continue
            got = parse(stem)
            if got is not None:
                got["log"] = stem.name
                out.setdefault(rs.key, {})[name] = got
    return out

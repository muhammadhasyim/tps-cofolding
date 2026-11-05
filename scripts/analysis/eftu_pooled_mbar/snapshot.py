"""``snapshot.json``: the pinned data of all 25 cells and the checks that tie coordinates to the MBAR records.

Per cell: the pinned cell dir, generation, round and dump SHA-256 (from the cell inputs), the terminal file and
its export check (``scripts/repair_terminal_ensemble.py --check-only``: CRC and the export-race signature), and the
row alignment between the terminal file and the dump's replica-0 rows (round of every row, and the two bias CVs
to 1e-5; the terminal file may extend past the pinned dump, then the dump rows must be its prefix).

Usage::

    python -m scripts.analysis.eftu_pooled_mbar.snapshot
"""
from __future__ import annotations

import json
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np

from scripts.analysis.eftu_pooled_mbar.cells import BIAS_CVS, CONDS, METHODS, OUT, ROOT


def _member(path: Path, name: str) -> np.ndarray:
    with zipfile.ZipFile(path) as z, z.open(name) as fh:
        return np.lib.format.read_array(fh)


def export_check(cell: Path) -> str:
    r = subprocess.run([sys.executable, "-W", "ignore", "scripts/repair_terminal_ensemble.py", "--check-only", str(cell)],
                       cwd=ROOT, capture_output=True, text=True)
    for line in r.stdout.splitlines()[::-1]:
        if line.startswith("{"):
            return json.loads(line).get("status", "unknown")
    return f"error: {r.stderr.strip()[-200:]}"


def main() -> None:
    snap = {}
    for c in CONDS:
        for m in METHODS:
            rec = json.loads((OUT / "cells" / f"{c}__{m}__K10.json").read_text())
            z = np.load(OUT / "cells" / f"{c}__{m}__K10.npz")
            cell = Path(rec["pin"]["cell"])
            term = cell / "tps_terminal_ensemble.npz"
            times = _member(term, "sample_times.npy").astype(np.int64)
            names = [str(n) for n in _member(term, "cv_names.npy")]
            scv = _member(term, "sample_cvs.npy")
            n = int(z["step"].size)
            ok_rows = times.size >= n and bool(np.array_equal(times[:n], z["step"]))
            cols = [names.index(b) for b in BIAS_CVS] if all(b in names for b in BIAS_CVS) else None
            dcv = float(np.max(np.abs(scv[:n][:, cols] - z["cv"][:, :2]))) if (cols and ok_rows) else None
            status = export_check(cell)
            aligned = ok_rows and dcv is not None and dcv <= 1e-5
            snap[f"{c}/{m}"] = {
                "cell": str(cell), "generation": rec["pin"]["generation"], "round": rec["pin"]["round"],
                "dump_sha256": rec["pin"].get("dump_sha256"), "terminal": str(term),
                "terminal_rows": int(times.size), "dump_replica0_rows": n, "prefix_rows_compared": n,
                "rounds_match": ok_rows, "bias_cv_max_abs_diff": dcv, "export_check": status,
                "alignment": "PASS" if (aligned and status == "ok") else "FAIL",
                "rejected_generations": len(rec["pin"].get("rejected", [])),
            }
            print(f"{c}/{m}: rows {n}/{times.size} rounds_match={ok_rows} dcv={dcv} export={status}", flush=True)
    (OUT / "snapshot.json").write_text(json.dumps(snap, indent=1))
    bad = [k for k, v in snap.items() if v["alignment"] != "PASS"]
    print("FAIL:", bad if bad else "none")


if __name__ == "__main__":
    main()

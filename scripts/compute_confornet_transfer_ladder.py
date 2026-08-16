#!/usr/bin/env python3
"""Recompute US-align TM-scores from TM_0287v2 onto two-state ConforNets targets.

Writes a CSV of every source×target reference pair. The five-rung manifest
``data/benchmarks/confornets/transfer_ladder/tm0287v2_of.yaml`` is curated
from this table (ABC fold interpolation, then EF-Tu as the far end).
"""

from __future__ import annotations

import argparse
import csv
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USALIGN = ROOT / "third_party" / "confornets" / "packages" / "USalign"
MEMBRANE = ROOT / "third_party" / "confornets" / "assets" / "membrane" / "test_cases"
CRYPTIC = ROOT / "third_party" / "confornets" / "assets" / "crypticpocket" / "test_cases"
SOURCE_REFS = (
    MEMBRANE / "TM_0287v2" / "reference" / "4Q4A_B.pdb",
    MEMBRANE / "TM_0287v2" / "reference" / "6QV1_B.pdb",
)


def _parse_usalign(text: str) -> dict[str, float]:
    tms = [float(x) for x in re.findall(r"TM-score=\s*([0-9.]+)", text)]
    seq = re.search(r"Seq_ID=n_identical/n_aligned=\s*([0-9.]+)", text)
    aln = re.search(r"Aligned length=\s*(\d+),\s*RMSD=\s*([0-9.]+)", text)
    tm1 = tms[0] if tms else float("nan")
    tm2 = tms[1] if len(tms) > 1 else float("nan")
    return {
        "tm1": tm1,
        "tm2": tm2,
        "tm_avg": (tm1 + tm2) / 2.0 if tms else float("nan"),
        "seq_id": float(seq.group(1)) if seq else float("nan"),
        "aligned": float(aln.group(1)) if aln else float("nan"),
        "rmsd": float(aln.group(2)) if aln else float("nan"),
    }


def _align(source: Path, target: Path) -> dict[str, float]:
    proc = subprocess.run(
        [str(USALIGN), str(source), str(target), "-ter", "0"],
        check=False,
        capture_output=True,
        text=True,
        timeout=120,
    )
    return _parse_usalign(proc.stdout)


def _iter_targets() -> list[tuple[str, str, Path]]:
    rows: list[tuple[str, str, Path]] = []
    for case_dir in sorted(MEMBRANE.iterdir()):
        ref_dir = case_dir / "reference"
        if not ref_dir.is_dir():
            continue
        for pdb in sorted(ref_dir.glob("*.pdb")):
            rows.append((case_dir.name, "membrane", pdb))
    eftu = CRYPTIC / "P60338" / "reference"
    for pdb in sorted(eftu.glob("*.pdb")):
        rows.append(("P60338", "crypticpocket", pdb))
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=ROOT / "data" / "benchmarks" / "confornets" / "transfer_ladder" / "usalign_tm0287v2.csv",
    )
    args = parser.parse_args()
    if not USALIGN.is_file():
        raise SystemExit(f"USalign binary missing: {USALIGN}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "target_id",
        "group",
        "target_ref",
        "source_ref",
        "tm1",
        "tm2",
        "tm_avg",
        "seq_id",
        "aligned",
        "rmsd",
    ]
    with args.output.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for target_id, group, pdb in _iter_targets():
            for source in SOURCE_REFS:
                metrics = _align(source, pdb)
                writer.writerow(
                    {
                        "target_id": target_id,
                        "group": group,
                        "target_ref": pdb.stem,
                        "source_ref": source.stem,
                        **metrics,
                    }
                )
    print(f"wrote {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

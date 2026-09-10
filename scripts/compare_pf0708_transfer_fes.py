#!/usr/bin/env python3
"""Compare PF0708 transfer vs OF3p IID apo/holo RMSD summaries."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

NEAR_FAR_SPLIT = 3  # selected = [self, near, near, far, far]


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(Path(path).read_text(encoding="utf-8"))


def _frac_le_2a(summary: dict[str, Any]) -> list[float]:
    return [float(summary["frac_state_0"]), float(summary["frac_state_1"])]


def harder_crystal_index(iid: dict[str, Any]) -> int:
    """Index of the crystal where IID min RMSD is worse (non-default / harder)."""
    mins = [float(v) for v in iid["min_rmsd"]]
    return 0 if mins[0] >= mins[1] else 1


def compare_pair(iid: dict[str, Any], xfer: dict[str, Any]) -> dict[str, Any]:
    hard = harder_crystal_index(iid)
    iid_min = [float(v) for v in iid["min_rmsd"]]
    xfer_min = [float(v) for v in xfer["min_rmsd"]]
    beats_harder = xfer_min[hard] < iid_min[hard]
    both = bool(xfer.get("both_boxes"))
    return {
        "iid": {
            "n": iid.get("n"),
            "min_rmsd": iid_min,
            "frac_le_2A": _frac_le_2a(iid),
            "both_boxes": bool(iid.get("both_boxes")),
        },
        "transfer": {
            "n": xfer.get("n"),
            "min_rmsd": xfer_min,
            "frac_le_2A": _frac_le_2a(xfer),
            "both_boxes": both,
        },
        "harder_crystal_index": hard,
        "transfer_beats_iid_on_harder_crystal": beats_harder,
        "generalization": bool(both or beats_harder),
    }


def compare_protein(protein_dir: Path, arm: str = "xfer_step20") -> dict[str, Any] | None:
    iid_path = protein_dir / "eval" / "iid_fes" / "rmsd_summary.json"
    xfer_path = protein_dir / "eval" / f"{arm}_fes" / "rmsd_summary.json"
    if not iid_path.is_file() or not xfer_path.is_file():
        return None
    return compare_pair(load_summary(iid_path), load_summary(xfer_path))


def compare_root(root: Path, test_case: str | None = None) -> dict[str, Any]:
    rank_path = root / "target_rank.json"
    selected: list[str] = []
    near: list[str] = []
    far: list[str] = []
    if rank_path.is_file():
        rank = json.loads(rank_path.read_text(encoding="utf-8"))
        selected = [str(x) for x in rank.get("selected") or []]
        near = [str(x) for x in rank.get("near") or []]
        far = [str(x) for x in rank.get("far") or []]
    names = [test_case] if test_case else selected
    if not names:
        names = sorted(
            p.name for p in root.iterdir() if p.is_dir() and (p / "eval").is_dir()
        )
    proteins: dict[str, Any] = {}
    for name in names:
        row: dict[str, Any] = {"role": _role(name, selected, near, far)}
        for arm in ("xfer_step20", "xfer_step5"):
            cmp = compare_protein(root / name, arm=arm)
            if cmp is not None:
                row[arm] = cmp
        if len(row) > 1:
            proteins[name] = row
    return {
        "root": str(root),
        "selected": selected,
        "proteins": proteins,
    }


def _role(name: str, selected: list[str], near: list[str], far: list[str]) -> str:
    if selected and name == selected[0]:
        return "self"
    if name in near:
        return "near"
    if name in far:
        return "far"
    if selected and name in selected:
        idx = selected.index(name)
        return "near" if idx < NEAR_FAR_SPLIT else "far"
    return "unknown"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--root",
        type=Path,
        default=Path("outputs/membrane_pf0708_transfer"),
    )
    p.add_argument("--test-case", default=None)
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = compare_root(Path(args.root), test_case=args.test_case)
    text = json.dumps(payload, indent=2) + "\n"
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

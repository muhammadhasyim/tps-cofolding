"""Official ConforNets membrane test-case list (Lee et al. 2026).

Diversity is one protein at a time. This module only names the 15
evaluation targets; it does not jointly train them.
"""

from __future__ import annotations

import csv
from pathlib import Path

DEFAULT_SKIP = ("TM_0287v2",)
# Paper Fig. 3b two-funnel example; submit this first when GPUs free.
SHOWCASE_FIRST = ("PF0708",)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def official_references_csv(root: Path | None = None) -> Path:
    base = root or repo_root()
    return base / "third_party" / "confornets" / "assets" / "membrane" / "references.csv"


def transfer_ladder_csv(root: Path | None = None) -> Path:
    return official_references_csv(root).with_name("transfer_ladder.csv")


def _rows_from_csv(path: Path) -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    with path.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            tid = str(row["test_case"]).strip()
            if not tid:
                continue
            rows.append(
                (
                    tid,
                    str(row["pdbidchain_i"]).strip(),
                    str(row["pdbidchain_j"]).strip(),
                )
            )
    return rows


def load_membrane_rows(root: Path | None = None) -> list[tuple[str, str, str]]:
    path = official_references_csv(root)
    rows = _rows_from_csv(path)
    if not rows:
        raise RuntimeError(f"no membrane test cases in {path}")
    return rows


def load_transfer_ladder_rows(root: Path | None = None) -> list[tuple[str, str, str]]:
    path = transfer_ladder_csv(root)
    if not path.is_file():
        return []
    return _rows_from_csv(path)


def membrane_test_cases(root: Path | None = None) -> tuple[str, ...]:
    return tuple(tid for tid, _i, _j in load_membrane_rows(root))


def state_refs(test_case: str, root: Path | None = None) -> tuple[str, str]:
    for tid, inward, outward in load_membrane_rows(root):
        if tid == test_case:
            return inward, outward
    for tid, inward, outward in load_transfer_ladder_rows(root):
        if tid == test_case:
            return inward, outward
    raise KeyError(test_case)


def other_membrane_test_cases(
    root: Path | None = None,
    *,
    skip: tuple[str, ...] = DEFAULT_SKIP,
) -> tuple[str, ...]:
    skip_set = set(skip)
    rest = [tid for tid in membrane_test_cases(root) if tid not in skip_set]
    head = [tid for tid in SHOWCASE_FIRST if tid in rest]
    tail = [tid for tid in rest if tid not in set(head)]
    return tuple(head + tail)


def official_query_json(test_case: str, root: Path | None = None) -> Path:
    base = root or repo_root()
    return (
        base
        / "third_party"
        / "confornets"
        / "assets"
        / "membrane"
        / "test_cases"
        / test_case
        / "query"
        / f"{test_case}.json"
    )

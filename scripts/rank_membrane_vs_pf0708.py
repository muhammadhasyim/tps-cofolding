#!/usr/bin/env python3
"""Rank official membrane cases against PF0708 by Needleman–Wunsch identity."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

from scripts.membrane_targets import official_query_json

SOURCE_DEFAULT = "PF0708"
MATCH = 1
MISMATCH = -1
GAP = -1


def global_identity(seq_a: str, seq_b: str) -> float:
    """Global sequence identity from Needleman–Wunsch (matches / alignment length)."""
    a = seq_a.upper()
    b = seq_b.upper()
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    n, m = len(a), len(b)
    prev = [j * GAP for j in range(m + 1)]
    ptr = bytearray((n + 1) * (m + 1))
    # 0 = diag, 1 = up, 2 = left
    for j in range(1, m + 1):
        ptr[j] = 2
    for i in range(1, n + 1):
        cur = [0] * (m + 1)
        cur[0] = i * GAP
        ptr[i * (m + 1)] = 1
        ai = a[i - 1]
        row = i * (m + 1)
        for j in range(1, m + 1):
            diag = prev[j - 1] + (MATCH if ai == b[j - 1] else MISMATCH)
            up = prev[j] + GAP
            left = cur[j - 1] + GAP
            if diag >= up and diag >= left:
                cur[j] = diag
                ptr[row + j] = 0
            elif up >= left:
                cur[j] = up
                ptr[row + j] = 1
            else:
                cur[j] = left
                ptr[row + j] = 2
        prev = cur
    i, j = n, m
    matches = 0
    aligned = 0
    while i > 0 or j > 0:
        code = ptr[i * (m + 1) + j]
        if i > 0 and j > 0 and code == 0:
            if a[i - 1] == b[j - 1]:
                matches += 1
            aligned += 1
            i -= 1
            j -= 1
        elif i > 0 and (j == 0 or code == 1):
            aligned += 1
            i -= 1
        else:
            aligned += 1
            j -= 1
    return float(matches) / float(aligned) if aligned else 0.0


def drop_redundant_tm0287(names: list[str]) -> list[str]:
    """Drop TM_0287 when TM_0287v2 is present (same protein, later crystal pair)."""
    if "TM_0287v2" in names:
        return [name for name in names if name != "TM_0287"]
    return list(names)


def select_targets(
    ranked: list[dict[str, object]],
    source: str = SOURCE_DEFAULT,
    n_near: int = 2,
    n_far: int = 2,
) -> list[str]:
    others = [str(row["test_case"]) for row in ranked if str(row["test_case"]) != source]
    near = others[:n_near]
    far_pool = [name for name in others if name not in near]
    far = far_pool[-n_far:]
    return [source, *near, *far]


def load_query_sequence(assets_root: Path, test_case: str) -> str:
    path = assets_root / "test_cases" / test_case / "query" / f"{test_case}.json"
    if not path.is_file():
        official = official_query_json(test_case)
        if official.is_file() and assets_root.resolve() in official.resolve().parents:
            path = official
    if not path.is_file():
        raise FileNotFoundError(f"missing query JSON for {test_case}: {path}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    chains = payload.get("chains") or []
    seq = "".join(str(chain.get("sequence") or "") for chain in chains)
    if not seq:
        raise ValueError(f"empty sequence in {path}")
    return seq


def _load_case_names(assets_root: Path) -> list[str]:
    refs = assets_root / "references.csv"
    if not refs.is_file():
        raise FileNotFoundError(f"missing {refs}")
    names: list[str] = []
    with refs.open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            tid = str(row.get("test_case") or "").strip()
            if tid:
                names.append(tid)
    return drop_redundant_tm0287(names)


def rank_membrane_cases(
    *,
    assets_root: Path,
    source: str = SOURCE_DEFAULT,
    n_near: int = 2,
    n_far: int = 2,
    output: Path | None = None,
) -> dict[str, object]:
    assets_root = Path(assets_root)
    names = _load_case_names(assets_root)
    if source not in names:
        raise KeyError(f"{source} is not in {assets_root / 'references.csv'}")
    src_seq = load_query_sequence(assets_root, source)
    src_len = len(src_seq)
    ranked: list[dict[str, object]] = []
    for name in names:
        if name == source:
            continue
        seq = load_query_sequence(assets_root, name)
        identity = global_identity(src_seq, seq)
        ranked.append(
            {
                "test_case": name,
                "identity": float(identity),
                "length": len(seq),
                "length_delta": abs(len(seq) - src_len),
            }
        )
    ranked.sort(key=lambda row: (-float(row["identity"]), int(row["length_delta"])))
    selected = select_targets(ranked, source=source, n_near=n_near, n_far=n_far)
    near = selected[1 : 1 + n_near]
    far = selected[1 + n_near :]
    payload: dict[str, object] = {
        "source": source,
        "source_length": src_len,
        "n_near": n_near,
        "n_far": n_far,
        "ranked": ranked,
        "near": near,
        "far": far,
        "selected": selected,
    }
    if output is not None:
        output = Path(output)
        output.parent.mkdir(parents=True, exist_ok=True)
        output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--assets-root",
        type=Path,
        default=_REPO / "third_party" / "confornets" / "assets" / "membrane",
    )
    p.add_argument("--source", default=SOURCE_DEFAULT)
    p.add_argument("--n-near", type=int, default=2)
    p.add_argument("--n-far", type=int, default=2)
    p.add_argument(
        "--output",
        type=Path,
        default=_REPO / "outputs" / "membrane_pf0708_transfer" / "target_rank.json",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    payload = rank_membrane_cases(
        assets_root=args.assets_root,
        source=str(args.source),
        n_near=int(args.n_near),
        n_far=int(args.n_far),
        output=args.output,
    )
    print(json.dumps({"selected": payload["selected"], "output": str(args.output)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

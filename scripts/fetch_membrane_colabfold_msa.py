#!/usr/bin/env python3
"""Fetch official ColabFold MSAs for membrane test cases via align-msa-server.

One protein per call. Does not jointly query the 15-protein set.
Writes cache/of3p_msa/confornets/<TEST_CASE>/query_msa.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

from scripts.fetch_tm0287v2_colabfold_msa import (
    DEFAULT_SERVER,
    MIN_ROWS_FOR_REDRAW,
    find_colabfold_a3m,
    preflight_msa_server,
    run_align_msa_server,
)
from scripts.membrane_targets import (
    membrane_test_cases,
    official_query_json,
    other_membrane_test_cases,
    repo_root,
)
from scripts.prep_tm0287v2_official_batches import (
    count_a3m_sequences,
    count_colabfold_npz_rows,
    sequence_from_query,
)

logger = logging.getLogger(__name__)


def msa_cache_dir(root: Path, test_case: str) -> Path:
    return root / "cache" / "of3p_msa" / "confornets" / test_case


def build_align_query(test_case: str, sequence: str) -> dict:
    return {
        "seeds": [42],
        "queries": {
            test_case: {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["A"],
                        "sequence": sequence,
                    }
                ],
                "use_msas": True,
            }
        },
    }


def fetch_one(
    root: Path,
    test_case: str,
    *,
    min_rows: int,
    force: bool,
    skip_preflight: bool,
    settings_yaml: Path | None,
    write_query_only: bool,
    strict_min_rows: bool = False,
) -> dict:
    src = official_query_json(test_case, root)
    if not src.is_file():
        raise FileNotFoundError(src)
    sequence = sequence_from_query(json.loads(src.read_text(encoding="utf-8")))
    out_dir = msa_cache_dir(root, test_case)
    out_dir.mkdir(parents=True, exist_ok=True)
    query_json = out_dir / "query.json"
    query_json.write_text(
        json.dumps(build_align_query(test_case, sequence), indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("%s seq_len=%d query=%s", test_case, len(sequence), query_json)
    if write_query_only:
        return {"target_id": test_case, "query": str(query_json), "seq_len": len(sequence)}

    settings = settings_yaml
    if settings is not None and not settings.is_absolute():
        settings = (root / settings).resolve()
    if not skip_preflight:
        url = DEFAULT_SERVER
        if settings is not None:
            import yaml

            raw = yaml.safe_load(settings.read_text(encoding="utf-8")) or {}
            url = str(raw.get("server_url") or DEFAULT_SERVER)
        preflight_msa_server(url)

    msa_json = out_dir / "query_msa.json"
    if msa_json.is_file() and not force:
        logger.info("reusing %s", msa_json)
    else:
        msa_json = run_align_msa_server(query_json, out_dir, settings_yaml=settings)

    payload = json.loads(msa_json.read_text(encoding="utf-8"))
    # find_colabfold_a3m is hardcoded to TM_0287v2; search this query id.
    msa_path = _find_msa_path(out_dir, payload, test_case)
    if msa_path.suffix == ".npz":
        n = count_colabfold_npz_rows(msa_path)
    else:
        n = count_a3m_sequences(msa_path)
    logger.info("ColabFold MSA %s n_sequences=%d", msa_path, n)
    shallow = n < int(min_rows)
    if shallow:
        msg = (
            f"{msa_path} has {n} sequences; paper redraw wants >= {min_rows}. "
            "Keeping the ColabFold MSA (some membrane targets are genuinely shallow)."
        )
        if strict_min_rows:
            raise SystemExit(msg)
        logger.warning(msg)
    return {
        "target_id": test_case,
        "msa": str(msa_path),
        "n_sequences": n,
        "query_msa": str(msa_json),
        "shallow": shallow,
    }


def _find_msa_path(out_dir: Path, query_msa: dict, test_case: str) -> Path:
    try:
        return find_colabfold_a3m(out_dir, {"queries": { "TM_0287v2": (query_msa.get("queries") or {}).get(test_case, {}) }})
    except FileNotFoundError:
        pass
    for chain in (query_msa.get("queries") or {}).get(test_case, {}).get("chains") or []:
        raw = chain.get("main_msa_file_paths") or []
        if isinstance(raw, str):
            raw = [raw]
        for item in raw:
            path = Path(item)
            if path.is_file():
                return path.resolve()
    found = sorted(out_dir.glob("**/colabfold_main.a3m")) + sorted(out_dir.glob("**/*colabfold*.npz"))
    if found:
        return found[0].resolve()
    raise FileNotFoundError(f"no ColabFold MSA under {out_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--test-case", action="append", dest="test_cases")
    p.add_argument("--all-others", action="store_true", help="The 14 proteins besides TM_0287v2")
    p.add_argument("--all", action="store_true", help="All 15 membrane proteins")
    p.add_argument("--min-rows", type=int, default=MIN_ROWS_FOR_REDRAW)
    p.add_argument(
        "--strict-min-rows",
        action="store_true",
        help="Abort a protein if ColabFold returns fewer than --min-rows (TM_0287v2 paper gate).",
    )
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--msa-settings-yaml", type=Path, default=None)
    p.add_argument("--write-query-only", action="store_true")
    return p.parse_args(argv)


def selected_cases(args: argparse.Namespace, root: Path) -> list[str]:
    if args.all:
        return list(membrane_test_cases(root))
    if args.all_others:
        return list(other_membrane_test_cases(root))
    if args.test_cases:
        return list(args.test_cases)
    raise SystemExit("pass --test-case NAME, --all-others, or --all")


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    root = (args.root or repo_root()).resolve()
    results = []
    for tid in selected_cases(args, root):
        results.append(
            fetch_one(
                root,
                tid,
                min_rows=int(args.min_rows),
                force=bool(args.force),
                skip_preflight=bool(args.skip_preflight),
                settings_yaml=args.msa_settings_yaml,
                write_query_only=bool(args.write_query_only),
                strict_min_rows=bool(args.strict_min_rows),
            )
        )
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Fetch a real ColabFold MSA into the ``msa:`` path of a Boltz YAML.

Use this *before* Boltz prep. A query-only stub at ``msa:`` disables the MSA
server — Boltz will load the file and never call ColabFold.

Examples
--------
  pixi run python scripts/fetch_boltz_msa_server.py \\
      --boltz-yaml data/boltz_yamls/pilot/eftu_cryptic.yaml

  pixi run python scripts/fetch_boltz_msa_server.py \\
      --boltz-yaml data/boltz_yamls/pilot/src_dfg.yaml \\
      --boltz-yaml data/boltz_yamls/trypsin/benzamidine.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

from tps_cofolding.data.msa_fetch import (
    DEFAULT_MSA_SERVER_URL,
    MIN_REAL_MSA_SEQUENCES,
    fetch_colabfold_msa,
    is_stub_msa,
    msa_path_from_boltz_yaml,
)
from tps_cofolding.paths import repo_root


def _parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--boltz-yaml",
        type=Path,
        action="append",
        required=True,
        help="Boltz input YAML (repeatable)",
    )
    p.add_argument("--host-url", default=DEFAULT_MSA_SERVER_URL)
    p.add_argument("--min-sequences", type=int, default=MIN_REAL_MSA_SEQUENCES)
    p.add_argument(
        "--force",
        action="store_true",
        help="Re-fetch even if a non-stub MSA already exists",
    )
    return p.parse_args()


def main() -> int:
    args = _parse_args()
    root = repo_root()
    for raw in args.boltz_yaml:
        yaml_path = raw if raw.is_absolute() else root / raw
        if not yaml_path.is_file():
            raise FileNotFoundError(yaml_path)
        seq, msa_path = msa_path_from_boltz_yaml(yaml_path, repo_root=root)
        if not args.force and not is_stub_msa(msa_path, min_sequences=args.min_sequences):
            print(f"[skip] real MSA already present: {msa_path}")
            continue
        work = msa_path.parent / "_fetch_work"
        print(f"[fetch] {yaml_path.name}: seq_len={len(seq)} -> {msa_path}")
        n = fetch_colabfold_msa(
            seq,
            msa_path,
            work_dir=work,
            host_url=str(args.host_url),
            min_sequences=int(args.min_sequences),
        )
        print(f"[ok] wrote {msa_path} n_sequences={n}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

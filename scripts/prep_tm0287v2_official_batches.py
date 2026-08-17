#!/usr/bin/env python3
"""Build official ConforNets membrane batches for TM_0287v2 from a local AF2 a3m.

Copies membrane assets to a scratch tree (does not mutate git assets), writes
``query.json`` / ``query_msa.json`` pointing at the UniRef30 a3m, and optionally
runs ``confornet.preprocess.save_batches``. Never calls ColabFold.
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

TARGET_ID = "TM_0287v2"
STATE_REFS = ("4Q4A_B", "6QV1_B")
DEFAULT_ASSETS = Path("/scratch/mh7373/confornet_assets")
A3M_CANDIDATES = (
    Path(
        "/scratch/mh7373/worktrees/tps-cofolding-ladder-of3p-fes"
        "/cache/of3p_msa/confornets/TM_0287v2/main/bfd_uniref_hits.a3m"
    ),
    Path(
        "/scratch/mh7373/tps-cofolding"
        "/cache/of3p_msa/confornets/TM_0287v2/main/bfd_uniref_hits.a3m"
    ),
)


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def ensure_usalign(root: Path) -> Path | None:
    """Copy the compiled USalign binary into this checkout if missing."""
    dest = root / "third_party" / "confornets" / "packages" / "USalign"
    if dest.is_file() and dest.stat().st_size > 1000:
        return dest
    candidates = (
        Path("/scratch/mh7373/tps-cofolding/third_party/confornets/packages/USalign"),
        root.parent.parent / "tps-cofolding" / "third_party" / "confornets" / "packages" / "USalign",
    )
    dest.parent.mkdir(parents=True, exist_ok=True)
    for src in candidates:
        if src.is_file() and src.stat().st_size > 1000:
            shutil.copy2(src, dest)
            dest.chmod(0o755)
            logger.info("copied USalign %s -> %s", src, dest)
            return dest
    logger.warning("USalign binary not found; official evaluate.py will fail until it is compiled")
    return None


def resolve_a3m(explicit: Path | None, root: Path) -> Path:
    if explicit is not None:
        path = explicit.expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"TM_0287v2 a3m not found: {path}")
        return path.resolve()
    candidates = [
        root / "cache" / "of3p_msa" / "confornets" / TARGET_ID / "main" / "bfd_uniref_hits.a3m",
        *A3M_CANDIDATES,
    ]
    for path in candidates:
        if path.is_file() and path.stat().st_size > 1024:
            return path.resolve()
    raise FileNotFoundError(
        "TM_0287v2 UniRef30 a3m not found. Pass --a3m. Looked at:\n"
        + "\n".join(f"  {p}" for p in candidates)
    )


def load_source_query(root: Path) -> dict[str, Any]:
    src = (
        root
        / "third_party"
        / "confornets"
        / "assets"
        / "membrane"
        / "test_cases"
        / TARGET_ID
        / "query"
        / f"{TARGET_ID}.json"
    )
    if not src.is_file():
        raise FileNotFoundError(f"missing official query {src}")
    return json.loads(src.read_text(encoding="utf-8"))


def sequence_from_query(payload: dict[str, Any]) -> str:
    for chain in payload.get("chains") or []:
        seq = chain.get("sequence")
        if seq:
            return str(seq)
    raise ValueError("official TM_0287v2 query has no protein sequence")


def build_query_msa(sequence: str, a3m: Path) -> dict[str, Any]:
    """OF3 inference-query payload after MSA, for ``save_batches``."""
    return {
        "seeds": [42],
        "queries": {
            TARGET_ID: {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["A"],
                        "sequence": sequence,
                        "main_msa_file_paths": [str(a3m)],
                    }
                ],
                "use_msas": True,
            }
        },
    }


def stage_membrane_assets(root: Path, assets_dir: Path) -> Path:
    """Copy TM_0287v2-only membrane assets + config.yaml into ``assets_dir``."""
    src_assets = root / "third_party" / "confornets" / "assets"
    src_tc = src_assets / "membrane" / "test_cases" / TARGET_ID
    if not src_tc.is_dir():
        raise FileNotFoundError(f"missing official test case {src_tc}")
    dest_mem = assets_dir / "membrane"
    dest_tc = dest_mem / "test_cases" / TARGET_ID
    dest_tc.parent.mkdir(parents=True, exist_ok=True)
    if dest_tc.exists():
        shutil.rmtree(dest_tc)
    shutil.copytree(src_tc, dest_tc)
    (dest_mem / "references.csv").write_text(
        "test_case,pdbidchain_i,pdbidchain_j\n"
        f"{TARGET_ID},{STATE_REFS[0]},{STATE_REFS[1]}\n",
        encoding="utf-8",
    )
    shutil.copy2(src_assets / "config.yaml", assets_dir / "config.yaml")
    return dest_mem


def write_query_files(dest_mem: Path, sequence: str, a3m: Path) -> tuple[Path, Path]:
    query = {"seeds": [42], "queries": {TARGET_ID: load_source_query_from_staged(dest_mem)}}
    query_path = dest_mem / "query.json"
    query_path.write_text(json.dumps(query, indent=2) + "\n", encoding="utf-8")
    msa_payload = build_query_msa(sequence, a3m)
    msa_path = dest_mem / "query_msa.json"
    msa_path.write_text(json.dumps(msa_payload, indent=2) + "\n", encoding="utf-8")
    return query_path, msa_path


def load_source_query_from_staged(dest_mem: Path) -> dict[str, Any]:
    src = dest_mem / "test_cases" / TARGET_ID / "query" / f"{TARGET_ID}.json"
    return json.loads(src.read_text(encoding="utf-8"))


def featurize_batches(query_msa: Path, batch_dir: Path, confornets_root: Path) -> Path:
    if str(confornets_root) not in sys.path:
        sys.path.insert(0, str(confornets_root))
    from confornet.preprocess import save_batches

    save_batches(query_msa, batch_dir)
    out = batch_dir / f"{TARGET_ID}.pt"
    if not out.is_file():
        raise RuntimeError(f"save_batches did not write {out}")
    return out


def verify_batch(batch_path: Path, confornets_root: Path) -> None:
    if str(confornets_root) not in sys.path:
        sys.path.insert(0, str(confornets_root))
    import torch

    from confornet.data import PredictionQuery

    query = PredictionQuery.from_batch_file(batch_path, device=torch.device("cpu"))
    if not query.sequence:
        raise RuntimeError(f"{batch_path} loaded with empty sequence")
    logger.info("loaded %s sequence_len=%d", batch_path, len(query.sequence))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=None, help="Repository root")
    p.add_argument(
        "--assets-dir",
        type=Path,
        default=DEFAULT_ASSETS,
        help="Scratch ConforNets assets-dir (not the git tree)",
    )
    p.add_argument("--a3m", type=Path, default=None, help="UniRef30 a3m for TM_0287v2")
    p.add_argument(
        "--skip-featurize",
        action="store_true",
        help="Write query_msa.json only; do not run OF3 save_batches",
    )
    p.add_argument(
        "--skip-verify",
        action="store_true",
        help="Do not load the written .pt with PredictionQuery",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    root = (args.root or repo_root()).resolve()
    assets_dir = args.assets_dir.resolve()
    a3m = resolve_a3m(args.a3m, root)
    if a3m.suffix.lower() != ".a3m":
        raise SystemExit(f"refusing non-a3m MSA {a3m}; do not pass Stockholm files")
    src_query = load_source_query(root)
    sequence = sequence_from_query(src_query)
    dest_mem = stage_membrane_assets(root, assets_dir)
    ensure_usalign(root)
    query_path, msa_path = write_query_files(dest_mem, sequence, a3m)
    logger.info("wrote %s and %s (a3m=%s)", query_path, msa_path, a3m)
    if args.skip_featurize:
        return 0
    confornets_root = root / "third_party" / "confornets"
    batch_path = featurize_batches(msa_path, dest_mem / "batch", confornets_root)
    logger.info("wrote %s", batch_path)
    if not args.skip_verify:
        verify_batch(batch_path, confornets_root)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

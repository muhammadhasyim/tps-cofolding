#!/usr/bin/env python3
"""Prepare MSAs for the TM_0287v2 transfer ladder and wire OF3p queries.

Default ``--backend local-af2`` searches Greene's shared AlphaFold2
databases with jackhmmer/hhblits (all I/O on $SCRATCH). The old
``colabfold-api`` path remains for ``align-msa-server``.

Each rung writes ``cache/of3p_msa/confornets/<id>/`` and patches
``data/of3p_queries/confornets/<id>.json`` with ``use_msas: true`` and
``main_msa_file_paths``.
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import subprocess
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from tps_cofolding.evaluation.confornet_transfer_ladder import load_ladder
from tps_cofolding.paths import repo_root

logger = logging.getLogger(__name__)

LADDER_IDS = (
    "TM_0287v2",
    "TT_C0976",
    "CYME_CMD148C_out",
    "wlaB_out",
    "P60338",
)


def _of3p_query_path(root: Path, tid: str) -> Path:
    return root / "data" / "of3p_queries" / "confornets" / f"{tid}.json"


def _msa_dir(root: Path, tid: str) -> Path:
    return root / "cache" / "of3p_msa" / "confornets" / tid


def _sequence_from_query_payload(payload: dict[str, Any], tid: str) -> str:
    query = (payload.get("queries") or {}).get(tid) or payload
    for chain in query.get("chains") or []:
        seq = chain.get("sequence")
        if seq:
            return str(seq)
    raise ValueError(f"no protein sequence for {tid}")


def load_rung_sequence(root: Path, tid: str, fallback_query: str) -> str:
    of3p = _of3p_query_path(root, tid)
    if of3p.is_file():
        return _sequence_from_query_payload(
            json.loads(of3p.read_text(encoding="utf-8")), tid
        )
    src = root / fallback_query
    if not src.is_file():
        raise FileNotFoundError(f"missing query for {tid}: {of3p} and {src}")
    return _sequence_from_query_payload(
        {"queries": {tid: json.loads(src.read_text(encoding="utf-8"))}}, tid
    )


def build_align_query(tid: str, sequence: str) -> dict[str, Any]:
    return {
        "seeds": [42],
        "queries": {
            tid: {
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


def _repo_rel(root: Path, path: Path) -> str:
    resolved = path.resolve()
    try:
        return str(resolved.relative_to(root.resolve()))
    except ValueError:
        return str(resolved)


def _relativize_msa_paths(root: Path, value: Any) -> Any:
    if isinstance(value, list):
        return [_relativize_msa_paths(root, v) for v in value]
    if isinstance(value, str) and value:
        return _repo_rel(root, Path(value))
    return value


def extract_main_msa_paths(root: Path, query_msa: dict[str, Any], tid: str) -> list[str]:
    query = (query_msa.get("queries") or {}).get(tid) or {}
    paths: list[str] = []
    for chain in query.get("chains") or []:
        raw = chain.get("main_msa_file_paths") or []
        if isinstance(raw, str):
            raw = [raw]
        for item in raw:
            rel = _relativize_msa_paths(root, item)
            if rel:
                paths.append(str(rel))
    if not paths:
        raise RuntimeError(f"{tid}: align-msa-server returned no main_msa_file_paths")
    return paths


def write_of3p_query(root: Path, tid: str, sequence: str, msa_paths: list[str]) -> Path:
    dest = _of3p_query_path(root, tid)
    dest.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "seeds": [42],
        "queries": {
            tid: {
                "chains": [
                    {
                        "molecule_type": "protein",
                        "chain_ids": ["A"],
                        "sequence": sequence,
                        "main_msa_file_paths": msa_paths,
                    }
                ],
                "use_msas": True,
            }
        },
    }
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest


def preflight_msa_server(server_url: str, *, timeout: float = 8.0) -> None:
    parsed = urlparse(server_url)
    host = parsed.hostname
    if not host:
        raise SystemExit(f"invalid MSA server URL: {server_url}")
    port = int(parsed.port or (443 if parsed.scheme == "https" else 80))
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return
    except OSError as exc:
        raise SystemExit(
            f"Cannot reach OpenFold3 MSA server {server_url} ({host}:{port}): {exc}. "
            "Run on a node that can reach the ColabFold API, or pass "
            "--msa-settings-yaml with a reachable server_url."
        ) from exc


def _server_url_from_settings(settings_yaml: Path | None) -> str:
    if settings_yaml is None:
        return "https://api.colabfold.com"
    import yaml

    raw = yaml.safe_load(settings_yaml.read_text(encoding="utf-8")) or {}
    return str(raw.get("server_url") or "https://api.colabfold.com")


def run_align_msa_server(
    query_json: Path,
    output_dir: Path,
    *,
    settings_yaml: Path | None = None,
) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "openfold3.run_openfold",
        "align-msa-server",
        "--query_json",
        str(query_json),
        "--output_dir",
        str(output_dir),
    ]
    if settings_yaml is not None:
        cmd.extend(["--msa-computation-settings-yaml", str(settings_yaml)])
    logger.info("running %s", " ".join(cmd))
    subprocess.run(cmd, check=True)
    out = output_dir / "query_msa.json"
    if not out.is_file():
        raise RuntimeError(f"align-msa-server did not write {out}")
    return out


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rungs", nargs="*", default=None, help="Subset of target_ids")
    parser.add_argument(
        "--backend",
        choices=("local-af2", "colabfold-api"),
        default="local-af2",
        help="local-af2 uses Greene AF2 DBs on $SCRATCH; colabfold-api is the old server path",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run the MSA search even if outputs already exist",
    )
    parser.add_argument(
        "--write-query-only",
        action="store_true",
        help="Write per-rung align query JSON and exit (no server call)",
    )
    parser.add_argument(
        "--msa-settings-yaml",
        type=Path,
        default=None,
        help="OpenFold3 MsaComputationSettings YAML (server_url, file format)",
    )
    parser.add_argument(
        "--skip-preflight",
        action="store_true",
        help="Do not TCP-check the ColabFold server before align-msa-server",
    )
    args = parser.parse_args()

    root = repo_root()
    if args.backend == "local-af2" and not args.write_query_only:
        from scripts.search_ladder_of3p_msa_af2 import search_rung

        wanted = set(args.rungs) if args.rungs else set(LADDER_IDS)
        rungs = [r for r in load_ladder() if r.target_id in wanted]
        if not rungs:
            raise SystemExit("no rungs selected")
        for rung in rungs:
            search_rung(root, rung.target_id, force=bool(args.force))
        return 0

    settings = args.msa_settings_yaml
    if settings is not None and not settings.is_absolute():
        settings = (root / settings).resolve()
    if not args.write_query_only and not args.skip_preflight:
        preflight_msa_server(_server_url_from_settings(settings))
    wanted = set(args.rungs) if args.rungs else set(LADDER_IDS)
    rungs = [r for r in load_ladder() if r.target_id in wanted]
    if not rungs:
        raise SystemExit("no rungs selected")

    for rung in rungs:
        tid = rung.target_id
        seq = load_rung_sequence(root, tid, rung.query_json)
        out_dir = _msa_dir(root, tid)
        out_dir.mkdir(parents=True, exist_ok=True)
        align_query = out_dir / "query.json"
        align_query.write_text(
            json.dumps(build_align_query(tid, seq), indent=2) + "\n", encoding="utf-8"
        )
        logger.info("%s seq_len=%d query=%s", tid, len(seq), align_query)
        if args.write_query_only:
            continue

        msa_json = out_dir / "query_msa.json"
        if msa_json.is_file() and not args.force:
            logger.info("%s: reusing %s", tid, msa_json)
        else:
            msa_json = run_align_msa_server(
                align_query, out_dir, settings_yaml=settings
            )

        payload = json.loads(msa_json.read_text(encoding="utf-8"))
        paths = extract_main_msa_paths(root, payload, tid)
        dest = write_of3p_query(root, tid, seq, paths)
        logger.info("%s: wrote %s with %d MSA path(s)", tid, dest, len(paths))
        for p in paths:
            exists = (root / p).exists() if not Path(p).is_absolute() else Path(p).exists()
            logger.info("  %s exists=%s", p, exists)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

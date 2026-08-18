#!/usr/bin/env python3
"""Fetch the official ColabFold MSA for TM_0287v2 via align-msa-server.

This is the ConforNets preprocess path (openfold3.run_openfold align-msa-server),
not the local AF2 jackhmmer/hhblits a3m. Writes

    cache/of3p_msa/confornets/TM_0287v2/query_msa.json

and the ColabFold a3m under that tree. Refuses to finish if the main a3m has
fewer than --min-rows sequences (default 1024), because OF3's default embedder
subsamples 1024 rows and a shallower MSA makes the paper redraw a no-op.
"""

from __future__ import annotations

import argparse
import json
import logging
import socket
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

from scripts.prep_tm0287v2_official_batches import (
    TARGET_ID,
    count_a3m_sequences,
    count_colabfold_npz_rows,
    load_source_query,
    repo_root,
    sequence_from_query,
)

logger = logging.getLogger(__name__)

DEFAULT_SERVER = "https://api.colabfold.com"
MIN_ROWS_FOR_REDRAW = 1024


def msa_cache_dir(root: Path) -> Path:
    return root / "cache" / "of3p_msa" / "confornets" / TARGET_ID


def build_align_query(sequence: str) -> dict:
    return {
        "seeds": [42],
        "queries": {
            TARGET_ID: {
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
            f"Cannot reach ColabFold MSA server {server_url} ({host}:{port}): {exc}"
        ) from exc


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


def find_colabfold_a3m(out_dir: Path, query_msa: dict) -> Path:
    for chain in (query_msa.get("queries") or {}).get(TARGET_ID, {}).get("chains") or []:
        raw = chain.get("main_msa_file_paths") or []
        if isinstance(raw, str):
            raw = [raw]
        for item in raw:
            path = Path(item)
            if not path.is_absolute():
                path = (out_dir / path).resolve()
                if not path.is_file():
                    path = Path(item)
                    if not path.is_absolute():
                        path = (Path.cwd() / item).resolve()
            if path.is_file():
                return path
    found = sorted(out_dir.glob("**/colabfold_main.a3m"))
    if found:
        return found[0].resolve()
    raise FileNotFoundError(f"no ColabFold a3m under {out_dir}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=None)
    p.add_argument("--min-rows", type=int, default=MIN_ROWS_FOR_REDRAW)
    p.add_argument("--force", action="store_true")
    p.add_argument("--skip-preflight", action="store_true")
    p.add_argument("--msa-settings-yaml", type=Path, default=None)
    p.add_argument(
        "--write-query-only",
        action="store_true",
        help="Write query.json and exit (no server call)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    args = parse_args(argv)
    root = (args.root or repo_root()).resolve()
    sequence = sequence_from_query(load_source_query(root))
    out_dir = msa_cache_dir(root)
    out_dir.mkdir(parents=True, exist_ok=True)
    query_json = out_dir / "query.json"
    query_json.write_text(
        json.dumps(build_align_query(sequence), indent=2) + "\n",
        encoding="utf-8",
    )
    logger.info("%s seq_len=%d query=%s", TARGET_ID, len(sequence), query_json)
    if args.write_query_only:
        return 0

    settings = args.msa_settings_yaml
    if settings is not None and not settings.is_absolute():
        settings = (root / settings).resolve()
    if not args.skip_preflight:
        url = DEFAULT_SERVER
        if settings is not None:
            import yaml

            raw = yaml.safe_load(settings.read_text(encoding="utf-8")) or {}
            url = str(raw.get("server_url") or DEFAULT_SERVER)
        preflight_msa_server(url)

    msa_json = out_dir / "query_msa.json"
    if msa_json.is_file() and not args.force:
        logger.info("reusing %s", msa_json)
    else:
        msa_json = run_align_msa_server(query_json, out_dir, settings_yaml=settings)

    payload = json.loads(msa_json.read_text(encoding="utf-8"))
    msa_path = find_colabfold_a3m(out_dir, payload)
    if msa_path.suffix == ".npz":
        n = count_colabfold_npz_rows(msa_path)
    else:
        n = count_a3m_sequences(msa_path)
    logger.info("ColabFold MSA %s n_sequences=%d", msa_path, n)
    if n < int(args.min_rows):
        raise SystemExit(
            f"{msa_path} has {n} sequences; need >= {args.min_rows} for 1024-row redraw"
        )
    print(json.dumps({"target_id": TARGET_ID, "msa": str(msa_path), "n_sequences": n}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

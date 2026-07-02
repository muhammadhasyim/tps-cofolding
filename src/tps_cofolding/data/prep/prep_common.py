"""Shared helpers for the source-agnostic prep pipeline."""

from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()

# Small molecules to exclude from ligand export (water, ions, crystallographic agents).
EXCLUDE_CCD = frozenset(
    [
        "HOH", "WAT", "H2O",
        "SO4", "PO4", "EDO", "GOL", "PEG", "MPD",
        "MG", "CA", "NA", "ZN", "CL", "K", "MN", "FE",
        "CU", "NI", "CO", "IOD", "BR",
        "ACT", "ACE", "TRS", "MES", "HEPES", "DTT",
        "BME", "TCE", "DMS", "DMF",
        "FMT", "EPE", "PGE", "BOG",
    ]
)

RCSB_PDB_URL = "https://files.rcsb.org/download/{pdb_id}.pdb"
RCSB_FASTA_URL = "https://www.rcsb.org/fasta/entry/{pdb_id}"
RCSB_REST_ENTRY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}"
RCSB_NONPOLY_URL = "https://data.rcsb.org/rest/v1/core/entry/{pdb_id}/nonpolymer_entity"


def resolve_path(path: Path | str, *, base: Path | None = None) -> Path:
    """Resolve *path* relative to *base* (default: repo root)."""
    p = Path(path).expanduser()
    if p.is_absolute():
        return p.resolve()
    root = base if base is not None else REPO_ROOT
    return (root / p).resolve()


def load_manifest_records(
    manifest_path: Path,
    *,
    only: set[str] | None = None,
    limit: int | None = None,
    shard_id: int | None = None,
    n_shards: int | None = None,
) -> list[dict[str, Any]]:
    """Load and optionally filter manifest JSON records."""
    raw = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError(
            f"manifest must be a JSON array, got {type(raw).__name__}"
        )
    records: list[dict[str, Any]] = [
        r for r in raw if isinstance(r, dict) and r.get("name")
    ]
    if shard_id is not None and n_shards is not None:
        if n_shards <= 0:
            raise ValueError("n_shards must be positive")
        records = records[shard_id :: n_shards]
    if only:
        records = [r for r in records if str(r.get("name", "")) in only]
    if limit is not None:
        records = records[: max(0, int(limit))]
    return records


def fetch_url(url: str, *, retries: int = 3, delay: float = 1.0) -> str | None:
    """Fetch URL text with retries; return None on 404 or persistent failure."""
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                return None
            logger.debug("HTTP %d for %s (attempt %d)", exc.code, url, attempt + 1)
        except Exception as exc:
            logger.debug("Fetch error %s: %s (attempt %d)", url, exc, attempt + 1)
        time.sleep(delay * (attempt + 1))
    return None


def download_file_resumable(
    url: str,
    dest: Path,
    *,
    chunk_size: int = 1 << 20,
    timeout_s: float = 60.0,
    retries: int = 3,
) -> Path:
    """Download *url* to *dest* with HTTP Range resume support."""
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    existing = dest.stat().st_size if dest.is_file() else 0

    for attempt in range(retries):
        req = urllib.request.Request(url)
        if existing > 0:
            req.add_header("Range", f"bytes={existing}-")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                mode = "ab" if existing > 0 and resp.status == 206 else "wb"
                if mode == "wb":
                    existing = 0
                with dest.open(mode) as fh:
                    while True:
                        chunk = resp.read(chunk_size)
                        if not chunk:
                            break
                        fh.write(chunk)
            if dest.stat().st_size > 0:
                return dest
        except Exception as exc:
            logger.debug("Download attempt %d failed for %s: %s", attempt + 1, url, exc)
            time.sleep(1.0 * (attempt + 1))
    raise RuntimeError(f"Failed to download {url} -> {dest}")


def parse_fasta(text: str) -> list[dict[str, str]]:
    """Parse multi-entry FASTA into list of {header, sequence, entity_type}."""
    records: list[dict[str, str]] = []
    header: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        line = line.strip()
        if line.startswith(">"):
            if header is not None:
                records.append(_fasta_record(header, "".join(lines)))
            header, lines = line[1:], []
        elif line:
            lines.append(line)
    if header is not None:
        records.append(_fasta_record(header, "".join(lines)))
    return records


def _fasta_record(header: str, sequence: str) -> dict[str, str]:
    """Infer entity type from RCSB FASTA header."""
    header_lower = header.lower()
    if "dna" in header_lower:
        entity_type = "dna"
    elif "rna" in header_lower:
        entity_type = "rna"
    else:
        entity_type = "protein"
    return {"header": header, "sequence": sequence, "entity_type": entity_type}


def parse_a3m_records(text: str) -> list[tuple[str, str]]:
    """Parse .a3m text into list of (header, sequence) pairs."""
    records: list[tuple[str, str]] = []
    header: str | None = None
    lines: list[str] = []
    for line in text.splitlines():
        line = line.rstrip()
        if line.startswith(">"):
            if header is not None:
                records.append((header, "".join(lines)))
            header = line[1:]
            lines = []
        elif line:
            lines.append(line)
    if header is not None:
        records.append((header, "".join(lines)))
    return records


def merge_a3m_files(a3m_paths: list[Path]) -> str:
    """Merge multiple .a3m files, deduplicating by sequence."""
    seen: set[str] = set()
    parts: list[str] = []
    for path in a3m_paths:
        if not path.is_file():
            continue
        for header, seq in parse_a3m_records(path.read_text(encoding="utf-8")):
            if seq in seen:
                continue
            seen.add(seq)
            parts.append(f">{header}\n{seq}")
    return "\n".join(parts) + ("\n" if parts else "")


def default_boltz_cache() -> Path:
    """Return BOLTZ_CACHE or ~/.boltz."""
    return Path(os.environ.get("BOLTZ_CACHE", str(Path.home() / ".boltz")))


__all__ = [
    "EXCLUDE_CCD",
    "REPO_ROOT",
    "RCSB_FASTA_URL",
    "RCSB_NONPOLY_URL",
    "RCSB_PDB_URL",
    "RCSB_REST_ENTRY_URL",
    "default_boltz_cache",
    "download_file_resumable",
    "fetch_url",
    "load_manifest_records",
    "merge_a3m_files",
    "parse_a3m_records",
    "parse_fasta",
    "resolve_path",
]

#!/usr/bin/env python3
"""Download torchmd-protein-thermodynamics datasets from pub.htmd.org (and optionally Zenodo).

All 12 benchmark proteins — Chignolin, Trp-cage, BBA, WW-domain, Villin, NTL9, BBL,
Protein B, Homeodomain, Protein G, a3D, and Lambda-repressor — are included in the URL
manifest at data/torchmd_protein_thermodynamics/url_manifest.json.

DISK WARNING
------------
The reference_md component alone exceeds 1 TB when Protein G's third part (~805 GB) is
included. A --max-total-bytes ceiling (default 950 GB) ensures that file is skipped
automatically on a 1 TB machine.

Downloads use HTTP Range resume, so interrupted transfers are safe to restart.

Usage
-----
    # Dry-run: show what would be downloaded and total byte estimate
    python scripts/download_torchmd_protein_thermodynamics.py --dry-run

    # Training arrays + CG trajectories only (no large reference MD)
    python scripts/download_torchmd_protein_thermodynamics.py --components training_npy cg

    # Reference MD for chignolin and trpcage only
    python scripts/download_torchmd_protein_thermodynamics.py \\
        --components reference_md --proteins chignolin trpcage

    # Everything that fits in 1 TB (auto-skips oversized files)
    python scripts/download_torchmd_protein_thermodynamics.py \\
        --components reference_md training_npy cg --max-total-bytes 950_000_000_000

    # Full download including mutants (long-running)
    python scripts/download_torchmd_protein_thermodynamics.py \\
        --components reference_md training_npy cg mutants \\
        --max-total-bytes 950_000_000_000

Reference
---------
    Husic B.E. et al. (2023). Nature Communications.
    GitHub: https://github.com/torchmd/torchmd-protein-thermodynamics
    Zenodo: https://zenodo.org/records/8155343
    Datasets README: https://raw.githubusercontent.com/torchmd/torchmd-protein-thermodynamics/main/Datasets/README.md
"""

from __future__ import annotations

import argparse
import json
import logging
import shutil
import socket
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(levelname)-8s  %(message)s")
log = logging.getLogger(__name__)

_REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()
_URL_MANIFEST = _REPO_ROOT / "data" / "torchmd_protein_thermodynamics" / "url_manifest.json"
_DEFAULT_OUT = _REPO_ROOT / "data" / "torchmd_protein_thermodynamics"

# Component → subdir within the output directory
_COMPONENT_SUBDIR: dict[str, str] = {
    "zenodo": "zenodo",
    "reference_md": "reference_trajectories",
    "training_npy": "training_data",
    "cg": "cg_trajectories",
    "mutants": "mutants",
}

# Default byte ceiling — ~950 GB — keeps a 1 TB disk safe and skips Protein G part 3
_DEFAULT_MAX_BYTES: int = 950_000_000_000

# Timeout per HTTP connection attempt (seconds)
_CONNECT_TIMEOUT = 30
# Read-chunk size for streaming downloads
_CHUNK = 8 * 1024 * 1024  # 8 MB
# User-Agent — pub.htmd.org blocks Python-urllib's default agent
_USER_AGENT = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _fmt_bytes(n: int | float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if abs(n) < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _make_request(url: str, extra_headers: dict[str, str] | None = None, method: str = "GET") -> urllib.request.Request:
    headers = {"User-Agent": _USER_AGENT}
    if extra_headers:
        headers.update(extra_headers)
    return urllib.request.Request(url, headers=headers, method=method)


def _head_content_length(url: str) -> int | None:
    """Return Content-Length from a HEAD request, or None on failure."""
    try:
        req = _make_request(url, method="HEAD")
        with urllib.request.urlopen(req, timeout=_CONNECT_TIMEOUT) as resp:
            cl = resp.headers.get("Content-Length")
            return int(cl) if cl is not None else None
    except Exception as exc:
        log.debug("HEAD %s failed: %s", url, exc)
        return None


def _download_with_resume(url: str, dest: Path, dry_run: bool = False) -> str:
    """Download url → dest with HTTP Range resume.

    Returns one of: 'skipped' (already complete), 'resumed', 'downloaded', 'dry_run'.
    Raises on non-recoverable errors.
    """
    if dry_run:
        return "dry_run"

    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")

    existing_bytes = tmp.stat().st_size if tmp.exists() else 0

    extra: dict[str, str] = {}
    if existing_bytes > 0:
        extra["Range"] = f"bytes={existing_bytes}-"
        log.info("  Resuming from byte %s", _fmt_bytes(existing_bytes))

    req = _make_request(url, extra_headers=extra)
    try:
        with urllib.request.urlopen(req, timeout=_CONNECT_TIMEOUT) as resp:
            status = resp.status
            total_from_header = resp.headers.get("Content-Length")
            total_remaining = int(total_from_header) if total_from_header else None

            mode = "ab" if (existing_bytes > 0 and status == 206) else "wb"
            if mode == "wb" and existing_bytes > 0:
                log.info("  Server does not support Range; restarting from scratch.")
                existing_bytes = 0

            downloaded = 0
            last_log = time.monotonic()
            with open(tmp, mode) as f:
                while True:
                    chunk = resp.read(_CHUNK)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    now = time.monotonic()
                    if now - last_log >= 30:
                        if total_remaining:
                            pct = 100 * downloaded / total_remaining
                            log.info(
                                "  Progress: %s / %s (%.0f%%)",
                                _fmt_bytes(existing_bytes + downloaded),
                                _fmt_bytes(existing_bytes + total_remaining),
                                pct,
                            )
                        else:
                            log.info("  Downloaded so far: %s", _fmt_bytes(existing_bytes + downloaded))
                        last_log = now

    except urllib.error.HTTPError as exc:
        if exc.code == 416:
            expected = _head_content_length(url)
            part_size = tmp.stat().st_size if tmp.is_file() else 0
            if expected is not None:
                if part_size >= expected:
                    log.info(
                        "  Server returned 416; .part file complete (%s).",
                        _fmt_bytes(part_size),
                    )
                    tmp.rename(dest)
                    return "skipped"
                if dest.is_file() and dest.stat().st_size >= expected:
                    log.info("  Server returned 416; destination already complete.")
                    if tmp.is_file():
                        tmp.unlink()
                    return "skipped"
                raise RuntimeError(
                    f"HTTP 416 for {url}: partial file has {_fmt_bytes(part_size)} "
                    f"but expected {_fmt_bytes(expected)}; refusing to mark complete."
                ) from exc
            if dest.is_file() and dest.stat().st_size > 0:
                log.info("  Server returned 416; using existing destination.")
                if tmp.is_file():
                    tmp.unlink()
                return "skipped"
            raise RuntimeError(
                f"HTTP 416 for {url} with no Content-Length and no complete destination."
            ) from exc
        raise

    tmp.rename(dest)
    action = "resumed" if (existing_bytes > 0 and status == 206) else "downloaded"
    log.info("  Done (%s, %s total).", action, _fmt_bytes(dest.stat().st_size))
    return action


# ---------------------------------------------------------------------------
# Manifest I/O
# ---------------------------------------------------------------------------

def _load_run_manifest(out_dir: Path) -> dict[str, Any]:
    path = out_dir / "manifest.json"
    if path.exists():
        with open(path) as f:
            return json.load(f)
    return {"files": {}}


def _save_run_manifest(out_dir: Path, manifest: dict[str, Any]) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / "manifest.json"
    with open(path, "w") as f:
        json.dump(manifest, f, indent=2)


def _mark_complete(manifest: dict, rel_path: str, url: str, size_bytes: int, action: str) -> None:
    manifest["files"][rel_path] = {
        "url": url,
        "size_bytes": size_bytes,
        "action": action,
        "completed_at": datetime.now(timezone.utc).isoformat(),
    }


# ---------------------------------------------------------------------------
# Core download logic
# ---------------------------------------------------------------------------

def _build_queue(
    url_data: dict,
    components: list[str],
    protein_filter: set[str] | None,
) -> list[dict]:
    """Return ordered list of download tasks from url_manifest.json."""
    queue: list[dict] = []
    for comp in components:
        entries = url_data.get(comp, [])
        for entry in entries:
            if protein_filter:
                protein = entry.get("protein")
                if protein not in protein_filter:
                    continue
            queue.append({**entry, "_component": comp})
    return queue


def _dest_for(entry: dict, out_dir: Path) -> Path:
    comp = entry["_component"]
    subdir = _COMPONENT_SUBDIR[comp]
    filename = entry["filename"]
    # For mutants, group by protein to avoid collisions
    if comp == "mutants" and entry.get("protein"):
        return out_dir / subdir / entry["protein"] / filename
    return out_dir / subdir / filename


def run_downloads(
    components: list[str],
    out_dir: Path,
    protein_filter: set[str] | None,
    max_total_bytes: int,
    dry_run: bool,
    preflight: bool,
) -> None:
    with open(_URL_MANIFEST) as f:
        url_data = json.load(f)

    queue = _build_queue(url_data, components, protein_filter)
    if not queue:
        log.warning("No entries matched the given components/proteins filter.")
        return

    run_manifest = _load_run_manifest(out_dir)
    already_done: set[str] = set(run_manifest["files"].keys())

    # Preflight: collect sizes
    total_queued_bytes = 0
    total_approx_bytes = 0
    rows: list[dict] = []

    for entry in queue:
        dest = _dest_for(entry, out_dir)
        rel = str(dest.relative_to(out_dir))

        approx = entry.get("size_bytes_approx", 0)

        # Use HEAD to get real Content-Length.
        # Always performed when not dry-run (needed to verify existing files).
        # In dry-run, only performed if preflight is requested.
        real_size: int | None = None
        if not dry_run or preflight:
            real_size = _head_content_length(entry["url"])

        # Already fully downloaded? Verify size against Content-Length when available.
        if dest.exists():
            local_size = dest.stat().st_size
            if real_size is not None:
                if local_size >= real_size:
                    # File is present and matches server size — skip it
                    if rel not in already_done:
                        _mark_complete(run_manifest, rel, entry["url"], local_size, "pre_existing")
                        _save_run_manifest(out_dir, run_manifest)
                        already_done.add(rel)
                    rows.append({**entry, "_dest": dest, "_rel": rel, "_skip": "already_complete", "_size": local_size})
                    continue
                else:
                    log.warning(
                        "INCOMPLETE: %s exists but is %s (expected %s) — will resume.",
                        dest.name, _fmt_bytes(local_size), _fmt_bytes(real_size),
                    )
                    # Fall through to download (resume logic will handle the .part file)
            elif rel in already_done:
                # No Content-Length available but manifest says it's done — trust manifest
                rows.append({**entry, "_dest": dest, "_rel": rel, "_skip": "already_complete", "_size": local_size})
                continue
            # else: file exists, no Content-Length, not in manifest — re-download to be safe

        size_for_budget = real_size if real_size is not None else approx
        rows.append({
            **entry,
            "_dest": dest,
            "_rel": rel,
            "_skip": None,
            "_size_approx": approx,
            "_size_real": real_size,
            "_size_for_budget": size_for_budget,
        })
        total_approx_bytes += approx
        total_queued_bytes += size_for_budget

    # Print table
    col_w = 45
    log.info("")
    log.info("%-*s  %-14s  %s", col_w, "File", "Size (approx)", "Status")
    log.info("-" * (col_w + 35))
    skipped_bytes = 0
    budget_bytes = 0

    for row in rows:
        skip_reason = row.get("_skip")
        if skip_reason == "already_complete":
            sz = _fmt_bytes(row["_size"])
            log.info("%-*s  %-14s  SKIP (complete)", col_w, row.get("filename", "?"), sz)
            skipped_bytes += row["_size"]
            continue

        approx = row.get("_size_approx", 0)
        note = row.get("note", "")
        note_str = f"  [{note}]" if note else ""
        log.info("%-*s  %-14s%s", col_w, row.get("filename", "?"), _fmt_bytes(approx), note_str)

    log.info("-" * (col_w + 35))
    log.info(
        "Total queued: %s (approx).  Already complete: %s.",
        _fmt_bytes(total_queued_bytes),
        _fmt_bytes(skipped_bytes),
    )

    if dry_run:
        log.info("--dry-run: no files downloaded.")
        return

    # Apply budget ceiling
    for row in rows:
        if row.get("_skip"):
            continue
        file_bytes = row.get("_size_for_budget", 0)
        if budget_bytes + file_bytes > max_total_bytes:
            log.warning(
                "SKIP (budget): %s  (%s would exceed limit of %s)",
                row.get("filename"),
                _fmt_bytes(file_bytes),
                _fmt_bytes(max_total_bytes),
            )
            row["_skip"] = "budget"
        else:
            budget_bytes += file_bytes

    # Download
    n_done = 0
    n_err = 0
    for row in rows:
        if row.get("_skip"):
            continue
        url = row["url"]
        dest: Path = row["_dest"]
        rel: str = row["_rel"]

        log.info("Downloading: %s", row.get("filename", url))
        log.info("  URL: %s", url)
        log.info("  Dest: %s", dest)

        try:
            action = _download_with_resume(url, dest, dry_run=False)
            size = dest.stat().st_size if dest.exists() else 0
            _mark_complete(run_manifest, rel, url, size, action)
            _save_run_manifest(out_dir, run_manifest)
            n_done += 1
        except KeyboardInterrupt:
            log.warning("Interrupted by user. Partial file retained; re-run to resume.")
            _save_run_manifest(out_dir, run_manifest)
            sys.exit(1)
        except Exception as exc:
            log.error("FAILED: %s — %s", row.get("filename"), exc)
            n_err += 1

    log.info("")
    log.info("Done. %d downloaded, %d errors.", n_done, n_err)
    if n_err:
        sys.exit(1)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument(
        "--components",
        nargs="+",
        choices=list(_COMPONENT_SUBDIR),
        default=["reference_md", "training_npy"],
        metavar="COMP",
        help=(
            "Data components to download. Choices: "
            + ", ".join(_COMPONENT_SUBDIR)
            + ". Default: reference_md training_npy."
        ),
    )
    p.add_argument(
        "--proteins",
        nargs="+",
        default=None,
        metavar="PROTEIN",
        help=(
            "Restrict to specific protein names as in url_manifest.json "
            "(e.g. chignolin trpcage bba). Default: all proteins."
        ),
    )
    p.add_argument(
        "--out",
        type=Path,
        default=_DEFAULT_OUT,
        help="Root output directory. Default: data/torchmd_protein_thermodynamics/.",
    )
    p.add_argument(
        "--max-total-bytes",
        type=lambda s: int(s.replace("_", "")),
        default=_DEFAULT_MAX_BYTES,
        help=(
            f"Hard ceiling on cumulative bytes to download in this run "
            f"(default: {_fmt_bytes(_DEFAULT_MAX_BYTES)}). Files exceeding the "
            "remaining budget are skipped with a warning."
        ),
    )
    p.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the download queue and byte totals; do not download anything.",
    )
    p.add_argument(
        "--no-preflight",
        action="store_true",
        help=(
            "Skip HEAD requests to resolve real Content-Length before downloading. "
            "Size estimates come from url_manifest.json instead (less accurate for budget)."
        ),
    )
    p.add_argument(
        "--verbose",
        action="store_true",
        help="Enable DEBUG-level logging.",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = _parse_args(argv)
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)

    if not _URL_MANIFEST.exists():
        log.error(
            "URL manifest not found at %s. "
            "It should be tracked in git; check your working tree.",
            _URL_MANIFEST,
        )
        sys.exit(1)

    protein_filter = set(args.proteins) if args.proteins else None

    log.info("torchmd-protein-thermodynamics downloader")
    log.info("  Components : %s", ", ".join(args.components))
    log.info("  Proteins   : %s", ", ".join(sorted(protein_filter)) if protein_filter else "all")
    log.info("  Out dir    : %s", args.out)
    log.info("  Budget     : %s", _fmt_bytes(args.max_total_bytes))
    log.info("  Dry-run    : %s", args.dry_run)
    log.info("")

    run_downloads(
        components=args.components,
        out_dir=args.out,
        protein_filter=protein_filter,
        max_total_bytes=args.max_total_bytes,
        dry_run=args.dry_run,
        preflight=not args.no_preflight,
    )


if __name__ == "__main__":
    main()

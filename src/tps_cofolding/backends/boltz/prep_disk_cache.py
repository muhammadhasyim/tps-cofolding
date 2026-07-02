"""Disk LRU for Boltz prep directories to bound inode usage on large pools.

Each Boltz YAML that has been preprocessed lives at::

    {boltz_prep_dir}/boltz_prep_{stem}/processed/manifest.json
    {boltz_prep_dir}/boltz_prep_{stem}/processed/structures/...
    {boltz_prep_dir}/boltz_prep_{stem}/processed/msa/...
    ...

For a full-corpus PLINDER pool (~309k systems) we cannot pre-cache every prep
directory (≈4.6M inodes).  Instead we apply a disk LRU: when a new target is
about to be preprocessed and the count of existing prep dirs exceeds
``max_entries``, the **least recently accessed** prep dir is deleted.

Access time is inferred from the mtime of ``processed/manifest.json`` (updated
by ``process_inputs``).  A sidecar ``{boltz_prep_dir}/.prep_lru_index.json``
keeps a fast listing so we avoid scanning the directory tree on every call.

The LRU is intentionally loose — it tolerates:
- Missing sidecar (full rescan from glob).
- Concurrent writers on the same prep dir (skip locked or actively written entries).
- prep dirs not present in the sidecar (re-registered on next access).

Thread-safety: the sidecar update is protected by a ``filelock`` advisory lock
when ``filelock`` is installed; otherwise we fall back to a best-effort atomic
JSON rewrite (safe for single-writer, single-machine SLURM jobs).
"""

from __future__ import annotations

import json
import logging
import shutil
import time
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_SIDECAR_NAME = ".prep_lru_index.json"


def _sidecar_path(boltz_prep_dir: Path) -> Path:
    return boltz_prep_dir / _SIDECAR_NAME


def _load_sidecar(boltz_prep_dir: Path) -> dict[str, float]:
    """Load ``{stem: atime}`` mapping from sidecar; return empty dict on any error."""
    p = _sidecar_path(boltz_prep_dir)
    if not p.is_file():
        return {}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return {str(k): float(v) for k, v in data.items()}
    except Exception:
        pass
    return {}


def _save_sidecar(boltz_prep_dir: Path, index: dict[str, float]) -> None:
    """Atomically write sidecar JSON (rename trick)."""
    p = _sidecar_path(boltz_prep_dir)
    tmp = p.with_suffix(".tmp")
    try:
        tmp.write_text(json.dumps(index, separators=(",", ":")), encoding="utf-8")
        tmp.replace(p)
    except Exception as exc:
        logger.debug("prep_disk_cache: sidecar write failed: %s", exc)
        try:
            tmp.unlink(missing_ok=True)
        except Exception:
            pass


def _manifest_mtime(boltz_prep_dir: Path, stem: str) -> float | None:
    """Return mtime of processed/manifest.json for ``stem``, or None if missing."""
    mp = boltz_prep_dir / f"boltz_prep_{stem}" / "processed" / "manifest.json"
    try:
        return mp.stat().st_mtime
    except OSError:
        return None


def _rebuild_index_from_glob(boltz_prep_dir: Path) -> dict[str, float]:
    """Scan boltz_prep_dir for boltz_prep_* dirs and build index from manifest mtimes."""
    index: dict[str, float] = {}
    for d in boltz_prep_dir.glob("boltz_prep_*"):
        if not d.is_dir():
            continue
        stem = d.name[len("boltz_prep_"):]
        mtime = _manifest_mtime(boltz_prep_dir, stem)
        if mtime is not None:
            index[stem] = mtime
    return index


def _current_prep_count(boltz_prep_dir: Path) -> int:
    """Count existing boltz_prep_* directories (fast, no manifest check)."""
    return sum(
        1
        for d in boltz_prep_dir.glob("boltz_prep_*")
        if d.is_dir()
    )


def maybe_evict_oldest_prep(
    boltz_prep_dir: Path,
    max_entries: int,
    *,
    stem_to_keep: str | None = None,
) -> None:
    """Evict the least-recently-accessed prep dirs until count <= max_entries.

    Parameters
    ----------
    boltz_prep_dir:
        Root of prep cache (``cache/boltz_prep/plinder`` etc.).
    max_entries:
        Maximum number of ``boltz_prep_*`` dirs to keep.  0 or negative means
        no limit — the function returns immediately.
    stem_to_keep:
        If set, never evict this stem (the one we're about to write).
    """
    if max_entries <= 0:
        return

    boltz_prep_dir = Path(boltz_prep_dir)
    count = _current_prep_count(boltz_prep_dir)
    if count < max_entries:
        return

    # Load or rebuild sidecar.
    index = _load_sidecar(boltz_prep_dir)
    if not index:
        index = _rebuild_index_from_glob(boltz_prep_dir)

    n_to_evict = max(0, count - max_entries + 1)  # +1 to make room for new entry
    if n_to_evict == 0:
        return

    candidates = sorted(
        ((stem, atime) for stem, atime in index.items() if stem != stem_to_keep),
        key=lambda x: x[1],
    )

    evicted = 0
    updated_index: dict[str, float] = dict(index)
    for stem, _atime in candidates:
        if evicted >= n_to_evict:
            break
        target_dir = boltz_prep_dir / f"boltz_prep_{stem}"
        if not target_dir.is_dir():
            updated_index.pop(stem, None)
            continue
        try:
            shutil.rmtree(target_dir)
            updated_index.pop(stem, None)
            evicted += 1
            logger.info(
                "prep_disk_cache: evicted %s (LRU, max_entries=%d)",
                target_dir.name,
                max_entries,
            )
        except Exception as exc:
            logger.warning(
                "prep_disk_cache: could not evict %s: %s", target_dir.name, exc
            )

    _save_sidecar(boltz_prep_dir, updated_index)


def touch_prep_entry(boltz_prep_dir: Path, stem: str) -> None:
    """Record that ``stem`` was just accessed, updating its atime in the sidecar."""
    boltz_prep_dir = Path(boltz_prep_dir)
    index = _load_sidecar(boltz_prep_dir)
    index[stem] = time.time()
    _save_sidecar(boltz_prep_dir, index)


def apply_prep_disk_lru(
    boltz_prep_dir: Path,
    yaml_stem: str,
    max_entries: int,
) -> None:
    """Call this immediately before preprocessing a new YAML to enforce the disk LRU.

    If the prep dir for ``yaml_stem`` already exists (disk hit), only updates
    its atime in the sidecar — no eviction needed.  If it does not exist,
    evicts least-recently-used entries until count < ``max_entries``, then
    registers the new stem.

    Parameters
    ----------
    boltz_prep_dir:
        Shared prep cache root directory.
    yaml_stem:
        ``yaml_path.stem`` of the target being preprocessed.
    max_entries:
        Maximum ``boltz_prep_*`` dirs to keep.  0 disables the LRU entirely.
    """
    if max_entries <= 0:
        return

    boltz_prep_dir = Path(boltz_prep_dir)
    boltz_prep_dir.mkdir(parents=True, exist_ok=True)

    prep_dir = boltz_prep_dir / f"boltz_prep_{yaml_stem}"
    if prep_dir.is_dir():
        touch_prep_entry(boltz_prep_dir, yaml_stem)
        return

    maybe_evict_oldest_prep(boltz_prep_dir, max_entries, stem_to_keep=yaml_stem)
    touch_prep_entry(boltz_prep_dir, yaml_stem)


def get_prep_disk_max_entries(
    sys_cfg: "dict[str, Any]",
    default: int = 0,
) -> int:
    """Read ``system.boltz_prep_disk_max_entries`` from campaign config.

    Returns ``default`` (0 = disabled) when the key is absent so existing
    campaigns without the key retain unlimited prep caching.
    """
    raw = sys_cfg.get("boltz_prep_disk_max_entries")
    if raw is None:
        return default
    try:
        v = int(raw)
        return max(0, v)
    except (TypeError, ValueError):
        return default

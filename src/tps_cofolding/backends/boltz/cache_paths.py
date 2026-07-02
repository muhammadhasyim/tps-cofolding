"""Boltz artifact locations (no heavy backend imports)."""

from __future__ import annotations

import os
from pathlib import Path


def default_boltz_cache_dir() -> Path:
    """Directory for Boltz checkpoints and ``mols/`` cache (Boltz-style layout).

    Resolution order:

    1. ``BOLTZ_CACHE`` if set (non-empty).
    2. ``<repo>/.cache/boltz`` via :func:`repo_boltz_cache_dir`.
    3. ``$SCRATCH/.boltz`` if ``SCRATCH`` is set (non-empty).

    Raises
    ------
    RuntimeError
        If no directory can be resolved.

    Returns
    -------
    pathlib.Path
        Absolute expanded path to the cache root.
    """
    from tps_cofolding.config.cache_paths import repo_boltz_cache_dir

    env = (os.environ.get("BOLTZ_CACHE") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    repo_default = repo_boltz_cache_dir()
    if repo_default.parent.exists():
        return repo_default
    scratch = (os.environ.get("SCRATCH") or "").strip()
    if scratch:
        return (Path(scratch).expanduser() / ".boltz").resolve()
    repo_default.mkdir(parents=True, exist_ok=True)
    return repo_default

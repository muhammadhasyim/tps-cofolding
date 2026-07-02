"""Repository-local cache path helpers."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path


def _detect_repo_root() -> Path:
    env = (
        os.environ.get("TPS_COFOLDING_REPO_ROOT")
        or os.environ.get("GENAI_TPS_REPO_ROOT")
        or ""
    ).strip()
    if env:
        return Path(env).expanduser().resolve()
    from tps_cofolding.paths import repo_root

    return repo_root()


@lru_cache(maxsize=1)
def repo_cache_root() -> Path:
    """Return durable cache root under the repo (override via ``TPS_COFOLDING_CACHE_ROOT``)."""
    override = (
        os.environ.get("TPS_COFOLDING_CACHE_ROOT")
        or os.environ.get("GENAI_TPS_CACHE_ROOT")
        or ""
    ).strip()
    if override:
        return Path(override).expanduser().resolve()
    return (_detect_repo_root() / ".cache").resolve()


def repo_boltz_cache_dir() -> Path:
    """Boltz artifact cache directory (``BOLTZ_CACHE`` when set, else repo default)."""
    env = (os.environ.get("BOLTZ_CACHE") or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (repo_cache_root() / "boltz").resolve()

"""Repository root resolution for tps-cofolding."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path


@lru_cache(maxsize=1)
def repo_root() -> Path:
    """Return the tps-cofolding repository root (parent of ``src/``)."""
    here = Path(__file__).resolve()
    # src/tps_cofolding/paths.py -> parents[2] == repo root
    return here.parents[2]


def resolve_repo_path(path: str | Path, *, root: Path | None = None) -> Path:
    """Resolve a repo-relative path."""
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    base = root if root is not None else repo_root()
    return (base / candidate).resolve()

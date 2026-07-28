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
    """Resolve a repo-relative path.

    Parameters
    ----------
    path
        Absolute or repo-relative path.
    root
        Optional repository root. Defaults to :func:`repo_root`.
    """
    candidate = Path(path).expanduser()
    if candidate.is_absolute():
        return candidate.resolve()
    base = root if root is not None else repo_root()
    return (base / candidate).resolve()


def coerce_repo_root(
    *,
    root: Path | str | None = None,
    repo_root: Path | str | None = None,
    repo_root_path: Path | str | None = None,
) -> Path | None:
    """Pick the first non-None legacy/canonical root kwarg (as ``Path``).

    Used by compatibility wrappers that historically accepted ``repo_root`` or
    ``repo_root_path`` instead of ``root``.
    """
    for value in (root, repo_root, repo_root_path):
        if value is not None:
            return Path(value)
    return None

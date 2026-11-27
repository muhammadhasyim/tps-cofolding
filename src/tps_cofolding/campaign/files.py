"""Where a file named in a run definition or on the command line is looked for, and where a run writes.

A relative path of an input is tried against, in this order,

1. the explicit root (``root=`` of the Python entry points, ``--root`` of the command line),
2. the current working directory,
3. the directory of the campaign file.

The first place where the path exists wins. An input that is nowhere raises :class:`FileNotFoundError` naming every
place tried and the key the path came from. A path that is written (outputs, caches) goes under the explicit root,
and under the working directory when there is none. Absolute paths, and paths starting with ``~``, are taken as
they are. Nothing here knows where the package is installed.

An entry point states the root and the campaign file once, for everything it calls::

    with files.use(root=root, campaign_file=campaign_yaml):
        topology = files.existing_path(study["topo_npz"], key="study.topo_npz")
"""
from __future__ import annotations

import contextlib
import os
from collections.abc import Iterator
from contextvars import ContextVar
from pathlib import Path

__all__ = ["candidate_path", "existing_path", "output_path", "search_dirs", "use"]

_ROOT: ContextVar[Path | None] = ContextVar("tps_cofolding_files_root", default=None)
_CAMPAIGN_FILE: ContextVar[Path | None] = ContextVar("tps_cofolding_campaign_file", default=None)


def _absolute(path: Path) -> Path:
    """``path`` made absolute against the working directory, ``..`` folded, symbolic links kept."""
    return Path(os.path.abspath(path.expanduser()))


@contextlib.contextmanager
def use(*, root: str | Path | None = None, campaign_file: str | Path | None = None) -> Iterator[None]:
    """State the explicit root and the campaign file for the code inside the block.

    ``None`` keeps what an enclosing block stated, so an entry point called by another one inherits its root.
    """
    tokens = []
    if root is not None:
        tokens.append((_ROOT, _ROOT.set(_absolute(Path(root)))))
    if campaign_file is not None:
        tokens.append((_CAMPAIGN_FILE, _CAMPAIGN_FILE.set(_absolute(Path(campaign_file)))))
    try:
        yield
    finally:
        for var, token in reversed(tokens):
            var.reset(token)


def _explicit_root(root: str | Path | None) -> Path | None:
    return _absolute(Path(root)) if root is not None else _ROOT.get()


def search_dirs(*, root: str | Path | None = None, campaign_file: str | Path | None = None) -> list[Path]:
    """The folders a relative input is tried against, in order: explicit root, working directory, campaign folder."""
    campaign = _absolute(Path(campaign_file)) if campaign_file is not None else _CAMPAIGN_FILE.get()
    dirs = [_explicit_root(root), Path.cwd(), campaign.parent if campaign is not None else None]
    out: list[Path] = []
    for d in dirs:
        if d is not None and d not in out:
            out.append(d)
    return out


def _candidates(path: str | Path, root: str | Path | None, campaign_file: str | Path | None) -> list[Path]:
    p = Path(str(path)).expanduser()
    if p.is_absolute():
        return [_absolute(p)]
    return [_absolute(d / p) for d in search_dirs(root=root, campaign_file=campaign_file)]


def existing_path(
    path: str | Path,
    *,
    key: str,
    root: str | Path | None = None,
    campaign_file: str | Path | None = None,
) -> Path:
    """The first place where the input ``path`` exists.

    ``key`` says where the path came from (``study.topo_npz``, ``--yaml``) and is named in the error.
    """
    tried = _candidates(path, root, campaign_file)
    for candidate in tried:
        if candidate.exists():
            return candidate
    places = "\n".join(f"  {c}" for c in tried)
    raise FileNotFoundError(
        f"{key}: {str(path)!r} does not exist. Tried:\n{places}\n"
        "A relative path is looked for under the explicit root (root= / --root), the working directory and the "
        "folder of the campaign file."
    )


def output_path(path: str | Path, *, root: str | Path | None = None) -> Path:
    """Where a path that is written goes: under the explicit root, else under the working directory."""
    p = Path(str(path)).expanduser()
    if p.is_absolute():
        return _absolute(p)
    return _absolute((_explicit_root(root) or Path.cwd()) / p)


def candidate_path(
    path: str | Path,
    *,
    root: str | Path | None = None,
    campaign_file: str | Path | None = None,
) -> Path:
    """The first place where ``path`` exists, else where it would be written (:func:`output_path`).

    For a cache that is read when present and built otherwise, and for an input whose absence the caller reports
    in its own words.
    """
    for candidate in _candidates(path, root, campaign_file):
        if candidate.exists():
            return candidate
    return output_path(path, root=root)

"""The checkout the tests run in (the package itself does not know where it is installed)."""
from __future__ import annotations

from pathlib import Path


def repo_root() -> Path:
    """The folder that holds ``src/``, ``tests/`` and ``reproduce/``."""
    return Path(__file__).resolve().parents[1]

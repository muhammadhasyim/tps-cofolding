"""Skip markers for tests that read files this repository does not carry (run outputs, caches, assets of the
ConforNet submodule, analysis modules not yet committed). The files are present on the cluster, not in a clean checkout."""
from __future__ import annotations

from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def needs_local(*paths: str) -> pytest.MarkDecorator:
    """Skip unless every one of ``paths`` (relative to the repository) exists; the reason names the missing ones."""
    missing = [p for p in paths if not (REPO / p).exists()]
    return pytest.mark.skipif(bool(missing), reason="needs local files not in git: " + ", ".join(missing))

"""Where the Boltz-2 weights and CCD molecules are (no heavy backend imports)."""

from __future__ import annotations

import os
from pathlib import Path

__all__ = ["BOLTZ_CACHE_ENV", "BOLTZ_VERSION", "boltz_cache_dir"]

BOLTZ_CACHE_ENV = "BOLTZ_CACHE"
#: the Boltz release the paper's runs used (upstream tag v2.2.1, commit cb04aec); the ``boltz2`` extra pins it
BOLTZ_VERSION = "2.2.1"


def boltz_cache_dir(cache: str | Path | None = None) -> Path:
    """The folder holding ``boltz2_conf.ckpt``, ``ccd.pkl`` and ``mols/`` (the layout of ``boltz predict``).

    ``cache`` when given (a caller's argument, or ``system.boltz_cache`` of a campaign); else the environment
    variable ``BOLTZ_CACHE`` when set; else Boltz's own default, ``~/.boltz``. The model load and the lookup of
    ligand templates both come here, so they cannot disagree.
    """
    if cache is not None and str(cache).strip():
        return Path(cache).expanduser().resolve()
    env = (os.environ.get(BOLTZ_CACHE_ENV) or "").strip()
    if env:
        return Path(env).expanduser().resolve()
    return (Path.home() / ".boltz").resolve()

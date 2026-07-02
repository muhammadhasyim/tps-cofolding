#!/usr/bin/env python3
"""Build GB99dms native X_1* caches from starting-structure PDBs."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent


def main() -> int:
    from tps_cofolding.data.gb99dms_build_caches import main as _main  # noqa: PLC0415

    return _main()


if __name__ == "__main__":
    raise SystemExit(main())

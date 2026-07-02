#!/usr/bin/env python3
"""Download torchmd pool (facade → tps_cofolding.data.prep.download)."""

import sys

from tps_cofolding.data.prep.download import main

if __name__ == "__main__":
    argv = ["--source", "torchmd", *sys.argv[1:]]
    raise SystemExit(main(argv))

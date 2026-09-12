#!/usr/bin/env python3
"""Write PF0708-transfer membrane benchmark YAMLs and native Cα caches.

Targets: PF0708, OCC_13226, TSIB_1728, TM_1701, mdfA, ptsG.
Does not regenerate OF3p query JSONs. Reference PDBs come from
``third_party/confornets/assets/membrane`` (``references.csv`` plus
``transfer_ladder.csv``).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO = Path(__file__).resolve().parents[1]
if str(_REPO / "src") not in sys.path:
    sys.path.insert(0, str(_REPO / "src"))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=_REPO)
    p.add_argument(
        "--ids",
        nargs="+",
        default=None,
        help="Subset of campaign target ids (default: all six)",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    from tps_cofolding.data.membrane_campaign_natives import (
        CAMPAIGN_MEMBRANE_IDS,
        lookup_state_refs,
        prepare_campaign_target,
    )

    args = parse_args(argv)
    root = Path(args.root).resolve()
    ids = tuple(args.ids) if args.ids else CAMPAIGN_MEMBRANE_IDS
    for tid in ids:
        state1, state2 = lookup_state_refs(tid, root)
        paths = prepare_campaign_target(
            tid,
            state1_ref=state1,
            state2_ref=state2,
            root=root,
        )
        print(f"{tid}: {paths['manifest']} {paths['state1']} {paths['state2']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

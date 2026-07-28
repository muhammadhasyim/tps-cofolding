#!/usr/bin/env python3
"""Backfill ``*_native_x1.layout.json`` sidecars from Boltz all-atom topology.

Re-derives the fingerprint from the source structure / topo NPZ so the backfill
is a real check, not a rubber stamp of whatever is already in the coordinate
cache.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _keys_from_topo_npz(topo_npz: Path) -> list[tuple[str, int, str]]:
    from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_topo_npz

    return boltz_atom_keys_from_topo_npz(topo_npz)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--native-glob",
        default="cache/**/*_native_x1.npz",
        help="Glob (relative to repo root) of native_x1 caches",
    )
    parser.add_argument(
        "--topo-npz",
        type=Path,
        default=None,
        help="Optional topo NPZ to derive keys from (applied to all matches)",
    )
    args = parser.parse_args(argv)

    from tps_cofolding.backends.atom_layout import write_layout_sidecar

    matches = sorted(ROOT.glob(args.native_glob))
    if not matches:
        print(f"no matches for {args.native_glob}", file=sys.stderr)
        return 1

    keys = None
    if args.topo_npz is not None:
        keys = _keys_from_topo_npz(args.topo_npz)

    n_ok = 0
    for path in matches:
        if keys is None:
            # Per-cache topo sibling: <stem>_topo.npz or nearby topo.npz
            stem = path.name.replace("_native_x1.npz", "")
            candidates = [
                path.with_name(f"{stem}_topo.npz"),
                path.parent / "topo.npz",
                path.parent / f"{stem}.npz",
            ]
            local_keys = None
            for cand in candidates:
                if cand.is_file():
                    try:
                        local_keys = _keys_from_topo_npz(cand)
                        break
                    except Exception as exc:  # noqa: BLE001
                        print(f"skip topo {cand}: {exc}", file=sys.stderr)
            if local_keys is None:
                print(f"WARN: no topo for {path}; skipping", file=sys.stderr)
                continue
            write_layout_sidecar(path, local_keys, source=str(cand))
        else:
            write_layout_sidecar(path, keys, source=str(args.topo_npz))
        print(f"OK {path}")
        n_ok += 1
    print(f"backfilled {n_ok}/{len(matches)}")
    return 0 if n_ok else 1


if __name__ == "__main__":
    sys.exit(main())

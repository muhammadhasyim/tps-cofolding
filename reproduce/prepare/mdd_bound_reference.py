"""The ``bound`` reference of p38alpha with SB203580 (``1a9u``) in the model's live atom layout.

The five p38alpha campaigns of the matrix (``reproduce/campaigns/matrix/oneopes_mdd_1a9u_*.yaml``) record
``rmsd_to_bound`` against ``study.reference_states.bound``, which names ``bm_targets/mdd/1a9u_native_x1.npz``. That
file holds the deposited complex (the starting structure of the MDD trajectory, Zenodo record 11172815) in the
all-atom layout of the prepared input: 5,661 atoms with hydrogens, padded to 5,664 rows, ``x1_source: mdd_holo``. The
sampler emits 2,880 rows (2,860 heavy atoms, padded to a multiple of 32). At start-up
``tps_cofolding.cvs.reference_checks.ensure_mdd_reference_states_match_kernel`` sees the wider ``mdd_holo`` reference
and rebuilds it in the live layout from the deposited structure named by ``study.holo_structure``
(``_overlay_mdd_holo_reference_on_kernel``): row ``i`` takes the deposited coordinates of live atom ``i``, keyed by
(chain, residue, atom name), and the mask marks the atoms found. The released campaigns name no
``study.holo_structure``, and the deposited file is not in this release.

This script builds that re-overlaid reference from what is released: the heavy atoms of ``1a9u_native_x1.npz``
are the deposited coordinates, so row ``i`` of the live layout takes the row of the all-atom file with the same atom
key. The atom keys come from the prepared input (``processed/structures/1a9u.npz`` for the live order,
``processed/all_atom_inventory.pkl`` for the order of the all-atom file, checked against its ``.layout.json``
fingerprint when present). The result has the live width, so the start-up check leaves it as it is and no deposited
structure is needed.

One live atom, His145 NE2, sits 0.62 A from the origin of the deposited frame, and the loader of
``study.reference_states`` (``cvs.reference_states._reference_atom_mask_from_npz``) drops every atom within 1 A of
the origin, a rule meant for unplaced atoms. The runs kept it (the re-overlay builds its own mask). ``--shift`` moves
the whole reference by a constant vector (default ``10 0 0`` A) so the loader keeps it; ``rmsd_to_bound``
superposes the sample on the reference, so a constant shift changes no value. ``--shift 0 0 0`` writes the
deposited frame.

    python -m reproduce.prepare.mdd_bound_reference build \\
        --native reproduce/data/bm_targets/mdd/1a9u_native_x1.npz \\
        --prep reproduce/data/boltz_prep/mdd/1a9u \\
        --out reproduce/data/bm_targets/mdd/1a9u_bound_native_x1.npz

``check`` compares the reference with the values a run recorded: it reads one structure dump of a cell
(``checkpoints/step_<N>/structures/all_walkers.npz``, live coordinates of every walker) and the cell's
``samples.csv`` (``rmsd_to_bound`` in nm, one row per walker and round, walkers in order) and prints the differences:

    python -m reproduce.prepare.mdd_bound_reference check --reference <npz> \\
        --dump <cell>/checkpoints/step_000000002500/structures/all_walkers.npz --samples <cell>/samples.csv
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np

#: Width of the live layout: heavy atoms padded to a multiple of 32.
PAD = 32
DEFAULT_SHIFT = (10.0, 0.0, 0.0)
X1_SOURCE = "mdd_holo_live_layout"


def _keys(raw) -> list[tuple[str, int, str]]:
    return [(str(c), int(r), str(a).upper()) for c, r, a in raw]


def live_keys(prep: Path) -> list[tuple[str, int, str]]:
    """Atom keys of the live layout: the heavy atoms of the prepared structure, in its order."""
    from tps_cofolding.io.all_atom_topology import boltz_atom_keys_from_topo_npz

    topo = next((Path(prep) / "processed" / "structures").glob("*.npz"))
    return _keys(boltz_atom_keys_from_topo_npz(topo))


def all_atom_keys(prep: Path) -> list[tuple[str, int, str]]:
    """Atom keys of the all-atom layout of the prepared input (the order of ``*_native_x1.npz``)."""
    from tps_cofolding.backends.boltz2.prep_validation import load_all_atom_inventory

    inv = load_all_atom_inventory(Path(prep) / "processed")
    if inv is None:
        raise FileNotFoundError(f"{prep}/processed/all_atom_inventory.pkl is missing")
    return _keys(inv.atom_keys)


def live_layout_reference(
    x1: np.ndarray, mask: np.ndarray, src_keys: list, dst_keys: list, n_live: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Row ``i`` of the result is the row of ``x1`` whose key is ``dst_keys[i]``; rows past the keys are padding."""
    pos = {k: j for j, k in enumerate(src_keys)}
    missing = [k for k in dst_keys if k not in pos]
    if missing:
        raise ValueError(f"{len(missing)} live atoms are not in the all-atom reference, e.g. {missing[:3]}")
    ref = np.zeros((n_live, 3), dtype=np.float64)
    out_mask = np.zeros(n_live, dtype=bool)
    for i, key in enumerate(dst_keys):
        j = pos[key]
        ref[i] = x1[j]
        out_mask[i] = mask[j] > 0.5
    return ref, out_mask


def build(native: Path, prep: Path, out: Path, *, shift=DEFAULT_SHIFT, n_live: int | None = None) -> Path:
    import torch

    from tps_cofolding.io.atom_layout import layout_fingerprint
    from tps_cofolding.io.native_cache import load_x1_cache, save_x1_cache

    x1_t, mask_t, _version, prov = load_x1_cache(Path(native))
    x1 = x1_t.numpy().reshape(-1, 3).astype(np.float64)
    mask = mask_t.numpy().reshape(-1)
    src = all_atom_keys(prep)
    sidecar = Path(str(native).removesuffix(".npz") + ".layout.json")
    if sidecar.is_file():
        recorded = json.loads(sidecar.read_text())["fingerprint"]
        if recorded != layout_fingerprint(src):
            raise ValueError(f"{native} was not written in the all-atom layout of {prep}")
    dst = live_keys(prep)
    n_live = int(n_live or (len(dst) + PAD - 1) // PAD * PAD)
    ref, ref_mask = live_layout_reference(x1, mask, src, dst, n_live)
    ref[: len(dst)] += np.asarray(shift, dtype=np.float64)
    near = np.linalg.norm(ref[: len(dst)], axis=1) < 1.0
    if near.any():
        print(f"warning: {int(near.sum())} atom(s) within 1 A of the origin, which the reference loader drops")
    out = Path(out)
    save_x1_cache(
        torch.as_tensor(ref, dtype=torch.float32).unsqueeze(0),
        torch.as_tensor(ref_mask, dtype=torch.float32).unsqueeze(0),
        out,
        x1_source=X1_SOURCE,
        pdb_id=prov.get("pdb_id", ""),
        target_name=prov.get("target_name", ""),
        h_provenance=f"heavy atoms of {Path(native).name} ({prov.get('x1_source', '')}) in the live order; "
                     f"shifted by {tuple(float(v) for v in shift)} A",
    )
    print(f"wrote {out}: {n_live} rows, {int(ref_mask.sum())} atoms, shift {tuple(shift)}")
    return out


def check(reference: Path, dump: Path, samples: Path) -> dict:
    """Differences (nm) between ``rmsd_to_bound`` from ``reference`` and the values a run recorded."""
    import torch

    from tps_cofolding.cvs.alignment import kabsch_rmsd_aligned_torch
    from tps_cofolding.cvs.reference_states import _coords_and_mask_from_native_npz

    ref, mask, _source = _coords_and_mask_from_native_npz(Path(reference))
    if mask is None:
        mask = torch.ones(ref.shape[0], dtype=torch.bool)
    z = np.load(dump)
    steps = set(int(s) for s in z["mc_step"])
    if len(steps) != 1 or not (z["walker_idx"] == np.arange(len(z["walker_idx"]))).all():
        raise ValueError(f"{dump}: expected one round with walkers 0..n-1")
    step = steps.pop()
    with open(samples, newline="") as fh:
        recorded = np.array([float(r["rmsd_to_bound"]) for r in csv.DictReader(fh) if r["mc_step"] == str(step)])
    coords = torch.as_tensor(z["coords"], dtype=torch.float64)
    if recorded.size != coords.shape[0]:
        raise ValueError(f"{samples}: {recorded.size} rows at round {step}, {coords.shape[0]} walkers in the dump")
    ref_b = torch.as_tensor(ref, dtype=torch.float64).unsqueeze(0).expand(coords.shape[0], -1, -1)
    mask_b = mask.unsqueeze(0).expand(coords.shape[0], -1)
    computed = kabsch_rmsd_aligned_torch(coords, ref_b, mask=mask_b).numpy() / 10.0  # A -> nm
    diff = computed - recorded
    return {"round": step, "n": int(diff.size), "mean": float(diff.mean()), "sd": float(diff.std()),
            "max_abs": float(np.abs(diff).max()), "atoms": int(mask.sum())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="write the live-layout reference")
    b.add_argument("--native", type=Path, required=True, help="the all-atom 1a9u_native_x1.npz")
    b.add_argument("--prep", type=Path, required=True, help="the prepared input folder (holds processed/)")
    b.add_argument("--out", type=Path, required=True)
    b.add_argument("--shift", type=float, nargs=3, default=DEFAULT_SHIFT, metavar=("X", "Y", "Z"),
                   help="constant shift in A (default 10 0 0; 0 0 0 keeps the deposited frame)")
    b.add_argument("--n-live", type=int, default=None, help="live width (default: heavy atoms padded to 32)")
    c = sub.add_parser("check", help="compare with the rmsd_to_bound values a run recorded")
    c.add_argument("--reference", type=Path, required=True)
    c.add_argument("--dump", type=Path, required=True, nargs="+", help="structures/all_walkers.npz of a cell")
    c.add_argument("--samples", type=Path, required=True, help="samples.csv of the same cell")
    args = ap.parse_args(argv)
    if args.cmd == "build":
        build(args.native, args.prep, args.out, shift=tuple(args.shift), n_live=args.n_live)
    else:
        for dump in args.dump:
            print(json.dumps(check(args.reference, dump, args.samples)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

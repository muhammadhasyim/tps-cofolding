#!/usr/bin/env python
"""Map an experimental complex onto a sampler's live atom layout.

Writes, under ``--out-dir``:

``reference.npz``
    :class:`~tps_cofolding.physics.cv.xtal_pose.XtalReference` for the
    ``ligand_rmsd_xtal`` / ``lddt_pli_xtal`` CVs (``study.xtal.reference``).
``native_live.cif``
    The resolved crystal atoms in live numbering -- the ``--query-cif`` for
    ``scripts/build_sucos_reference_bundle.py``.
``native_live.npz``
    ``(n_live, 3)`` crystal coordinates on live slots (NaN where unresolved).
``summary.json``
    Matched / unresolved counts, ligand symmetries, binding site.

Example (Runs N' Poses 8c3u, Boltz-2 prep)::

    pixi run python scripts/build_xtal_reference.py \\
        --topo-npz cache/boltz_prep/rnp/boltz_prep_rnp_8c3u_t9c/processed/structures/rnp_8c3u_t9c.npz \\
        --crystal-cif third_party/runs-n-poses/ground_truth/8c3u__1__1.A__1.C/system.cif \\
        --ligand-code T9C --out-dir cache/xtal_refs/rnp_8c3u_t9c
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from tps_cofolding.physics.cv.live_atoms import LiveAtomTable  # noqa: E402
from tps_cofolding.physics.cv.xtal_pose import (  # noqa: E402
    build_xtal_reference,
    native_live_coords,
    save_xtal_reference,
)


def write_live_cif(table: LiveAtomTable, coords: np.ndarray, path: Path) -> Path:
    """mmCIF of the finite rows of ``coords`` with the table's chain/residue/atom names."""
    import gemmi  # noqa: PLC0415

    st = gemmi.Structure()
    model = gemmi.Model("1")
    chains: dict[str, gemmi.Chain] = {}
    residues: dict[tuple[str, int], gemmi.Residue] = {}
    order: list[tuple[str, int]] = []
    for i in range(table.n_live):
        if not table.real[i] or not np.isfinite(coords[i]).all():
            continue
        key = (str(table.chain[i]), int(table.resseq[i]))
        if key not in residues:
            res = gemmi.Residue()
            res.name = str(table.res_name[i])
            res.seqid = gemmi.SeqId(key[1], " ")
            res.het_flag = "A" if bool(table.is_protein[i]) else "H"
            residues[key] = res
            order.append(key)
        atom = gemmi.Atom()
        atom.name = str(table.atom_name[i])
        atom.element = gemmi.Element(str(table.element[i]).capitalize() or "C")
        atom.pos = gemmi.Position(*[float(v) for v in coords[i]])
        residues[key].add_atom(atom)
    for key in order:
        ch = chains.setdefault(key[0], gemmi.Chain(key[0]))
        ch.add_residue(residues[key])
    for ch in chains.values():
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--topo-npz", type=Path, required=True, help="Boltz processed structure npz (live layout)")
    ap.add_argument("--crystal-cif", type=Path, required=True)
    ap.add_argument("--ligand-code", required=True)
    ap.add_argument("--ligand-subchains", nargs="*", default=None,
                    help="label_asym_id of the ligand copy to use (default: the first copy)")
    ap.add_argument("--n-live", type=int, default=None, help="pad to the live window width")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    from tps_cofolding.io.boltz_npz_export import load_topo  # noqa: PLC0415

    structure, _ = load_topo(args.topo_npz)
    table = LiveAtomTable.from_boltz_structure(structure)
    if args.n_live is not None:
        table = table.padded_to(args.n_live)
    ref, summary = build_xtal_reference(
        table, args.crystal_cif, ligand_code=args.ligand_code, ligand_subchains=args.ligand_subchains,
    )
    out = args.out_dir
    save_xtal_reference(out / "reference.npz", ref, crystal=str(args.crystal_cif), topo=str(args.topo_npz))
    native = native_live_coords(ref)
    np.savez_compressed(out / "native_live.npz", coords=native)
    write_live_cif(table, native, out / "native_live.cif")
    summary.update({"topo_npz": str(args.topo_npz), "n_live": ref.n_live})
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

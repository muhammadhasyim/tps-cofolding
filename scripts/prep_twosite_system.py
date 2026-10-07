#!/usr/bin/env python
"""Prepare a two-site ligand system: Boltz prep cache and one crystal reference per site.

The crystal shows the same ligand at two sites (p38α with 4-FPP, PDB 2P5A: the ATP
site and the C-lobe lipid pocket). Each copy becomes a reference for the crystal-pose
CVs: ``ligand_rmsd_xtal`` (site 1) and ``ligand_rmsd_site2_xtal`` (site 2).

    pixi run python scripts/prep_twosite_system.py --yaml data/boltz_yamls/twosite/p38_gg5.yaml \\
        --crystal-cif cache/twosite/2P5A.cif --ligand-code GG5 --out cache/xtal_refs/twosite_p38_gg5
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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--yaml", type=Path, required=True)
    ap.add_argument("--crystal-cif", type=Path, required=True)
    ap.add_argument("--ligand-code", required=True)
    ap.add_argument("--prep-dir", type=Path, default=Path("cache/boltz_prep/twosite"))
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()

    import gemmi

    from tps_cofolding.backends.boltz.inference import run_boltz_prep_for_yaml
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable
    from tps_cofolding.physics.cv.xtal_pose import build_xtal_reference, save_xtal_reference

    run_dir = run_boltz_prep_for_yaml(args.yaml, cache=Path.home() / ".boltz", boltz_prep_dir=args.prep_dir)
    topo = run_dir / "processed" / "structures" / f"{args.yaml.stem}.npz"
    from tps_cofolding.io.boltz_npz_export import load_topo

    structure, _ = load_topo(topo)
    table = LiveAtomTable.from_boltz_structure(structure)

    st = gemmi.read_structure(str(args.crystal_cif))
    st.setup_entities()
    copies = sorted({res.subchain.split(".")[-1] for ch in st[0] for res in ch if res.het_flag == "H" and res.name.upper() == args.ligand_code.upper()})
    print(f"topology {topo}; {args.ligand_code} copies in the crystal: {copies}")
    refs = []
    for sub in copies:
        ref, summary = build_xtal_reference(table, args.crystal_cif, ligand_code=args.ligand_code, ligand_subchains=[sub])
        refs.append((sub, ref, summary))
    # site 1 = the copy at the ATP site: the one whose pocket holds the hinge (it has more protein contacts in a kinase)
    centre = [r.lig_ref.mean(0) for _, r, _ in refs]
    if len(refs) == 2:
        print(f"distance between the two ligand centres: {np.linalg.norm(centre[0] - centre[1]):.1f} Å")
    args.out.mkdir(parents=True, exist_ok=True)
    out = {}
    for k, (sub, ref, summary) in enumerate(refs, 1):
        path = save_xtal_reference(args.out / f"reference_copy_{sub}.npz", ref, crystal=str(args.crystal_cif), topo=str(topo))
        out[sub] = {"reference": str(path), **summary}
        print(f"copy {sub}: site residues {summary['binding_site_residues']} ({summary['ligand_atoms_resolved']} ligand atoms, {summary['ligand_symmetries']} symmetries)")
    (args.out / "summary.json").write_text(json.dumps({"topo_npz": str(topo), "n_live": int(table.n_live), "copies": out}, indent=1))


if __name__ == "__main__":
    main()

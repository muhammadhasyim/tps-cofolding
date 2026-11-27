"""Crystal-pose references: a deposited complex mapped onto the live atom layout of a prepared model input.

A reference holds, for the ``ligand_rmsd_xtal`` / ``lddt_pli_xtal`` CVs (``study.xtal.reference`` of a campaign),
the crystal coordinates of the ligand, of the binding site and of every resolved protein heavy atom, each on the
live slot of the prepared structure it belongs to, and the symmetry permutations of the ligand
(:func:`tps_cofolding.cvs.crystal_pose.build_xtal_reference`). Protein residues are matched by the crystal's
``label_seq_id``, atoms by name, the ligand by CCD atom name.

Two commands:

``single``   one reference (the ``scripts/build_xtal_reference.py`` of the working repository, commit 2250fa4).
             Writes ``reference.npz``, ``native_live.npz`` (crystal coordinates on the live slots, NaN where
             unresolved), ``native_live.cif`` (the resolved atoms in live numbering, the query structure of
             ``sucos_bundles.py``) and ``summary.json`` into ``--out-dir``::

                 python -m reproduce.prepare.crystal_refs single \\
                     --topo-npz reproduce/data/boltz_prep/rnp/boltz_prep_rnp_8c3u_t9c/processed/structures/rnp_8c3u_t9c.npz \\
                     --crystal-cif <runs-n-poses>/ground_truth/8c3u__1__1.A__1.C/system.cif \\
                     --ligand-code T9C --out-dir reproduce/data/xtal_refs/rnp_8c3u_t9c

``two-site`` one reference per copy of the ligand in the crystal, ``reference_copy_<subchain>.npz`` (the
             ``scripts/prep_twosite_system.py`` of the working repository; p38alpha with 4-FPP, 2P5A, copies B at
             the ATP site and C at the lipid pocket)::

                 python -m reproduce.prepare.crystal_refs two-site \\
                     --topo-npz reproduce/data/boltz_prep/twosite/boltz_prep_p38_gg5/processed/structures/p38_gg5.npz \\
                     --crystal-cif <folder>/2P5A.cif --ligand-code GG5 --out-dir reproduce/data/xtal_refs/twosite_p38_gg5

``paper``    every reference of this kind the campaigns name, from the prepared inputs under ``--prep-root``
             (``reproduce/data/boltz_prep``), the crystals in ``--crystals`` (downloaded from the RCSB when missing)
             and the Runs N' Poses ground-truth systems in ``--rnp-ground-truth``, into ``--out``::

                 python -m reproduce.prepare.crystal_refs paper --prep-root reproduce/data/boltz_prep \\
                     --crystals <folder> --rnp-ground-truth <runs-n-poses>/ground_truth --out reproduce/data/xtal_refs

Ligand symmetries. The references of the paper were built before 31 Oct 2026, when the symmetry-equivalent
orderings of a ligand (``perms``) were the automorphisms of the CCD molecule with its bond orders and chirality;
since then the package matches on elements and connectivity only, which makes the non-bridging oxygens of a
phosphate or carboxylate equivalent (T9C: 8 orderings instead of 2, UV3: 2 instead of 1). The runs read the stored
``perms``. ``paper`` therefore rebuilds the references with the earlier rule (:func:`ccd_bond_symmetries`), which
gives the released arrays exactly; ``single`` and ``two-site`` use the package's current rule unless
``--ccd-bond-symmetries`` is given.
CCD entries are read through ``tps_cofolding.cvs.sucos.reference.ccd_mol``, which keeps them in
``$TPS_SUCOS_CACHE`` (else ``cache/sucos`` of the working directory); set it to keep the downloads out of the
repository.

The Runs N' Poses systems are the ``ground_truth/<system>/system.cif`` files of the Runs N' Poses benchmark
(its Zenodo record), not RCSB entries. The p38alpha-SB203580 reference was built against the structure prepared by
the MDD pipeline (``mdd/1a9u``, 2,860 live atoms) and the MAP2K1 reference against its structure padded to the
2,784-slot session width. ``meta`` of each ``reference.npz`` records the crystal file name and the prepared
structure as given on the command line; the references of the working repository record the paths of that tree.
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import numpy as np

#: name -> (prepared structure below --prep-root, crystal, ligand code, live width or None, crystal kind)
PAPER_SINGLE = {
    "hero_mek1_fzc_7xlp": ("hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz", "7XLP", "FZC",
                           2784, "rcsb"),
    "mdd_1a9u_sb2": ("mdd/1a9u/processed/structures/1a9u.npz", "1A9U", "SB2", None, "rcsb"),
    "rnp_8a3a_kyr": ("rnp/boltz_prep_rnp_8a3a_kyr/processed/structures/rnp_8a3a_kyr.npz", "8a3a__1__1.A__1.B", "KYR",
                     None, "rnp"),
    "rnp_8c3u_t9c": ("rnp/boltz_prep_rnp_8c3u_t9c/processed/structures/rnp_8c3u_t9c.npz", "8c3u__1__1.A__1.C", "T9C",
                     None, "rnp"),
    "rnp_8cjg_uv3": ("rnp/boltz_prep_rnp_8cjg_uv3/processed/structures/rnp_8cjg_uv3.npz", "8cjg__1__1.A__1.D", "UV3",
                     None, "rnp"),
}
#: name -> (prepared structure below --prep-root, crystal, ligand code)
PAPER_TWO_SITE = {
    "twosite_p38_gg5": ("twosite/boltz_prep_p38_gg5/processed/structures/p38_gg5.npz", "2P5A", "GG5"),
    "twosite_p38_sb2_gg5": ("twosite/boltz_prep_p38_sb2_gg5/processed/structures/p38_sb2_gg5.npz", "2P5A", "GG5"),
}
RCSB = "https://files.rcsb.org/download/{code}.cif"


def fetch_crystal(code: str, folder: Path) -> Path:
    """``<folder>/<CODE>.cif``, downloaded from the RCSB (anonymous) when it is not there."""
    path = Path(folder) / f"{code.upper()}.cif"
    if not path.is_file() or path.stat().st_size == 0:
        path.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(RCSB.format(code=code.upper()), timeout=120) as resp:  # noqa: S310
            data = resp.read()
        tmp = path.with_suffix(".cif.part")
        tmp.write_bytes(data)
        tmp.replace(path)
    return path


def live_table(topo_npz: Path, n_live: int | None = None):
    """The live atom table of a prepared structure, padded to ``n_live`` slots when given."""
    from tps_cofolding.cvs.live_atoms import LiveAtomTable
    from tps_cofolding.io.boltz_npz_export import load_topo

    structure, _ = load_topo(Path(topo_npz))
    table = LiveAtomTable.from_boltz_structure(structure)
    return table.padded_to(n_live) if n_live is not None else table


def write_live_cif(table, coords: np.ndarray, path: Path) -> Path:
    """mmCIF of the finite rows of ``coords`` with the table's chain, residue and atom names."""
    import gemmi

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
        chains.setdefault(key[0], gemmi.Chain(key[0])).add_residue(residues[key])
    for ch in chains.values():
        model.add_chain(ch)
    st.add_model(model)
    st.setup_entities()
    path.parent.mkdir(parents=True, exist_ok=True)
    st.make_mmcif_document().write_file(str(path))
    return path


def ccd_bond_symmetries(code: str, names: list[str], max_perms: int = 64) -> np.ndarray:
    """Orderings of ``names`` that are automorphisms of the CCD molecule with bond orders and chirality.

    The rule of the package before 31 Oct 2026, with which every released crystal-pose reference was built.
    Row 0 is the identity.
    """
    from tps_cofolding.cvs.sucos.reference import ccd_mol

    mol = ccd_mol(code)
    pos = {n: k for k, n in enumerate(names)}
    order = [a.GetProp("_Name") for a in mol.GetAtoms()]
    if set(order) != set(names):
        return np.arange(len(names), dtype=np.int64)[None, :]
    matches = mol.GetSubstructMatches(mol, uniquify=False, useChirality=True, maxMatches=max_perms)
    perms = []
    for match in matches:
        perm = np.empty(len(names), dtype=np.int64)
        for q, t in enumerate(match):
            perm[pos[order[q]]] = pos[order[t]]
        perms.append(perm)
    ident = np.arange(len(names), dtype=np.int64)
    perms = [p for p in perms if not np.array_equal(p, ident)]
    return np.stack([ident, *perms]) if perms else ident[None, :]


def xtal_reference(table, crystal_cif: Path, ligand_code: str, *, ccd_bonds: bool = False, **kwargs):
    """:func:`~tps_cofolding.cvs.crystal_pose.build_xtal_reference`, with the earlier symmetry rule if asked."""
    import dataclasses

    from tps_cofolding.cvs.crystal_pose import build_xtal_reference

    ref, summary = build_xtal_reference(table, crystal_cif, ligand_code=ligand_code, **kwargs)
    if ccd_bonds:
        names = [str(table.atom_name[i]) for i in ref.lig_idx]
        ref = dataclasses.replace(ref, perms=ccd_bond_symmetries(ligand_code.upper(), names))
        summary = {**summary, "ligand_symmetries": int(ref.perms.shape[0])}
    return ref, summary


def build_single(topo_npz: Path, crystal_cif: Path, ligand_code: str, out_dir: Path, *,
                 ligand_subchains: list[str] | None = None, n_live: int | None = None,
                 ccd_bonds: bool = False) -> dict:
    """One reference with its ``native_live`` files and ``summary.json``; returns the summary."""
    from tps_cofolding.cvs.crystal_pose import native_live_coords, save_xtal_reference

    table = live_table(topo_npz, n_live)
    ref, summary = xtal_reference(table, crystal_cif, ligand_code, ccd_bonds=ccd_bonds,
                                  ligand_subchains=ligand_subchains)
    out_dir = Path(out_dir)
    save_xtal_reference(out_dir / "reference.npz", ref, crystal=Path(crystal_cif).name, topo=str(topo_npz))
    native = native_live_coords(ref)
    np.savez_compressed(out_dir / "native_live.npz", coords=native)
    write_live_cif(table, native, out_dir / "native_live.cif")
    summary = {**summary, "crystal": Path(crystal_cif).name, "topo_npz": str(topo_npz), "n_live": ref.n_live}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def build_two_site(topo_npz: Path, crystal_cif: Path, ligand_code: str, out_dir: Path, *,
                   ccd_bonds: bool = False) -> dict:
    """``reference_copy_<subchain>.npz`` for every copy of ``ligand_code`` in the crystal; returns the summary."""
    import gemmi

    from tps_cofolding.cvs.crystal_pose import save_xtal_reference

    table = live_table(topo_npz)
    st = gemmi.read_structure(str(crystal_cif))
    st.setup_entities()
    copies = sorted({res.subchain.split(".")[-1] for ch in st[0] for res in ch
                     if res.het_flag == "H" and res.name.upper() == ligand_code.upper()})
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = {}
    for sub in copies:
        ref, summary = xtal_reference(table, crystal_cif, ligand_code, ccd_bonds=ccd_bonds, ligand_subchains=[sub])
        path = save_xtal_reference(out_dir / f"reference_copy_{sub}.npz", ref, crystal=Path(crystal_cif).name,
                                   topo=str(topo_npz))
        out[sub] = {"reference": path.name, **summary}
    record = {"topo_npz": str(topo_npz), "n_live": int(table.n_live), "copies": out}
    (out_dir / "summary.json").write_text(json.dumps(record, indent=1))
    return record


def build_paper(prep_root: Path, crystals: Path, rnp_ground_truth: Path | None, out: Path,
                only: list[str] | None = None, ccd_bonds: bool = True) -> list[Path]:
    """Every single-site and two-site reference of the paper; returns the reference files written."""
    written: list[Path] = []
    for name, (topo, crystal, code, n_live, kind) in PAPER_SINGLE.items():
        if only and name not in only:
            continue
        if kind == "rnp":
            if rnp_ground_truth is None:
                print(f"skip {name}: no --rnp-ground-truth")
                continue
            cif = Path(rnp_ground_truth) / crystal / "system.cif"
        else:
            cif = fetch_crystal(crystal, crystals)
        build_single(Path(prep_root) / topo, cif, code, Path(out) / name, n_live=n_live, ccd_bonds=ccd_bonds)
        written.append(Path(out) / name / "reference.npz")
    for name, (topo, crystal, code) in PAPER_TWO_SITE.items():
        if only and name not in only:
            continue
        rec = build_two_site(Path(prep_root) / topo, fetch_crystal(crystal, crystals), code, Path(out) / name,
                             ccd_bonds=ccd_bonds)
        written += [Path(out) / name / v["reference"] for v in rec["copies"].values()]
    return written


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    one = sub.add_parser("single", help="one reference")
    one.add_argument("--topo-npz", type=Path, required=True, help="prepared structure (processed/structures/<stem>.npz)")
    one.add_argument("--crystal-cif", type=Path, required=True)
    one.add_argument("--ligand-code", required=True)
    one.add_argument("--ligand-subchains", nargs="*", default=None,
                     help="label_asym_id of the ligand copy to use (default: the first copy)")
    one.add_argument("--n-live", type=int, default=None, help="pad to the live window width")
    one.add_argument("--out-dir", type=Path, required=True)
    one.add_argument("--ccd-bond-symmetries", action="store_true", help="the symmetry rule of the released references")
    two = sub.add_parser("two-site", help="one reference per ligand copy")
    two.add_argument("--topo-npz", type=Path, required=True)
    two.add_argument("--crystal-cif", type=Path, required=True)
    two.add_argument("--ligand-code", required=True)
    two.add_argument("--out-dir", type=Path, required=True)
    two.add_argument("--ccd-bond-symmetries", action="store_true", help="the symmetry rule of the released references")
    paper = sub.add_parser("paper", help="every reference of this kind the campaigns name")
    paper.add_argument("--prep-root", type=Path, default=Path("reproduce/data/boltz_prep"))
    paper.add_argument("--crystals", type=Path, required=True, help="folder of <CODE>.cif files (filled from the RCSB)")
    paper.add_argument("--rnp-ground-truth", type=Path, default=None,
                       help="ground_truth folder of the Runs N' Poses benchmark")
    paper.add_argument("--out", type=Path, default=Path("reproduce/data/xtal_refs"))
    paper.add_argument("--only", nargs="*", default=None, help="names to build (default: all)")
    paper.add_argument("--graph-symmetries", action="store_true",
                       help="the package's current symmetry rule instead of the one of the released references")
    args = ap.parse_args(argv)
    if args.command == "single":
        summary = build_single(args.topo_npz, args.crystal_cif, args.ligand_code, args.out_dir,
                               ligand_subchains=args.ligand_subchains, n_live=args.n_live,
                               ccd_bonds=args.ccd_bond_symmetries)
        print(json.dumps(summary, indent=1))
    elif args.command == "two-site":
        print(json.dumps(build_two_site(args.topo_npz, args.crystal_cif, args.ligand_code, args.out_dir,
                                        ccd_bonds=args.ccd_bond_symmetries), indent=1))
    else:
        for path in build_paper(args.prep_root, args.crystals, args.rnp_ground_truth, args.out, args.only,
                                ccd_bonds=not args.graph_symmetries):
            print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

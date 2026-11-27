"""Crystal references of the EF-Tu input study: the pose of each ligand and the pose of the tRNA.

Writes into ``--out`` (``reproduce/data/xtal_refs/eftu_switch``):

* ``<condition>_<code>_<PDB>.npz``, a crystal-pose reference (``ligand_rmsd_<code>_xtal``) per ligand of a
  condition: GppNHp against 1EXM (chain A) in ``eftu_gnp`` and ``eftu_ternary``, GDP against 1TUI (chain A) in
  ``eftu_gdp``, aurodox and GDP against 1HA3 (chain B) in ``eftu_aurodox``. The sampled protein (chain A, the
  Thermus thermophilus EF-Tu of the input) is matched to the crystal chain by a global alignment of the two
  sequences, and the ligand copy closest to that chain is used;
* ``eftu_ternary_trna_1TTT.npz``, the tRNA reference of the ternary complex (``trna_rmsd_xtal``,
  ``acceptor_rmsd_xtal``): the EF-Tu C-alpha atoms (chain A of 1TTT) for the superposition, the tRNA phosphorus
  atoms (chain D) and the acceptor end (nucleotides 74-76 and the esterified Phe);
* ``references.json``, a summary with the self-RMSD of each reference (zero up to rounding).

It reads the prepared structure of each condition below ``--prep-root`` (``reproduce/data/boltz_prep``:
``eftu_switch/<condition>/boltz_prep_<stem>/processed/structures/<stem>.npz``) and the four crystals from
``--crystals`` (``<PDB>.cif``, downloaded from the RCSB when missing).

This is the ``refs`` stage of ``scripts/prep_eftu_switch.py`` of the working repository (commit 2250fa4). The
released references were built on 17 Oct 2026 with the symmetry rule of the package at that time (the CCD bond
orders took part: GDP 2 orderings of 12, GppNHp 2 of 24); the rebuild uses that rule
(``crystal_refs.ccd_bond_symmetries``) unless ``--graph-symmetries`` is given. CCD entries are read through
``tps_cofolding.cvs.sucos.reference.ccd_mol`` (``$TPS_SUCOS_CACHE``, else ``cache/sucos`` of the working directory).

    python -m reproduce.prepare.eftu_refs --prep-root reproduce/data/boltz_prep --crystals <folder> \\
        --out reproduce/data/xtal_refs/eftu_switch
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from reproduce.prepare.crystal_refs import fetch_crystal, live_table, xtal_reference

#: condition -> prepared structure stem
CONDITIONS = {
    "eftu_apo": "eftu_cryptic",
    "eftu_gnp": "eftu_gnp",
    "eftu_gdp": "eftu_gdp",
    "eftu_ternary": "eftu_ternary",
    "eftu_aurodox": "eftu_aurodox",
}
#: condition -> ligand code -> (crystal, protein chain whose ligand copy is used)
POSE_REFS = {
    "eftu_gnp": {"gnp": ("1EXM", "A")},
    "eftu_gdp": {"gdp": ("1TUI", "A")},
    "eftu_ternary": {"gnp": ("1EXM", "A")},
    "eftu_aurodox": {"mau": ("1HA3", "B"), "gdp": ("1HA3", "B")},
}
TRNA_XTAL, TRNA_PROT_CHAIN, TRNA_CHAIN_XTAL = "1TTT", "A", "D"
#: chains of the tRNA and of the esterified Phe in the model input of the ternary complex
TRNA_CHAIN, PHE_CHAIN = "B", "E"
ACCEPTOR = (74, 75, 76)


def topo_npz(prep_root: Path, key: str) -> Path:
    stem = CONDITIONS[key]
    return Path(prep_root) / "eftu_switch" / key / f"boltz_prep_{stem}" / "processed" / "structures" / f"{stem}.npz"


def crystal(path: Path):
    import gemmi

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    return st


def protein_map(table, st, chain: str) -> dict[tuple[str, int], tuple[str, int]]:
    """Live chain A (resseq) -> crystal ``chain`` (label_seq), by global alignment of the two sequences."""
    import gemmi

    ca = [k for k in range(table.n_live) if str(table.chain[k]) == "A" and str(table.atom_name[k]).upper() == "CA"]
    live_res = [int(table.resseq[k]) for k in ca]
    live_seq = gemmi.one_letter_code([str(table.res_name[k]).upper() for k in ca])
    pol = st[0][chain].get_polymer()
    xseq = gemmi.one_letter_code(st.get_entity_of(pol).full_sequence)
    r = gemmi.align_string_sequences(list(live_seq), list(xseq), [])
    ga, gb = r.add_gaps(live_seq, 1), r.add_gaps(xseq, 2)
    out, i, j = {}, 0, 0
    for ca_, cb_ in zip(ga, gb):
        if ca_ != "-" and cb_ != "-":
            out[("A", live_res[i])] = (chain, j + 1)
        i += ca_ != "-"
        j += cb_ != "-"
    return out


def ligand_copy(st, chain: str, code: str) -> str:
    """Subchain of the ``code`` copy closest to protein ``chain``."""
    prot = np.array([a.pos.tolist() for r in st[0][chain].get_polymer() for a in r])
    best = None
    for ch in st[0]:
        for res in ch:
            if res.het_flag == "H" and res.name.upper() == code.upper():
                d = min(float(np.linalg.norm(prot - np.array(a.pos.tolist()), axis=1).min()) for a in res)
                if best is None or d < best[0]:
                    best = (d, res.subchain.split(".")[-1])
    if best is None:
        raise ValueError(f"no {code} in the crystal")
    return best[1]


def build_references(prep_root: Path, crystals: Path, out: Path, *, ccd_bonds: bool = True) -> dict:
    import torch

    from tps_cofolding.cvs.crystal_pose import XtalPoseEvaluator, save_xtal_reference
    from tps_cofolding.cvs.trna_pose import TrnaPoseEvaluator, TrnaReference, save_trna_reference

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    tables = {key: live_table(topo_npz(prep_root, key)) for key in CONDITIONS}
    apo = tables["eftu_apo"]
    n_prot = int(sum(1 for c in apo.chain if str(c) == "A"))
    summary: dict = {"protein_rows": n_prot, "pose": {}, "trna": None}
    # the protein-only references hold for every condition: the protein fills the same leading rows
    for key, t in tables.items():
        same = all(str(t.chain[k]) == str(apo.chain[k]) and int(t.resseq[k]) == int(apo.resseq[k])
                   and str(t.atom_name[k]) == str(apo.atom_name[k]) for k in range(n_prot))
        if not same:
            raise ValueError(f"{key}: the protein rows differ from the apo layout")
    for key, refs in POSE_REFS.items():
        table = tables[key]
        for code, (pid, chain) in refs.items():
            cif = fetch_crystal(pid, crystals)
            st = crystal(cif)
            sub = ligand_copy(st, chain, code)
            ref, info = xtal_reference(table, cif, code.upper(), ccd_bonds=ccd_bonds, ligand_subchains=[sub],
                                       residue_map=protein_map(table, st, chain))
            path = save_xtal_reference(out / f"{key}_{code}_{pid}.npz", ref, crystal=pid, chain=chain,
                                       ligand_subchain=sub, condition=key)
            x = np.zeros((table.n_live, 3))
            x[ref.prot_idx], x[ref.lig_idx] = ref.prot_ref, ref.lig_ref
            self_rmsd = float(XtalPoseEvaluator(ref, device="cpu").evaluate(torch.as_tensor(x))["ligand_rmsd_xtal"][0])
            summary["pose"][f"{key}/{code}"] = {
                "path": path.name, "crystal": pid, "chain": chain, "ligand_subchain": sub, "self_rmsd": self_rmsd,
                **{k: info[k] for k in ("ligand_atoms_live", "ligand_atoms_resolved", "ligand_symmetries",
                                        "protein_heavy_resolved", "binding_site_residues")},
            }
    table = tables["eftu_ternary"]
    st = crystal(fetch_crystal(TRNA_XTAL, crystals))
    rmap = protein_map(table, st, TRNA_PROT_CHAIN)
    xprot = {int(r.label_seq): r for r in st[0][TRNA_PROT_CHAIN].get_polymer() if r.label_seq}
    xrna = {int(r.label_seq): r for r in st[0][TRNA_CHAIN_XTAL].get_polymer() if r.label_seq}
    xphe = [r for r in st[0][TRNA_CHAIN_XTAL] if r.het_flag == "H" and r.name == "PHE"]
    if len(xphe) != 1:
        raise ValueError("one esterified Phe expected on the tRNA chain")
    align_idx, align_ref, trna_idx, trna_ref, acc_idx, acc_ref = [], [], [], [], [], []
    for k in range(table.n_live):
        ch, r, name = str(table.chain[k]), int(table.resseq[k]), str(table.atom_name[k]).upper()
        if ch == "A" and name == "CA":
            hit = rmap.get(("A", r))
            if hit and hit[1] in xprot and xprot[hit[1]].find_atom("CA", "*"):
                align_idx.append(k)
                align_ref.append(xprot[hit[1]].find_atom("CA", "*").pos.tolist())
        elif ch == TRNA_CHAIN and r in xrna:
            a = xrna[r].find_atom(name, "*")
            if a is None:
                continue
            if name == "P":
                trna_idx.append(k)
                trna_ref.append(a.pos.tolist())
            if r in ACCEPTOR:
                acc_idx.append(k)
                acc_ref.append(a.pos.tolist())
        elif ch == PHE_CHAIN:
            a = xphe[0].find_atom(name, "*")
            if a is not None:
                acc_idx.append(k)
                acc_ref.append(a.pos.tolist())
    ref = TrnaReference(align_idx=np.array(align_idx), align_ref=np.array(align_ref), trna_idx=np.array(trna_idx),
                        trna_ref=np.array(trna_ref), acc_idx=np.array(acc_idx), acc_ref=np.array(acc_ref),
                        n_live=int(table.n_live))
    path = save_trna_reference(out / f"eftu_ternary_trna_{TRNA_XTAL}.npz", ref, crystal=TRNA_XTAL,
                               protein_chain=TRNA_PROT_CHAIN, trna_chain=TRNA_CHAIN_XTAL)
    x = np.zeros((table.n_live, 3))
    x[ref.align_idx], x[ref.trna_idx], x[ref.acc_idx] = ref.align_ref, ref.trna_ref, ref.acc_ref
    self_vals = {k: float(v[0]) for k, v in TrnaPoseEvaluator(ref, device="cpu").evaluate(torch.as_tensor(x)).items()}
    summary["trna"] = {"path": path.name, "align_atoms": len(align_idx), "p_atoms": len(trna_idx),
                       "acceptor_atoms": len(acc_idx), "self": self_vals}
    (out / "references.json").write_text(json.dumps(summary, indent=1))
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prep-root", type=Path, default=Path("reproduce/data/boltz_prep"))
    ap.add_argument("--crystals", type=Path, required=True, help="folder of <PDB>.cif files (filled from the RCSB)")
    ap.add_argument("--out", type=Path, default=Path("reproduce/data/xtal_refs/eftu_switch"))
    ap.add_argument("--graph-symmetries", action="store_true",
                    help="the package's current symmetry rule instead of the one of the released references")
    args = ap.parse_args(argv)
    summary = build_references(args.prep_root, args.crystals, args.out, ccd_bonds=not args.graph_symmetries)
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

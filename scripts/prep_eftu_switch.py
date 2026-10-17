#!/usr/bin/env python
"""Inputs for the EF-Tu switch study: EF-Tu alone and with its nucleotide, aminoacyl-tRNA, or aurodox.

Five conditions share one protein chain (chain A, the 403-residue Thermus thermophilus EF-Tu of the existing
``cryptic`` cells, with its MSA), so the protein-only references of those cells stay valid for all of them:

``eftu_apo``      protein only (the existing ``data/boltz_yamls/pilot/eftu_cryptic.yaml``)
``eftu_gnp``      + GppNHp (GNP) + Mg2+                                  as in 1EXM
``eftu_gdp``      + GDP + Mg2+                                           as in 1TUI
``eftu_ternary``  + GNP + Mg2+ + yeast tRNA-Phe (76 nt, unmodified) with Phe esterified to A76 O3'   as in 1TTT
``eftu_aurodox``  + GDP + Mg2+ + aurodox (MAU)                           as in 1HA3

The Phe of the ternary complex is a CCD ligand joined to A76 by a Boltz bond constraint; 1TTT links Phe C to A76
O3' in all three copies (struct_conn, 1.33-1.40 A). The tRNA sequence is 1TTT entity 1 in canonical form.

    pixi run python scripts/prep_eftu_switch.py inputs      # write the four new YAMLs and run Boltz prep on all five
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

APO_YAML = REPO / "data/boltz_yamls/pilot/eftu_cryptic.yaml"
YAML_DIR = REPO / "data/boltz_yamls/eftu_switch"
PREP_DIR = REPO / "cache/boltz_prep/eftu_switch"
STATES = REPO / "cache/eftu_states"
#: Yeast tRNA-Phe, 1TTT entity 1 in canonical form (its 13 modified bases read as their parent nucleotides).
TRNA_PHE = "GCGGAUUUAGCUCAGUUGGGAGAGCGCCAGACUGAAGAUCUGGAGGUCCUGUGUUCGAUCCACAGAAUUCGCACCA"
#: Condition -> ligands after the protein (chain id, CCD code), in YAML order; the tRNA chain comes right after A.
CONDITIONS = {
    "eftu_apo": [],
    "eftu_gnp": [("C", "GNP"), ("D", "MG")],
    "eftu_gdp": [("C", "GDP"), ("D", "MG")],
    "eftu_ternary": [("C", "GNP"), ("D", "MG"), ("E", "PHE")],
    "eftu_aurodox": [("C", "GDP"), ("D", "MG"), ("E", "MAU")],
}
TRNA_CHAIN, PHE_CHAIN = "B", "E"


def boltz_doc(key: str) -> dict:
    """The Boltz-2 input of one condition: the apo protein entry, then the tRNA (ternary only), then ligands."""
    apo = yaml.safe_load(APO_YAML.read_text())
    protein = apo["sequences"][0]
    assert "protein" in protein and protein["protein"]["id"] == "A", "the protein must be chain A, first"
    seqs = [protein]
    if key == "eftu_ternary":
        assert len(TRNA_PHE) == 76 and TRNA_PHE.endswith("CCA")
        seqs.append({"rna": {"id": TRNA_CHAIN, "sequence": TRNA_PHE}})
    seqs += [{"ligand": {"id": cid, "ccd": code}} for cid, code in CONDITIONS[key]]
    doc = {"version": 1, "sequences": seqs}
    if key == "eftu_ternary":  # Phe-tRNA: the ester of Phe C and A76 O3', as in 1TTT
        doc["constraints"] = [{"bond": {"atom1": [TRNA_CHAIN, 76, "O3'"], "atom2": [PHE_CHAIN, 1, "C"]}}]
    return doc


def yaml_path(key: str) -> Path:
    return APO_YAML if key == "eftu_apo" else YAML_DIR / f"{key}.yaml"


def write_inputs() -> None:
    YAML_DIR.mkdir(parents=True, exist_ok=True)
    for key in CONDITIONS:
        if key == "eftu_apo":
            continue
        p = yaml_path(key)
        text = yaml.safe_dump(boltz_doc(key), sort_keys=False, default_flow_style=None, width=100000)
        if not p.is_file() or p.read_text() != text:
            p.write_text(text)
            print(f"wrote {p.relative_to(REPO)}")


def prep_all() -> dict:
    """Boltz prep (check_inputs + process_inputs) per condition; returns live atom counts by chain type."""
    from tps_cofolding.backends.boltz.inference import run_boltz_prep_for_yaml
    from tps_cofolding.io.boltz_npz_export import load_topo

    out = {}
    for key in CONDITIONS:
        y = yaml_path(key)
        run_dir = run_boltz_prep_for_yaml(y, cache=Path.home() / ".boltz", boltz_prep_dir=PREP_DIR / key)
        topo = run_dir / "processed" / "structures" / f"{y.stem}.npz"
        structure, _ = load_topo(topo)
        counts = {}
        for ch in structure.chains:
            a0, n = int(ch["atom_idx"]), int(ch["atom_num"])
            counts[str(ch["name"])] = {"mol_type": int(ch["mol_type"]), "atoms": n, "first_atom": a0}
        out[key] = {"yaml": str(y.relative_to(REPO)), "prep_dir": str((PREP_DIR / key).relative_to(REPO)),
                    "topo_npz": str(topo.relative_to(REPO)), "chains": counts,
                    "atoms": int(sum(c["atoms"] for c in counts.values()))}
        print(f"{key:14s} {out[key]['atoms']:5d} atoms  " +
              "  ".join(f"{k}:{v['atoms']}(type {v['mol_type']})" for k, v in counts.items()), flush=True)
    (PREP_DIR / "systems.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------------- references
XTAL_DIR = REPO / "cache/xtal_refs/eftu_switch"
#: Per-ligand pose references: condition -> code -> (crystal, protein chain whose ligand copy is used).
#: GNP is read against 1EXM in both GNP conditions, so the tRNA is the only difference between them.
POSE_REFS = {
    "eftu_gnp": {"gnp": ("1EXM", "A")},
    "eftu_gdp": {"gdp": ("1TUI", "A")},
    "eftu_ternary": {"gnp": ("1EXM", "A")},
    "eftu_aurodox": {"mau": ("1HA3", "B"), "gdp": ("1HA3", "B")},
}
TRNA_XTAL, TRNA_PROT_CHAIN, TRNA_CHAIN_XTAL = "1TTT", "A", "D"
ACCEPTOR = (74, 75, 76)


def _table(key: str):
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

    systems = json.loads((PREP_DIR / "systems.json").read_text())
    return LiveAtomTable.from_boltz_structure(load_topo(REPO / systems[key]["topo_npz"])[0])


def _crystal(pid: str):
    import gemmi

    st = gemmi.read_structure(str(STATES / f"{pid}.cif"))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    return st


def _protein_map(table, st, chain: str) -> dict[tuple[str, int], tuple[str, int]]:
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


def _ligand_copy(st, chain: str, code: str) -> str:
    """Subchain of the ``code`` copy closest to protein ``chain``."""
    import numpy as np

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


def build_references() -> dict:
    import numpy as np
    import torch

    from tps_cofolding.physics.cv.trna_pose import TrnaPoseEvaluator, TrnaReference, save_trna_reference
    from tps_cofolding.physics.cv.xtal_pose import XtalPoseEvaluator, build_xtal_reference, save_xtal_reference

    XTAL_DIR.mkdir(parents=True, exist_ok=True)
    apo = _table("eftu_apo")
    n_prot = int(sum(1 for c in apo.chain if str(c) == "A"))
    summary: dict = {"protein_rows": n_prot, "pose": {}, "trna": None}
    # the protein-only references hold for every condition: the protein fills the same leading rows
    for key in CONDITIONS:
        t = _table(key)
        same = all(str(t.chain[k]) == str(apo.chain[k]) and int(t.resseq[k]) == int(apo.resseq[k])
                   and str(t.atom_name[k]) == str(apo.atom_name[k]) for k in range(n_prot))
        assert same, f"{key}: the protein rows differ from the apo layout"
    for key, refs in POSE_REFS.items():
        table = _table(key)
        for code, (pid, chain) in refs.items():
            st = _crystal(pid)
            rmap = _protein_map(table, st, chain)
            sub = _ligand_copy(st, chain, code)
            ref, info = build_xtal_reference(table, STATES / f"{pid}.cif", ligand_code=code.upper(),
                                             ligand_subchains=[sub], residue_map=rmap)
            path = save_xtal_reference(XTAL_DIR / f"{key}_{code}_{pid}.npz", ref, crystal=pid, chain=chain,
                                       ligand_subchain=sub, condition=key)
            x = np.zeros((table.n_live, 3))
            x[ref.prot_idx], x[ref.lig_idx] = ref.prot_ref, ref.lig_ref
            self_rmsd = float(XtalPoseEvaluator(ref, device="cpu").evaluate(torch.as_tensor(x))["ligand_rmsd_xtal"][0])
            summary["pose"][f"{key}/{code}"] = {"path": str(path.relative_to(REPO)), "crystal": pid, "chain": chain,
                                               "ligand_subchain": sub, "self_rmsd": self_rmsd,
                                               **{k: info[k] for k in ("ligand_atoms_live", "ligand_atoms_resolved",
                                                                       "ligand_symmetries", "protein_heavy_resolved",
                                                                       "binding_site_residues")}}
            print(f"{key:13s} {code}: {pid} chain {chain} copy {sub}  ligand {info['ligand_atoms_resolved']}/"
                  f"{info['ligand_atoms_live']} atoms, {len(info['binding_site_residues'])} site residues, "
                  f"self-RMSD {self_rmsd:.2e} A", flush=True)
    # the tRNA of the ternary complex against 1TTT (EF-Tu chain A with tRNA chain D)
    table = _table("eftu_ternary")
    st = _crystal(TRNA_XTAL)
    rmap = _protein_map(table, st, TRNA_PROT_CHAIN)
    xprot = {int(r.label_seq): r for r in st[0][TRNA_PROT_CHAIN].get_polymer() if r.label_seq}
    xrna = {int(r.label_seq): r for r in st[0][TRNA_CHAIN_XTAL].get_polymer() if r.label_seq}
    xphe = [r for r in st[0][TRNA_CHAIN_XTAL] if r.het_flag == "H" and r.name == "PHE"]
    assert len(xphe) == 1, "one esterified Phe expected on the tRNA chain"
    align_idx, align_ref, trna_idx, trna_ref, acc_idx, acc_ref = [], [], [], [], [], []
    for k in range(table.n_live):
        ch, r, name = str(table.chain[k]), int(table.resseq[k]), str(table.atom_name[k]).upper()
        if ch == "A" and name == "CA":
            hit = rmap.get(("A", r))
            if hit and hit[1] in xprot and xprot[hit[1]].find_atom("CA", "*"):
                align_idx.append(k); align_ref.append(xprot[hit[1]].find_atom("CA", "*").pos.tolist())
        elif ch == TRNA_CHAIN and r in xrna:
            a = xrna[r].find_atom(name, "*")
            if a is None:
                continue
            if name == "P":
                trna_idx.append(k); trna_ref.append(a.pos.tolist())
            if r in ACCEPTOR:
                acc_idx.append(k); acc_ref.append(a.pos.tolist())
        elif ch == PHE_CHAIN:
            a = xphe[0].find_atom(name, "*")
            if a is not None:
                acc_idx.append(k); acc_ref.append(a.pos.tolist())
    ref = TrnaReference(align_idx=np.array(align_idx), align_ref=np.array(align_ref), trna_idx=np.array(trna_idx),
                        trna_ref=np.array(trna_ref), acc_idx=np.array(acc_idx), acc_ref=np.array(acc_ref),
                        n_live=int(table.n_live))
    path = save_trna_reference(XTAL_DIR / f"eftu_ternary_trna_{TRNA_XTAL}.npz", ref, crystal=TRNA_XTAL,
                               protein_chain=TRNA_PROT_CHAIN, trna_chain=TRNA_CHAIN_XTAL)
    x = np.zeros((table.n_live, 3))
    x[ref.align_idx], x[ref.trna_idx], x[ref.acc_idx] = ref.align_ref, ref.trna_ref, ref.acc_ref
    self_vals = {k: float(v[0]) for k, v in TrnaPoseEvaluator(ref, device="cpu").evaluate(torch.as_tensor(x)).items()}
    summary["trna"] = {"path": str(path.relative_to(REPO)), "align_atoms": len(align_idx), "p_atoms": len(trna_idx),
                       "acceptor_atoms": len(acc_idx), "self": self_vals}
    print(f"tRNA reference: {len(align_idx)} protein CA, {len(trna_idx)} P, {len(acc_idx)} acceptor atoms; "
          f"self {self_vals}", flush=True)
    (XTAL_DIR / "references.json").write_text(json.dumps(summary, indent=1))
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["inputs", "refs"])
    args = ap.parse_args()
    if args.stage == "inputs":
        write_inputs()
        prep_all()
    elif args.stage == "refs":
        build_references()


if __name__ == "__main__":
    main()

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


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["inputs"])
    args = ap.parse_args()
    if args.stage == "inputs":
        write_inputs()
        prep_all()


if __name__ == "__main__":
    main()

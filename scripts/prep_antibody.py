#!/usr/bin/env python
"""Inputs for the antibody studies: rituximab Fv (CDR-H3), rituximab IgG1 (hinge), NISTmAb Fv (rigid-H3 control).

Sequences and IgG1 landmarks come from ``cache/antibody/sequences.json`` (written by
``scripts/fetch_antibody_validation_data.py``).

``rituximab_fv``    VH (chain H) + VL (chain L)
``nistmab_fv``      VH (chain H) + VL (chain L)
``rituximab_igg1``  heavy chains A, B + light chains C, D; one G0F N-glycan per heavy chain (chains E on A, F on B)

The IgG1 input carries the inter-chain disulfides as ``bond`` constraints (heavy C224-light C213 in each arm,
heavy-heavy C230 and C233; EU C220-C214, C226, C229) and each glycan as one ligand chain of eight CCD sugars,
G0F = GlcNAc2-Man3-GlcNAc2 + core Fuc:

    res 1 NAG  -- Asn301 ND2 (EU N297)
    res 2 NAG  b1-4 to res 1         res 8 FUC a1-6 to res 1
    res 3 BMA  b1-4 to res 2
    res 4 MAN  a1-3 to res 3         res 5 MAN a1-6 to res 3
    res 6 NAG  b1-2 to res 4         res 7 NAG b1-2 to res 5

``tps_cofolding.backends.boltz.glycans`` makes Boltz drop the anomeric O1 of every sugar in such a chain. The
SAXS sample (SASDMX3) was modelled with galactosylated glycans; G0F is the most abundant rituximab Fc glycoform
and the Rg difference is small (see the A33 glycosylated/deglycosylated SAXS pair in ``cache/antibody``).

MSAs are paired (heavy with light) through Boltz's own ColabFold client and written as Boltz CSV MSAs.

    pixi run python scripts/prep_antibody.py msa       # fetch the paired MSAs
    pixi run python scripts/prep_antibody.py inputs    # write the YAMLs, run Boltz prep, write systems.json
    pixi run python scripts/prep_antibody.py refs      # CDR-H3 reference states in the live layout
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

SEQUENCES = REPO / "cache/antibody/sequences.json"
YAML_DIR = REPO / "data/boltz_yamls/antibody"
PREP_DIR = REPO / "cache/boltz_prep/antibody"
MSA_DIR = REPO / "cache/msa/antibody"
SYSTEMS = ("rituximab_fv", "nistmab_fv", "rituximab_igg1")

G0F = ["NAG", "NAG", "BMA", "MAN", "MAN", "NAG", "NAG", "FUC"]
#: Glycosidic links of G0F as (donor residue, donor atom C1) -> (acceptor residue, acceptor oxygen), 1-based.
G0F_LINKS = [(2, 1, "O4"), (3, 2, "O4"), (4, 3, "O3"), (5, 3, "O6"), (6, 4, "O2"), (7, 5, "O2"), (8, 1, "O6")]
#: Heavy atoms each sugar keeps once its O1 is dropped.
SUGAR_HEAVY_ATOMS = {"NAG": 14, "BMA": 11, "MAN": 11, "FUC": 10}


def sequences() -> dict:
    if not SEQUENCES.is_file():
        raise SystemExit(f"{SEQUENCES} missing: run scripts/fetch_antibody_validation_data.py first")
    return json.loads(SEQUENCES.read_text())


def chain_sequences(system: str) -> dict[str, str]:
    """MSA entity name -> sequence (identical chains share one entity)."""
    s = sequences()
    if system == "rituximab_fv":
        return {"vh": s["rituximab"]["vh"], "vl": s["rituximab"]["vl"]}
    if system == "nistmab_fv":
        return {"vh": s["nistmab"]["vh"], "vl": s["nistmab"]["vl"]}
    if system == "rituximab_igg1":
        return {"heavy": s["rituximab"]["heavy"], "light": s["rituximab"]["light"]}
    raise KeyError(system)


def msa_path(system: str, entity: str) -> Path:
    return MSA_DIR / system / f"{entity}.csv"


def fetch_msas() -> None:
    """Paired heavy/light MSAs per system, via ``boltz.main.compute_msa`` (ColabFold server, greedy pairing)."""
    from boltz.main import compute_msa

    for system in SYSTEMS:
        data = chain_sequences(system)
        if all(msa_path(system, e).is_file() for e in data):
            print(f"{system}: MSAs present")
            continue
        out = MSA_DIR / system
        out.mkdir(parents=True, exist_ok=True)
        compute_msa(data=data, target_id=system, msa_dir=out, msa_server_url="https://api.colabfold.com",
                    msa_pairing_strategy="greedy")
        for e in data:
            rows = msa_path(system, e).read_text().splitlines()[1:]
            paired = sum(1 for r in rows if not r.startswith("-1,"))
            print(f"{system}/{e}: {len(rows)} sequences, {paired} paired", flush=True)


def boltz_doc(system: str) -> dict:
    data = chain_sequences(system)
    rel = {e: str(msa_path(system, e).relative_to(REPO)) for e in data}
    for e in data:
        if not msa_path(system, e).is_file():
            raise SystemExit(f"{msa_path(system, e)} missing: run the msa step first")
    if system.endswith("_fv"):
        return {"version": 1, "sequences": [
            {"protein": {"id": "H", "sequence": data["vh"], "msa": rel["vh"]}},
            {"protein": {"id": "L", "sequence": data["vl"], "msa": rel["vl"]}},
        ]}
    lm = sequences()["rituximab"]["igg1"]
    seqs = [
        {"protein": {"id": ["A", "B"], "sequence": data["heavy"], "msa": rel["heavy"]}},
        {"protein": {"id": ["C", "D"], "sequence": data["light"], "msa": rel["light"]}},
        {"ligand": {"id": ["E", "F"], "ccd": G0F}},
    ]
    bonds = []
    for heavy, light in (("A", "C"), ("B", "D")):
        bonds.append(([heavy, lm["hl_disulfide"]["heavy_cys"], "SG"], [light, lm["hl_disulfide"]["light_cys"], "SG"]))
    for cys in lm["hh_disulfides"]:
        bonds.append((["A", cys, "SG"], ["B", cys, "SG"]))
    for heavy, glycan in (("A", "E"), ("B", "F")):
        bonds.append(([heavy, lm["n297"], "ND2"], [glycan, 1, "C1"]))
        for donor, acceptor, oxygen in G0F_LINKS:
            bonds.append(([glycan, donor, "C1"], [glycan, acceptor, oxygen]))
    return {"version": 1, "sequences": seqs,
            "constraints": [{"bond": {"atom1": a1, "atom2": a2}} for a1, a2 in bonds]}


def yaml_path(system: str) -> Path:
    return YAML_DIR / f"{system}.yaml"


def write_inputs() -> None:
    YAML_DIR.mkdir(parents=True, exist_ok=True)
    for system in SYSTEMS:
        p = yaml_path(system)
        text = yaml.safe_dump(boltz_doc(system), sort_keys=False, default_flow_style=None, width=100000)
        if not p.is_file() or p.read_text() != text:
            p.write_text(text)
            print(f"wrote {p.relative_to(REPO)}")


def check_glycans(structure) -> list[str]:
    """Glycan residues must have lost O1 and kept every other heavy atom."""
    problems = []
    for ch in structure.chains:
        if str(ch["name"]) not in ("E", "F"):
            continue
        r0, nr = int(ch["res_idx"]), int(ch["res_num"])
        for r in structure.residues[r0:r0 + nr]:
            name = str(r["name"])
            a0, na = int(r["atom_idx"]), int(r["atom_num"])
            atoms = [str(a["name"]) for a in structure.atoms[a0:a0 + na]]
            if "O1" in atoms:
                problems.append(f"{ch['name']}:{name} kept O1")
            if na != SUGAR_HEAVY_ATOMS.get(name, na):
                problems.append(f"{ch['name']}:{name} has {na} atoms, expected {SUGAR_HEAVY_ATOMS[name]}")
    return problems


def prep_all() -> dict:
    """Boltz prep per system; returns live atom counts by chain, written to systems.json with the domain map."""
    from tps_cofolding.backends.boltz.inference import run_boltz_prep_for_yaml
    from tps_cofolding.io.boltz_npz_export import load_topo

    s = sequences()
    out = {}
    for system in SYSTEMS:
        y = yaml_path(system)
        run_dir = run_boltz_prep_for_yaml(y, cache=Path.home() / ".boltz", boltz_prep_dir=PREP_DIR / system)
        topo = run_dir / "processed" / "structures" / f"{y.stem}.npz"
        structure, _ = load_topo(topo)
        counts = {}
        for ch in structure.chains:
            a0, n = int(ch["atom_idx"]), int(ch["atom_num"])
            counts[str(ch["name"])] = {"mol_type": int(ch["mol_type"]), "atoms": n, "first_atom": a0,
                                       "residues": int(ch["res_num"])}
        rec = {"yaml": str(y.relative_to(REPO)), "prep_dir": str((PREP_DIR / system).relative_to(REPO)),
               "topo_npz": str(topo.relative_to(REPO)), "chains": counts,
               "atoms": int(sum(c["atoms"] for c in counts.values()))}
        antibody = "nistmab" if system.startswith("nistmab") else "rituximab"
        h3 = s[antibody]["cdr_h3_vh_residues_1based"]
        vh_len = len(s[antibody]["vh"])
        rec["cdr_h3"] = {"chains": ["H"] if system.endswith("_fv") else ["A", "B"], "residues": h3,
                         "sequence": s[antibody]["cdr_h3"],
                         "vh_framework": [[1, h3[0] - 1], [h3[1] + 1, vh_len]]}
        if system == "rituximab_igg1":
            problems = check_glycans(structure)
            if problems:
                raise SystemExit("glycan parsing: " + "; ".join(problems))
            lm = s["rituximab"]["igg1"]
            rec["domains"] = {
                "fab1": [{"chain": "A", "residues": [1, lm["fab_heavy_last"]]},
                         {"chain": "C", "residues": [1, lm["light_length"]]}],
                "fab2": [{"chain": "B", "residues": [1, lm["fab_heavy_last"]]},
                         {"chain": "D", "residues": [1, lm["light_length"]]}],
                "fc": [{"chain": "A", "residues": [lm["fc_first"], lm["heavy_length"]]},
                       {"chain": "B", "residues": [lm["fc_first"], lm["heavy_length"]]}],
            }
        out[system] = rec
        print(f"{system:15s} {rec['atoms']:6d} atoms  " +
              "  ".join(f"{k}:{v['atoms']}(type {v['mol_type']})" for k, v in counts.items()), flush=True)
    (PREP_DIR / "systems.json").write_text(json.dumps(out, indent=1))
    return out


# ------------------------------------------------------------------------------------------------- references
REFS_DIR = REPO / "cache/antibody/refs"
#: CDR-H3 states: antibody -> state -> (PDB entry, heavy chain, light chain) as auth chain ids.
H3_STATES = {
    "rituximab": {"apo": ("4KAQ", "H", "L"), "pep": ("2OSL", "H", "L"), "cd20": ("8VGN", "H", "L")},
    "nistmab": {"xtal": ("5K8A", "H", "L")},
}
#: Live heavy/light chain pairs per system (one pair per Fab arm).
ARMS = {"rituximab_fv": [("H", "L")], "nistmab_fv": [("H", "L")], "rituximab_igg1": [("A", "C"), ("B", "D")]}
BACKBONE = {"N", "CA", "C", "O"}


def _crystal_chain(pid: str, chain: str) -> tuple[str, dict[int, tuple[str, dict]]]:
    """Full entity sequence and {label_seq: (resname, {atom: xyz})} of one auth chain of a cached entry."""
    import gemmi
    import numpy as np

    st = gemmi.read_structure(str(REPO / f"cache/antibody/pdb/{pid}.cif"))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    pol = st[0][chain].get_polymer()
    seq = gemmi.one_letter_code(st.get_entity_of(pol).full_sequence)
    res = {int(r.label_seq): (r.name, {a.name: np.array(a.pos.tolist()) for a in r}) for r in pol if r.label_seq}
    return seq, res


def _align(a: str, b: str) -> dict[int, int]:
    """0-based index in ``a`` -> 1-based position in ``b`` for aligned residues."""
    import gemmi

    r = gemmi.align_string_sequences(list(a), list(b), [])
    ga, gb = r.add_gaps(a, 1), r.add_gaps(b, 2)
    out, i, j = {}, 0, 0
    for ca, cb in zip(ga, gb):
        if ca != "-" and cb != "-":
            out[i] = j + 1
        i += ca != "-"
        j += cb != "-"
    return out


def place_state(table, arms: list[tuple[str, str]], pid: str, xh: str, xl: str):
    """Crystal heavy/light chains placed on every live arm: (x1 [n_live, 3], mask [n_live], identity)."""
    import gemmi
    import numpy as np

    x = np.zeros((table.n_live, 3), np.float32)
    m = np.zeros(table.n_live, np.float32)
    ident = []
    for live_h, live_l in arms:
        for live_chain, xchain in ((live_h, xh), (live_l, xl)):
            rows = [k for k in range(table.n_live) if str(table.chain[k]) == live_chain]
            ca = [k for k in rows if str(table.atom_name[k]).upper() == "CA"]
            live_res = [int(table.resseq[k]) for k in ca]
            live_names = [str(table.res_name[k]).upper() for k in ca]
            seq, res = _crystal_chain(pid, xchain)
            amap = _align(gemmi.one_letter_code(live_names), seq)
            pos = {r: amap[i] for i, r in enumerate(live_res) if i in amap}
            ident.append(sum(1 for i, r in enumerate(live_res) if r in pos and pos[r] in res
                             and res[pos[r]][0] == live_names[i]) / max(1, len(live_res)))
            for k in rows:
                r, name = int(table.resseq[k]), str(table.atom_name[k]).upper()
                if r not in pos or pos[r] not in res:
                    continue
                cname, atoms = res[pos[r]]
                if name in atoms and (cname == str(table.res_name[k]).upper() or name in BACKBONE):
                    x[k] = atoms[name]
                    m[k] = 1.0
    return x, m, float(min(ident))


def _ranges(lo_hi: list[list[int]]) -> list[list[int]]:
    return [[int(a), int(b)] for a, b in lo_hi if b >= a]


def build_references() -> dict:
    """``native_x1.npz`` per (system, H3 state) and the ``reference_states`` spec the campaigns use."""
    import numpy as np

    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

    systems = json.loads((PREP_DIR / "systems.json").read_text())
    REFS_DIR.mkdir(parents=True, exist_ok=True)
    report: dict = {}
    for system, arms in ARMS.items():
        rec = systems[system]
        table = LiveAtomTable.from_boltz_structure(load_topo(REPO / rec["topo_npz"])[0])
        antibody = "nistmab" if system.startswith("nistmab") else "rituximab"
        h3, fw = rec["cdr_h3"]["residues"], rec["cdr_h3"]["vh_framework"]
        placed, specs = {}, {}
        for state, (pid, xh, xl) in H3_STATES[antibody].items():
            x, m, ident = place_state(table, arms, pid, xh, xl)
            out = REFS_DIR / f"{system}_{state}_{pid}_native_x1.npz"
            np.savez_compressed(out, x1=x[None], atom_mask=m[None], cache_version=np.array("holo-v17"),
                                x1_source=np.array("rcsb_heavy_aligned"), pdb_id=np.array(pid),
                                target_name=np.array(f"{system}_{state}"), h_provenance=np.array(""))
            placed[state] = (x, m)
            for live_h, _ in arms:
                key = f"{state}_h3" if len(arms) == 1 else f"{state}_h3_{live_h.lower()}"
                specs[key] = {"native_x1_npz": str(out.relative_to(REPO)), "chain": live_h, "atoms": "CA",
                              "align_residues": _ranges(fw), "measure_residues": _ranges([h3])}
            print(f"{system:15s} {state:5s} {pid}: {int(m.sum())} of {table.n_live} atoms placed, "
                  f"min chain identity {100 * ident:.0f}%", flush=True)
        # the CV between the crystal states, computed the way the campaign computes it (first arm)
        live_h = arms[0][0]
        ca = {int(table.resseq[k]): k for k in range(table.n_live)
              if str(table.chain[k]) == live_h and str(table.atom_name[k]).upper() == "CA"}
        fw_rows = [ca[r] for lo, hi in fw for r in range(lo, hi + 1) if r in ca]
        h3_rows = [ca[r] for r in range(h3[0], h3[1] + 1) if r in ca]
        matrix = {}
        for a, (xa, ma) in placed.items():
            for b, (xb, mb) in placed.items():
                f = [k for k in fw_rows if ma[k] and mb[k]]
                h = [k for k in h3_rows if ma[k] and mb[k]]
                P, Q = xa[f].astype(float), xb[f].astype(float)
                pc, qc = P.mean(0), Q.mean(0)
                u, _, vt = np.linalg.svd((P - pc).T @ (Q - qc))
                d = np.sign(np.linalg.det(u @ vt))
                y = (xa[h].astype(float) - pc) @ (u @ np.diag([1, 1, d]) @ vt) + qc
                matrix[f"{a}->{b}"] = round(float(np.sqrt(((y - xb[h]) ** 2).sum(1).mean())), 3)
        report[system] = {"reference_states": specs, "h3_rmsd_between_states_A": matrix,
                          "h3_residues_placed": {s: int(sum(placed[s][1][k] > 0 for k in h3_rows)) for s in placed}}
        print(f"   H3 Cα RMSD between crystal states (VH framework fit): {matrix}", flush=True)
    (REFS_DIR / "reference_states.json").write_text(json.dumps(report, indent=1))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["msa", "inputs", "refs"])
    args = ap.parse_args()
    if args.step == "msa":
        fetch_msas()
    elif args.step == "inputs":
        write_inputs()
        prep_all()
    else:
        build_references()


if __name__ == "__main__":
    main()

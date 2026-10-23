#!/usr/bin/env python
"""Reference conformations for the DFG-flip CVs of ligand-free p38alpha, in the sampler's live atom layout.

``rmsd_to_dfg_in`` and ``rmsd_to_dfg_out`` superpose on the kinase core (N-lobe without the glycine-rich loop and
alphaC, hinge and C-lobe without the activation segment and the lipid-pocket elements) and read the heavy atoms of
Leu167-Phe169 (the Asp-Phe of the DFG motif and the residue before it), so they measure where Asp168-Phe169-Gly170 sit relative to the
rest of the kinase: the DFG-in to DFG-out flip.

* ``dfg_in``: 1A9U (p38alpha with SB203580, DFG-in), whose chain A residues 4-354 are the model sequence.
* ``dfg_out``: 1KV2 (p38alpha with BIRB-796, DFG-out; Pargellis et al. 2002).

Crystal residues are placed on the live residues by a sequence alignment (live numbering = UniProt - 3); a residue
whose name differs keeps only its backbone, and atoms the crystal lacks are masked out. The script prints the CVs on
both crystals and writes ``cache/bm_targets/twosite/p38_dfg_{in,out}_native_x1.npz`` and
``cache/bm_targets/twosite/p38_dfg_frames.json`` (live-numbering align/measure ranges).

    PYTHONPATH=src python scripts/build_p38_dfg_references.py
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

import gemmi
import numpy as np

REPO = Path(__file__).resolve().parents[1]
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

TOPO = REPO / "cache/boltz_prep/twosite/boltz_prep_p38_apo/processed/structures/p38_apo.npz"
WIDTH_FROM = REPO / "cache/bm_targets/twosite/p38_lipid_open_native_x1.npz"
OUT = REPO / "cache/bm_targets/twosite"
CACHE = REPO / "cache/p38_dfg_states"
BACKBONE = {"N", "CA", "C", "O"}
OFFSET = 3  # UniProt = live + 3
#: live numbering. Core: N-lobe 1-27 and 35-57 (no Gly-loop 28-34, no alphaC 58-75), hinge and upper C-lobe 76-161,
#: C-lobe 200-226, 260-285, 296-320 (no activation segment 162-199 and no lipid-pocket elements); measured: L167-F169
#: (Leu167, Asp168, Phe169; 1KV2 does not resolve Gly170-Leu171).
ALIGN = [[1, 27], [35, 57], [76, 161], [200, 226], [260, 285], [296, 320]]
MEASURE = [[164, 166]]
STATES = {"dfg_in": "1A9U", "dfg_out": "1KV2"}


def fetch(pid: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{pid}.cif"
    if not p.is_file():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.cif", p)
    return p


def crystal(pid: str):
    """Sequence and {label_seq: (resname, {atom: xyz})} of the first protein chain of at least 300 residues."""
    st = gemmi.read_structure(str(fetch(pid)))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    for ch in st[0]:
        pol = ch.get_polymer()
        if len(pol) < 300:
            continue
        seq = gemmi.one_letter_code(st.get_entity_of(pol).full_sequence)
        res = {int(r.label_seq): (r.name, {a.name: np.array(a.pos.tolist()) for a in r}) for r in pol if r.label_seq}
        return seq, res
    raise ValueError(pid)


def align(a: str, b: str) -> dict[int, int]:
    """0-based index in ``a`` -> 1-based position in ``b`` for aligned residues."""
    r = gemmi.align_string_sequences(list(a), list(b), [])
    ga, gb = r.add_gaps(a, 1), r.add_gaps(b, 2)
    out, i, j = {}, 0, 0
    for ca, cb in zip(ga, gb):
        if ca != "-" and cb != "-":
            out[i] = j + 1
        i += ca != "-"
        j += cb != "-"
    return out


def place(table, live_res: list[int], live_names: list[str], pid: str):
    seq, res = crystal(pid)
    amap = align(gemmi.one_letter_code(live_names), seq)
    pos = {r: amap[i] for i, r in enumerate(live_res) if i in amap}
    n = int(table.n_live)
    x = np.zeros((n, 3), np.float32)
    m = np.zeros(n, np.float32)
    for k in range(n):
        if not table.is_protein[k]:
            continue
        r, name, rname = int(table.resseq[k]), str(table.atom_name[k]).upper(), str(table.res_name[k]).upper()
        if r not in pos or pos[r] not in res:
            continue
        cname, atoms = res[pos[r]]
        if name not in atoms or (cname != rname and name not in BACKBONE):
            continue
        x[k] = atoms[name]
        m[k] = 1.0
    same = sum(1 for i, r in enumerate(live_res) if r in pos and pos[r] in res and res[pos[r]][0] == live_names[i])
    return x, m, same / max(1, len(pos))


def residues(spans):
    return {r for a, b in spans for r in range(a, b + 1)}


def cv(mob, mob_m, ref, ref_m, table, align_set, measure_set) -> float:
    """Heavy-atom RMSD of the measured residues after superposing the core C-alpha (as the sampler's CV does on
    C-alpha of the align set and the selected atoms of the measured set)."""
    rs = np.asarray(table.resseq)
    names = np.char.upper(np.asarray(table.atom_name).astype(str))
    prot = np.asarray(table.is_protein, bool)
    a = prot & (names == "CA") & np.isin(rs, list(align_set)) & (mob_m > 0) & (ref_m > 0)
    me = prot & np.isin(rs, list(measure_set)) & (mob_m > 0) & (ref_m > 0)
    P, Q = mob[a].astype(float), ref[a].astype(float)
    pc, qc = P.mean(0), Q.mean(0)
    u, _, vt = np.linalg.svd((P - pc).T @ (Q - qc))
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    y = (mob[me].astype(float) - pc) @ r + qc
    return float(np.sqrt(((y - ref[me]) ** 2).sum(1).mean())), int(a.sum()), int(me.sum())


def main() -> None:
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

    table = LiveAtomTable.from_boltz_structure(load_topo(TOPO)[0])
    ca_rows = [k for k in range(table.n_live) if table.is_protein[k] and str(table.atom_name[k]).upper() == "CA"]
    live_res = [int(table.resseq[k]) for k in ca_rows]
    live_names = [str(table.res_name[k]).upper() for k in ca_rows]
    width = int(np.load(WIDTH_FROM)["x1"].shape[1])
    print(f"live layout {table.n_live} rows, {len(ca_rows)} residues ({live_res[0]}-{live_res[-1]}); reference width {width}")
    dfg = [live_names[live_res.index(r)] for r in (165, 166, 167)]
    assert dfg == ["ASP", "PHE", "GLY"], dfg  # live 165-167 = Asp168-Phe169-Gly170
    placed = {}
    for state, pid in STATES.items():
        x, m, ident = place(table, live_res, live_names, pid)
        ca = np.array(ca_rows)
        meas = [k for k in range(table.n_live) if table.is_protein[k] and int(table.resseq[k]) in residues(MEASURE)]
        print(f"{pid} ({state}): {int((m[ca] > 0).sum())} of {len(ca)} C-alpha, residue-name identity "
              f"{100 * ident:.0f}%, measured heavy atoms {int(m[meas].sum())} of {len(meas)}")
        placed[state] = (x, m)
        np.savez_compressed(OUT / f"p38_{state}_native_x1.npz", x1=x[:width][None], atom_mask=m[:width][None],
                            cache_version=np.array("holo-v17"), x1_source=np.array("rcsb_heavy_aligned"),
                            pdb_id=np.array(pid), target_name=np.array(f"p38_{state}"), h_provenance=np.array(""))
    for mob in STATES:
        for ref in STATES:
            v, na, nm = cv(*placed[mob], *placed[ref], table, residues(ALIGN), residues(MEASURE))
            print(f"   {STATES[mob]} -> rmsd_to_{ref}: {v:.2f} A ({na} core C-alpha, {nm} measured atoms)")
    (OUT / "p38_dfg_frames.json").write_text(json.dumps({"align": ALIGN, "measure": MEASURE,
                                                         "uniprot_offset": OFFSET, "states": STATES}))
    print("wrote", [str((OUT / f"p38_{s}_native_x1.npz").relative_to(REPO)) for s in STATES])


if __name__ == "__main__":
    main()

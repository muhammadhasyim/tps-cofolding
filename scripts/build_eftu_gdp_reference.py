#!/usr/bin/env python
"""Reference conformations for the cryptic (EF-Tu) domain-swing CVs, in the sampler's live atom layout.

``rmsd_to_gtp_form`` and ``rmsd_to_gdp_form`` superpose on domains II+III (which move as one) and read the
Cα of domain I, so they measure where the G domain sits relative to the rest: the GTP -> GDP opening.

* ``gtp_form``: 1EXM, the target's existing apo reference (T. thermophilus, GppNHp); reused as is.
* ``gdp_form``: 1TUI (T. aquaticus EF-Tu·GDP, 98% identical), written here as
  ``cache/bm_targets/pilot/cryptic_gdp_form_native_x1.npz``.

Crystal residues are placed on the live residues by a sequence alignment; a residue whose name differs keeps
only its backbone, and the rest is masked out (the CVs read Cα only). As a check of the mapping, 1EXM is
built the same way and compared with the existing apo reference.

Domains in T. aquaticus numbering (Polekhina et al. 1996): I 1-212, II 213-312, III 313-405. The script
prints the live-numbering residue ranges the campaigns use.

    pixi run python scripts/build_eftu_gdp_reference.py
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

TOPO = REPO / "cache/boltz_prep/pilot/boltz_prep_eftu_cryptic/processed/structures/eftu_cryptic.npz"
APO = REPO / "cache/bm_targets/pilot/cryptic_apo_native_x1.npz"
OUT = REPO / "cache/bm_targets/pilot/cryptic_gdp_form_native_x1.npz"
CACHE = REPO / "cache/eftu_states"
DOMAINS = {"I": (1, 212), "II": (213, 312), "III": (313, 405)}
BACKBONE = {"N", "CA", "C", "O"}
THREE_TO_ONE = gemmi.find_tabulated_residue


def fetch(pid: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{pid}.cif"
    if not p.is_file():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.cif", p)
    return p


def crystal(pid: str):
    """Sequence (full entity, one letter) and {label_seq: (resname, {atom: xyz})} of the first protein chain."""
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


def place(table, live_res: list[int], live_seq: str, pid: str) -> tuple[np.ndarray, np.ndarray, dict[int, int], float]:
    seq, res = crystal(pid)
    amap = align(live_seq, seq)
    pos = {r: amap[i] for i, r in enumerate(live_res) if i in amap}  # live resseq -> crystal label_seq
    n = int(table.n_live)
    x = np.zeros((n, 3), np.float32)
    m = np.zeros(n, np.float32)
    same = 0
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
    for i, r in enumerate(live_res):
        if r in pos and pos[r] in res and res[pos[r]][0] == str(live_seq_names[i]):
            same += 1
    return x, m, pos, same / max(1, len(pos))


def kabsch_rmsd(a: np.ndarray, b: np.ndarray) -> float:
    ac, bc = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(ac.T @ bc)
    d = np.sign(np.linalg.det(u @ vt))
    return float(np.sqrt(((ac @ (u @ np.diag([1, 1, d]) @ vt) - bc) ** 2).sum(1).mean()))


def ranges(vals: list[int]) -> list[list[int]]:
    out: list[list[int]] = []
    for v in sorted(vals):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def main() -> None:
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.physics.cv.live_atoms import LiveAtomTable

    global live_seq_names
    table = LiveAtomTable.from_boltz_structure(load_topo(TOPO)[0])
    ca_rows = [k for k in range(table.n_live) if table.is_protein[k] and str(table.atom_name[k]).upper() == "CA"]
    live_res = [int(table.resseq[k]) for k in ca_rows]
    live_seq_names = [str(table.res_name[k]).upper() for k in ca_rows]
    live_seq = gemmi.one_letter_code(live_seq_names)
    apo = np.load(APO)
    width = int(apo["x1"].shape[1])
    print(f"live layout {table.n_live} rows ({len(ca_rows)} residues); existing references {width} rows")

    # 1. check the mapping on 1EXM against the existing apo reference
    x_exm, m_exm, _, id_exm = place(table, live_res, live_seq, "1EXM")
    ca = np.array(ca_rows)
    ok = m_exm[ca] > 0
    ref_ca = apo["x1"][0][ca].astype(float)
    print(f"1EXM rebuilt: {int(ok.sum())} of {len(ca)} Cα placed, residue-name identity {100 * id_exm:.0f}%; "
          f"against the existing apo reference: Cα RMSD after superposition {kabsch_rmsd(x_exm[ca][ok], ref_ca[ok]):.3f} Å, "
          f"without superposition {np.sqrt(((x_exm[ca][ok] - ref_ca[ok]) ** 2).sum(1).mean()):.3f} Å")

    # 2. 1TUI
    x_tui, m_tui, pos_tui, id_tui = place(table, live_res, live_seq, "1TUI")
    print(f"1TUI placed: {int(m_tui.sum())} atoms, {int((m_tui[ca] > 0).sum())} of {len(ca)} Cα; residue-name identity {100 * id_tui:.0f}%")
    x_tui, m_tui = x_tui[:width], m_tui[:width]
    np.savez_compressed(OUT, x1=x_tui[None], atom_mask=m_tui[None], cache_version=np.array("holo-v17"),
                        x1_source=np.array("rcsb_heavy_aligned"), pdb_id=np.array("1TUI"),
                        target_name=np.array("cryptic_gdp_form"), h_provenance=np.array(""))
    print("wrote", OUT.relative_to(REPO))

    # 3. domain ranges in live numbering
    dom = {k: [r for r in live_res if r in pos_tui and lo <= pos_tui[r] <= hi] for k, (lo, hi) in DOMAINS.items()}
    spec = {"align": ranges(dom["II"] + dom["III"]), "measure": ranges(dom["I"])}
    print("live ranges: domain I", ranges(dom["I"]), "| II", ranges(dom["II"]), "| III", ranges(dom["III"]))
    (REPO / "cache/bm_targets/pilot/cryptic_domain_swing.json").write_text(json.dumps(spec))
    # 4. the CV on the two crystals themselves (GTP form vs GDP form), as it will be computed
    sel_a = np.isin(live_res, dom["II"] + dom["III"])
    sel_m = np.isin(live_res, dom["I"])
    both = (m_exm[ca] > 0) & (m_tui[ca] > 0)
    for name, mob in (("1EXM", x_exm), ("1TUI", x_tui)):
        for refname, ref in (("gtp_form (1EXM)", x_exm), ("gdp_form (1TUI)", x_tui)):
            a, m = sel_a & both, sel_m & both
            P, Q = mob[ca][a].astype(float), ref[ca][a].astype(float)
            pc, qc = P.mean(0), Q.mean(0)
            u, _, vt = np.linalg.svd((P - pc).T @ (Q - qc))
            d = np.sign(np.linalg.det(u @ vt))
            r = u @ np.diag([1, 1, d]) @ vt
            y = (mob[ca][m].astype(float) - pc) @ r + qc
            print(f"   {name} -> rmsd_to_{refname}: {np.sqrt(((y - ref[ca][m]) ** 2).sum(1).mean()):.2f} Å")


live_seq_names: list[str] = []

if __name__ == "__main__":
    main()

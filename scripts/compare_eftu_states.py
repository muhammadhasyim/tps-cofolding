#!/usr/bin/env python
"""Cryptic (EF-Tu) basins against the crystal GTP- and GDP-form structures.

The cryptic target's own references are both in the compact GTP-like form: 1EXM (T. thermophilus, GppNHp)
and 1HA3 (GDP, held in the GTP-like form by aurodox). The open GDP form is compared here against 1TUI
(T. aquaticus EF-Tu·GDP), with 1EFT (T. aquaticus EF-Tu·GppNHp) as the same protein's GTP form, so the
1EFT -> 1TUI difference is the real GTP -> GDP change on the same scale.

Residues are matched by a sequence alignment of each crystal chain to the model, on Cα. Domains are given in
T. aquaticus numbering (Polekhina et al. 1996): I 1-212, II 213-312, III 313-405.

    python scripts/compare_eftu_states.py [--out outputs/analysis/basin_structures/eftu_states.json]
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

import gemmi
import numpy as np

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO / "cache/eftu_states"
SEL = REPO / "outputs/analysis/basin_structures/selection.json"
REFS = {"1EXM": "T. th. GppNHp (target apo ref)", "1EFT": "T. aq. GppNHp (GTP form)", "1TUI": "T. aq. GDP (open GDP form)"}
DOMAINS = {"I": (1, 212), "II": (213, 312), "III": (313, 405)}
PROT = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


def fetch(pid: str) -> Path:
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / f"{pid}.cif"
    if not p.is_file():
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.cif", p)
    return p


def crystal_ca(pid: str) -> tuple[str, dict[int, np.ndarray]]:
    """First protein chain of a crystal: one-letter sequence by label_seq and Cα by label_seq."""
    st = gemmi.read_structure(str(fetch(pid)))
    st.setup_entities()
    st.remove_alternative_conformations()
    for ch in st[0]:
        pol = ch.get_polymer()
        if len(pol) < 300:
            continue
        ent = st.get_entity_of(pol)
        full = gemmi.one_letter_code(ent.full_sequence)
        ca = {int(r.label_seq): np.array(r["CA"][0].pos.tolist()) for r in pol if r.find_atom("CA", "*") and r.label_seq}
        return full, ca
    raise ValueError(f"{pid}: no protein chain")


def model_seq_ca(s: dict) -> tuple[str, np.ndarray, np.ndarray]:
    st = gemmi.read_structure(s["cif"])
    atoms = [(res.name, res.seqid.num, a.name) for ch in st[0] for res in ch for a in res]
    x = np.load(s["npz"])["coords"][s["row"]][: len(atoms)].astype(float)
    idx = [i for i, a in enumerate(atoms) if a[0] in PROT and a[2] == "CA"]
    seq = gemmi.one_letter_code([atoms[i][0] for i in idx])
    return seq, np.array([atoms[i][1] for i in idx]), x[idx]


def align_map(model_seq: str, ref_seq: str) -> dict[int, int]:
    """model index (0-based) -> reference label_seq (1-based) for aligned identical-or-substituted pairs."""
    res = gemmi.align_string_sequences(list(model_seq), list(ref_seq), [])
    a, b = res.add_gaps(model_seq, 1), res.add_gaps(ref_seq, 2)
    out, i, j = {}, 0, 0
    for ca, cb in zip(a, b):
        if ca != "-" and cb != "-":
            out[i] = j + 1
        i += ca != "-"
        j += cb != "-"
    return out


def rmsd(x: np.ndarray, y: np.ndarray) -> float:
    xc, yc = x - x.mean(0), y - y.mean(0)
    u, _, vt = np.linalg.svd(xc.T @ yc)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1, 1, d]) @ vt
    return float(np.sqrt(((xc @ r - yc) ** 2).sum(1).mean()))


def describe(coords: np.ndarray, dom: np.ndarray) -> dict:
    c = {k: coords[dom == k].mean(0) for k in DOMAINS}
    return {"I-II": float(np.linalg.norm(c["I"] - c["II"])), "I-III": float(np.linalg.norm(c["I"] - c["III"])),
            "II-III": float(np.linalg.norm(c["II"] - c["III"])), "rg": float(np.sqrt(((coords - coords.mean(0)) ** 2).sum(1).mean()))}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=REPO / "outputs/analysis/basin_structures/eftu_states.json")
    args = ap.parse_args()
    sel = json.loads(SEL.read_text())["cryptic"]
    refs = {pid: crystal_ca(pid) for pid in REFS}
    # every reference mapped onto 1TUI numbering through the model, so all comparisons use one residue set
    mseq, _, _ = model_seq_ca(sel["basins"][0]["rep"])
    maps = {pid: align_map(mseq, refs[pid][0]) for pid in REFS}
    to_tui = maps["1TUI"]
    common = [i for i in range(len(mseq)) if all(i in maps[p] and maps[p][i] in refs[p][1] for p in REFS)]
    dom = np.array([next(k for k, (lo, hi) in DOMAINS.items() if lo <= to_tui[i] <= hi) for i in common])
    ident = {p: sum(mseq[i] == refs[p][0][maps[p][i] - 1] for i in maps[p]) / len(maps[p]) for p in REFS}
    print(f"model {len(mseq)} residues; {len(common)} Cα matched in all three crystals; identity to "
          + ", ".join(f"{p} {100 * v:.0f}%" for p, v in ident.items()))
    print("domain sizes (matched Cα):", {k: int((dom == k).sum()) for k in DOMAINS})
    rc = {p: np.array([refs[p][1][maps[p][i]] for i in common]) for p in REFS}

    def compare(x: np.ndarray) -> dict:
        row = {}
        for p in REFS:
            row[p] = {"all": rmsd(x, rc[p]), **{k: rmsd(x[dom == k], rc[p][dom == k]) for k in DOMAINS},
                      "I+II": rmsd(x[(dom == "I") | (dom == "II")], rc[p][(dom == "I") | (dom == "II")])}
        return row

    out = {"refs": REFS, "identity": ident, "n_ca": len(common), "crystals": {}, "basins": []}
    print("\ncrystals against each other (Cα RMSD Å, whole / I / II / III / I+II) and shape")
    for p in REFS:
        out["crystals"][p] = {"shape": describe(rc[p], dom), "vs": compare(rc[p])}
        sh = out["crystals"][p]["shape"]
        print(f"  {p:5s} {REFS[p]:32s} I-II {sh['I-II']:4.1f} I-III {sh['I-III']:4.1f} II-III {sh['II-III']:4.1f} Rg {sh['rg']:4.1f} | "
              + " | ".join(f"vs {q} {v['all']:4.1f}/{v['I']:3.1f}/{v['II']:3.1f}/{v['III']:3.1f}/{v['I+II']:4.1f}" for q, v in out["crystals"][p]["vs"].items() if q != p))
    for k, b in enumerate(sel["basins"], 1):
        reps = [b["rep"]] + [m for m in b["members"] if m["id"] != b["rep"]["id"]][:47]
        rows = []
        for s in reps:
            _, _, x = model_seq_ca(s)
            x = x[common]
            rows.append({"shape": describe(x, dom), "vs": compare(x)})
        med = lambda f: float(np.median([f(r) for r in rows]))  # noqa: E731
        summ = {"n": len(rows), "shape": {k2: med(lambda r, k2=k2: r["shape"][k2]) for k2 in ("I-II", "I-III", "II-III", "rg")},
                "vs": {p: {k2: med(lambda r, p=p, k2=k2: r["vs"][p][k2]) for k2 in ("all", "I", "II", "III", "I+II")} for p in REFS}}
        out["basins"].append(summ)
        sh = summ["shape"]
        print(f"\nbasin {k} ({len(rows)} structures, medians): I-II {sh['I-II']:4.1f} I-III {sh['I-III']:4.1f} II-III {sh['II-III']:4.1f} Rg {sh['rg']:4.1f}")
        for p in REFS:
            v = summ["vs"][p]
            print(f"   vs {p} {REFS[p]:32s} whole {v['all']:4.1f} | I {v['I']:3.1f} | II {v['II']:3.1f} | III {v['III']:3.1f} | I+II {v['I+II']:4.1f}")
    args.out.write_text(json.dumps(out, indent=1))
    print("\nwrote", args.out)


if __name__ == "__main__":
    main()

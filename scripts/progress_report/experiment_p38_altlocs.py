"""Crystallographic populations of the p38alpha Tyr35 gate and DFG motif from alternate conformations.

Where a crystal structure models a residue in two conformations, the refined occupancies are the populations of those
conformations in that crystal. For every human p38alpha entry of the survey (UniProt Q16539,
``bio_insights/p38_pdb_survey.csv``) and every chain numbered as UniProt, each alternate conformation of Tyr35 and
of Phe169 is classified, after superposing the N-lobe on 1A9U (UniProt 13-31, 41-50, 55-73, 77-83, 88-103,
111-163):
* Tyr35: open when its hydroxyl lies more than ``TYR35_OPEN_A`` from its position in 1A9U (closed: within it),
  the definition of the paper's Tyr35 gate;
* Phe169: DFG-out when its CZ lies within ``DFG_OUT_A`` of the C-alpha of Lys53 (DFG-in crystals 14-17 A, DFG-out
  ~9 A).
Entries are split by the ATP-site occupant from the survey and by release before Boltz-2's cutoff.

    python -m scripts.progress_report.experiment_p38_altlocs [--download]
Writes outputs/analysis/experiment_check/p38_altlocs.json; entries cached in outputs/analysis/experiment_check/refs/p38_pdb/.
"""
from __future__ import annotations

import argparse
import csv
import json
import urllib.request
from pathlib import Path

import gemmi
import numpy as np

_REPO = Path(__file__).resolve().parents[2]
SURVEY = Path("/scratch/mh7373/tps-cofolding/outputs/analysis/bio_insights/p38_pdb_survey.csv")
PDB = _REPO / "outputs/analysis/experiment_check/refs/p38_pdb"
REF = _REPO / "outputs/analysis/experiment_check/refs/1A9U.cif"
OUT = _REPO / "outputs/analysis/experiment_check/p38_altlocs.json"
CUTOFF = "2023-06-01"
N_LOBE = [(13, 31), (41, 50), (55, 73), (77, 83), (88, 103), (111, 163)]
TYR35_OPEN_A = 5.0
DFG_OUT_A = 12.0
EXPECT = {35: "TYR", 53: "LYS", 168: "ASP", 169: "PHE"}


def fetch(pid: str) -> Path:
    f = PDB / f"{pid}.cif.gz"
    if not f.is_file():
        PDB.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid}.cif.gz", f)
    return f


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def residues(spans):
    return [r for a, b in spans for r in range(a, b + 1)]


def chain_atoms(ch) -> dict:
    """{resnum: (resname, {(atom, altloc): (xyz, occ, b)})} for the polymer residues of a chain."""
    out = {}
    for r in ch:
        if r.het_flag != "A" or r.seqid.icode != " ":
            continue
        d = out.setdefault(r.seqid.num, (r.name, {}))[1]
        for a in r:
            d[(a.name, a.altloc if a.altloc != "\0" else "")] = (np.array(a.pos.tolist()), a.occ, a.b_iso)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--download", action="store_true")
    a = ap.parse_args()
    rows = {}
    with SURVEY.open() as fh:
        for row in csv.DictReader(fh):
            rows.setdefault(row["pdb"], row)
    ref = chain_atoms(gemmi.read_structure(str(REF))[0]["A"])
    ref_ca = {r: v[1][("CA", "")][0] for r, v in ref.items() if ("CA", "") in v[1]}
    ref_oh = ref[35][1][("OH", "")][0]
    res = {"tyr35_open_A": TYR35_OPEN_A, "dfg_out_A": DFG_OUT_A, "cutoff": CUTOFF, "entries": {}, "missing": []}
    for pid, meta in sorted(rows.items()):
        try:
            f = fetch(pid) if a.download else PDB / f"{pid}.cif.gz"
            st = gemmi.read_structure(str(f))
        except Exception as e:  # noqa: BLE001 - a missing or unreadable entry is listed, not fatal
            res["missing"].append([pid, repr(e)[:120]])
            continue
        recs = []
        for ch in st[0]:
            at = chain_atoms(ch)
            if any(at.get(k, ("",))[0] != v for k, v in EXPECT.items()):
                continue
            core = [r for r in residues(N_LOBE) if r in ref_ca and ("CA", "") in at.get(r, ("", {}))[1]]
            if len(core) < 50:
                continue
            R, t = kabsch(np.array([at[r][1][("CA", "")][0] for r in core]), np.array([ref_ca[r] for r in core]))
            lys_ca = at[53][1].get(("CA", "")) or next(v for k, v in at[53][1].items() if k[0] == "CA")
            rec = {"chain": ch.name, "tyr35": [], "phe169": []}
            for (name, alt), (xyz, occ, b) in at[35][1].items():
                if name == "OH":
                    d = float(np.linalg.norm(xyz @ R.T + t - ref_oh))
                    rec["tyr35"].append({"altloc": alt, "occ": occ, "b": b, "oh_disp_A": round(d, 2),
                                         "state": "open" if d > TYR35_OPEN_A else "closed"})
            for (name, alt), (xyz, occ, b) in at[169][1].items():
                if name == "CZ":
                    d = float(np.linalg.norm(xyz - lys_ca[0]))
                    rec["phe169"].append({"altloc": alt, "occ": occ, "b": b, "cz_lys53ca_A": round(d, 2),
                                          "state": "out" if d < DFG_OUT_A else "in"})
            recs.append(rec)
        if recs:
            res["entries"][pid] = {"date": meta.get("date", ""), "resolution": st.resolution,
                                   "atp_site": meta.get("atp_site_ligand", ""), "lipid_site": meta.get("lipid_site_ligand", ""),
                                   "chains": recs}
    # summary: chains whose Tyr35 or Phe169 is modelled in two states, with the occupancy of each state
    summ = {"tyr35_two_states": [], "phe169_two_states": [], "tyr35_altloc_any": 0, "phe169_altloc_any": 0}
    for pid, e in res["entries"].items():
        for c in e["chains"]:
            for key, field in (("tyr35", "tyr35"), ("phe169", "phe169")):
                alts = c[field]
                if len(alts) > 1:
                    summ[f"{key}_altloc_any"] += 1
                states = {x["state"] for x in alts}
                if len(states) > 1:
                    occ = {s: round(sum(x["occ"] for x in alts if x["state"] == s), 2) for s in states}
                    summ[f"{key}_two_states"].append({"pdb": pid, "chain": c["chain"], "date": e["date"],
                                                      "resolution": e["resolution"], "atp_site": e["atp_site"],
                                                      "occupancy": occ})
    res["summary"] = summ
    OUT.write_text(json.dumps(res, indent=1, default=float))
    print("entries read", len(res["entries"]), "missing", len(res["missing"]))
    print("Tyr35 modelled with altlocs in", summ["tyr35_altloc_any"], "chains; in two states:")
    for x in summ["tyr35_two_states"]:
        print("  ", x)
    print("Phe169 modelled with altlocs in", summ["phe169_altloc_any"], "chains; in two states:")
    for x in summ["phe169_two_states"]:
        print("  ", x)


if __name__ == "__main__":
    main()

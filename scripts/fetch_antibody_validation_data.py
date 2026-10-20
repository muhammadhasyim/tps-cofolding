#!/usr/bin/env python
"""Experimental data for the rituximab CDR-H3 (Fv) and hinge (IgG1) studies, plus the NISTmAb Fv control.

Writes ``cache/antibody/``:

* ``pdb/<ID>.cif`` and ``pdb/<ID>.json``: mmCIF and the RCSB entry/entity record (title, method, resolution,
  release date, DOI, entity sequences with their chains).
* ``sasbdb/<ID>/``: the SASBDB summary JSON, the merged I(q) curve (``.dat``), P(r) (``.out``) and every
  deposited model.
* ``emdb/EMD-6099.json``: the tomography entry record.
* ``sequences.json``: full rituximab heavy and light chains, the Fv domains of both antibodies, CDR-H3 (Kabat
  H95-H102) and the IgG1 landmarks the inputs need (hinge and H-L cysteines, N297, Fab/Fc boundaries).
* ``literature_values.json``: numbers read from papers, each with its citation.
* ``manifest.json``: every file with its source URL and sha256.

Sequence sources and checks:

* The full-length rituximab heavy chain comes from the atomic model deposited with SASDMX3 (Belviso 2022, the
  model fitted to the SAXS curve). KEGG D02994 lists no sequence through its API and DrugBank refuses scripted
  access. The variable and CH1 part must equal the heavy chain of 4KAQ, 2OSL and 8VGN.
* The light chain comes from 4KAQ (213 residues). The SASDMX3 model lacks its first two residues; the rest must
  match.
* NISTmAb Fv: VH and VL of 5K8A.

Any mismatch stops the script.

    python scripts/fetch_antibody_validation_data.py
"""
from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
OUT = REPO / "cache/antibody"

#: PDB entries and what each one is for.
PDB = {
    "4KAQ": "rituximab Fab, apo (CDR-H3 state 'apo')",
    "2OSL": "rituximab Fab + CD20 epitope peptide (CDR-H3 state 'pep')",
    "8VGN": "rituximab Fab + CD20, cryo-EM (CDR-H3 state 'cd20'; released after Boltz-2's training cutoff)",
    "6VJA": "rituximab Fab + CD20, cryo-EM (same H3 state as 8VGN)",
    "6Y90": "rituximab Fab + CD20, cryo-EM (same H3 state as 8VGN)",
    "1HZH": "intact human IgG1 b12 (hinge geometry point)",
    "5DK3": "intact pembrolizumab IgG4 (hinge geometry point)",
    "8SJK": "intact pembrolizumab IgG4, second crystal form (hinge geometry point; dimer from crystal symmetry)",
    "5K8A": "NISTmAb Fab (rigid-H3 control reference)",
    "3QWO": "motavizumab Fab (NISTmAb variable region; control H3 state)",
    "3IXT": "motavizumab Fab + RSV F peptide (control H3 state)",
    "4JLR": "motavizumab Fab (control H3 state)",
    "9F90": "NISTmAb-variable-region Fab (control H3 state)",
    "6YWD": "NISTmAb-variable-region Fab (control H3 state)",
}

#: SASBDB entries.
SASBDB = {
    "SASDMX3": "intact rituximab IgG1, glycosylated (Belviso 2022): the Study B target curve",
    "SASDKB8": "A33 IgG1, glycosylated (Spiteri 2021): glycan-effect pair",
    "SASDKC8": "A33 IgG1, deglycosylated (Spiteri 2021): glycan-effect pair",
}

EMDB = {"EMD-6099": "individual-particle electron tomography of IgG1 h38C2, 120 single-molecule maps (Zhang 2015)"}

#: Numbers taken from papers (checked against the paper text on 19 Oct 2026).
LITERATURE = {
    "emd6099_hinge": {
        "citation": "Zhang X et al. (2015) Sci Rep 5:9803, doi:10.1038/srep09803; EMDB EMD-6099",
        "antibody": "h38C2, humanized IgG1",
        "n_maps": 120,
        "domain_centres": "mass centre of each domain: Fab1 = chains A+B residues 1-226, Fab2 = chains C+D "
                          "residues 1-226, Fc = chains B+D residues 237-444 (1IGT-based fits)",
        "fab_fab_distance_peak_A": [82.0, 2.5],
        "fab_fab_distance_peak_fraction": 0.176,
        "fab_fc_distance_peak_A": [85.0, 2.5],
        "fab_fc_distance_peak_fraction": 0.161,
        "interdomain_distance_range_A": [60.0, 120.0],
        "fab1_fc_fab2_angle_peak_deg": [56.6, 4.0],
        "fab1_fc_fab2_angle_peak_fraction": 0.288,
        "fab1_fc_fab2_angle_range_deg_over_90pct": [40.0, 72.0],
    },
    "crystal_hinge_points": {
        "citation": "computed from the deposited coordinates (Cα centres of mass) during planning, 19 Oct 2026; "
                    "recomputed by the validation script",
        "1HZH": {"fab_fab_A": 87.0, "fab1_fc_fab2_deg": 69.0},
        "5DK3": {"fab_fab_A": 68.0, "fab1_fc_fab2_deg": 60.0},
        "8SJK": {"fab_fab_A": 77.0, "fab1_fc_fab2_deg": 83.0},
    },
    "rituximab_saxs": {
        "citation": "Belviso BD et al. (2022) Front Mol Biosci 9:823174, doi:10.3389/fmolb.2022.823174; "
                    "SASBDB SASDMX3",
        "note": "Rg, Dmax and the CRYSOL fit of the deposited model are read from the SASBDB record in "
                "sasbdb/SASDMX3/summary.json, not typed here",
    },
    "nistmab_hdx": {
        "citation": "Hudgens JW et al. (2019) Anal Chem 91:7336, doi:10.1021/acs.analchem.9b01100 "
                    "(interlaboratory HDX-MS of the NISTmAb Fab)",
        "status": "dataset not fetched by this script; add its location here once identified",
    },
}

#: The IgG1 constant-region landmarks, found by motif in the heavy chain (EU numbering in the comments).
HINGE = "EPKSCDKTHTCPPCP"  # upper + core hinge, EU 216-230: C220 pairs with the light chain, C226/C229 with HC
FC_START = "GPSVFLFPPKP"  # lower hinge / CH2 start, EU 236-246
N297 = "QYNSTYRV"  # N297 is the N of NST, EU 297

UA = {"User-Agent": "tps-cofolding antibody data fetch (research)"}
manifest: list[dict] = []


def get(url: str) -> bytes:
    with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=120) as r:
        return r.read()


def save(rel: str, data: bytes, url: str) -> Path:
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
    manifest.append({"path": rel, "url": url, "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()})
    return p


def get_json(url: str) -> dict:
    return json.loads(get(url))


def fetch_pdb(pid: str) -> dict:
    url = f"https://files.rcsb.org/download/{pid}.cif"
    save(f"pdb/{pid}.cif", get(url), url)
    e = get_json(f"https://data.rcsb.org/rest/v1/core/entry/{pid}")
    rec = {
        "id": pid,
        "role": PDB[pid],
        "title": e["struct"]["title"],
        "method": e["exptl"][0]["method"],
        "resolution_A": (e.get("rcsb_entry_info", {}).get("resolution_combined") or [None])[0],
        "deposit_date": e["rcsb_accession_info"]["deposit_date"][:10],
        "release_date": e["rcsb_accession_info"]["initial_release_date"][:10],
        "doi": next((c.get("pdbx_database_id_doi") for c in e.get("citation", []) if c.get("id") == "primary"),
                    None),
        "entities": [],
    }
    for eid in e["rcsb_entry_container_identifiers"].get("polymer_entity_ids", []):
        p = get_json(f"https://data.rcsb.org/rest/v1/core/polymer_entity/{pid}/{eid}")
        rec["entities"].append({
            "entity": eid,
            "description": p["rcsb_polymer_entity"].get("pdbx_description"),
            "chains": p["rcsb_polymer_entity_container_identifiers"].get("auth_asym_ids"),
            "sequence": p["entity_poly"]["pdbx_seq_one_letter_code_can"],
        })
    save(f"pdb/{pid}.json", json.dumps(rec, indent=1).encode(), f"https://data.rcsb.org/rest/v1/core/entry/{pid}")
    return rec


def fetch_sasbdb(code: str) -> dict:
    url = f"https://www.sasbdb.org/rest-api/entry/summary/{code}/"
    s = get_json(url)
    save(f"sasbdb/{code}/summary.json", json.dumps(s, indent=1).encode(), url)
    for key, name in (("intensities_data", f"{code}.dat"), ("pddf_data", f"{code}_pr.out")):
        if s.get(key):
            save(f"sasbdb/{code}/{name}", get(s[key]), s[key])
    for i, fit in enumerate(s.get("fits") or [], 1):
        for j, m in enumerate(fit.get("models") or [], 1):
            if m.get("model_data"):
                save(f"sasbdb/{code}/fit{i}_model{j}{Path(m['model_data']).suffix}", get(m["model_data"]),
                     m["model_data"])
        if fit.get("fit_data"):
            save(f"sasbdb/{code}/fit{i}.fit", get(fit["fit_data"]), fit["fit_data"])
    return {
        "id": code,
        "role": SASBDB[code],
        "guinier_rg_nm": s.get("guinier_rg"),
        "guinier_rg_error_nm": s.get("guinier_rg_error"),
        "pddf_rg_nm": s.get("pddf_rg"),
        "dmax_nm": s.get("pddf_dmax"),
        "angular_unit": s.get("angular_unit"),
        "fits": [{"software": f.get("software"), "chi_square": f.get("chi_square_value")}
                 for f in s.get("fits") or []],
        "doi": (s.get("project") or {}).get("publication", {}).get("doi"),
    }


THREE = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
         "HIS": "H", "HSD": "H", "HSE": "H", "HSP": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M",
         "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V"}


def model_sequences(pdb: Path) -> dict[str, str]:
    """One-letter sequence of each protein segment of a CHARMM-style PDB (segment id in columns 73-76)."""
    seqs: dict[str, dict[str, str]] = {}
    for line in pdb.read_text().splitlines():
        if line.startswith(("ATOM", "HETATM")) and line[12:16].strip() == "CA" and line[17:21].strip() in THREE:
            seg = line[72:76].strip() or line[21]
            seqs.setdefault(seg, {})[line[22:27]] = THREE[line[17:21].strip()]
    return {k: "".join(v.values()) for k, v in seqs.items()}


def variable_domains(heavy: str, light: str) -> dict:
    """VH, VL and Kabat CDR-H3 by the conserved motifs: VH ends at the W-G-x-G-T-x-V-T-V-S-[SA] strand (H103-113),
    VL at F-G-x-G-T-K-[LV]-E-I-K (L98-107); CDR-H3 (H95-H102) lies between C92-x-x (H92-H94) and W103."""
    mh = re.search(r"WG.G[TS].V[TS]VS[SA]", heavy)
    ml = re.search(r"FG.GTK[LV]E[IL]K", light)
    if not mh or not ml:
        raise SystemExit("could not find the VH or VL end motif")
    vh, vl = heavy[: mh.end()], light[: ml.end()]
    c92 = vh.rfind("C", 0, mh.start())
    h3_start, h3_end = c92 + 3, mh.start()  # 0-based, end exclusive
    if not 5 <= h3_end - h3_start <= 25:
        raise SystemExit(f"implausible CDR-H3 length {h3_end - h3_start}")
    return {"vh": vh, "vl": vl, "cdr_h3": vh[h3_start:h3_end],
            "cdr_h3_vh_residues_1based": [h3_start + 1, h3_end]}


def igg1_landmarks(heavy: str, light: str) -> dict:
    """1-based residue numbers in the heavy and light chains of the cysteines, N297 and the Fab/Fc boundaries."""
    hinge, fc, n297 = heavy.find(HINGE), heavy.find(FC_START), heavy.find(N297)
    if min(hinge, fc, n297) < 0 or not light.endswith("C"):
        raise SystemExit("IgG1 landmark motif missing")
    return {
        "heavy_length": len(heavy),
        "light_length": len(light),
        "fab_heavy_last": hinge,  # last CH1 residue (the residue before E216)
        "hinge_first": hinge + 1,
        "fc_first": fc + 1,
        "hl_disulfide": {"heavy_cys": hinge + 5, "light_cys": len(light)},  # EU C220 - kappa C214
        "hh_disulfides": [hinge + 11, hinge + 14],  # EU C226, C229
        "n297": n297 + 3,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pdb = {pid: fetch_pdb(pid) for pid in PDB}
    sas = {code: fetch_sasbdb(code) for code in SASBDB}
    emdb = {}
    for code in EMDB:
        url = f"https://www.ebi.ac.uk/emdb/api/entry/{code}"
        save(f"emdb/{code}.json", get(url), url)
        emdb[code] = {"id": code, "role": EMDB[code]}

    def entity(pid: str, word: str) -> str:
        hits = [e["sequence"] for e in pdb[pid]["entities"] if word in (e["description"] or "").lower()]
        if len(hits) != 1:
            raise SystemExit(f"{pid}: expected one '{word}' entity, got {len(hits)}")
        return hits[0]

    model = model_sequences(OUT / "sasbdb/SASDMX3/fit1_model1.pdb")
    heavies = {s for s in model.values() if len(s) > 400}
    lights = {s for s in model.values() if len(s) < 250}
    if len(heavies) != 1 or len(lights) != 1:
        raise SystemExit(f"SASDMX3 model: expected one heavy and one light sequence, got {model}")
    heavy, model_light = heavies.pop(), lights.pop()
    light = entity("4KAQ", "light")
    if not light.endswith(model_light):
        raise SystemExit("SASDMX3 light chain is not a suffix of the 4KAQ light chain")
    vh_len = len(variable_domains(heavy, light)["vh"])
    ch1_differences = {}
    for pid in ("4KAQ", "2OSL", "8VGN"):
        fab_h = entity(pid, "heavy")
        if fab_h[:vh_len] != heavy[:vh_len]:
            raise SystemExit(f"{pid} heavy chain differs from the SASDMX3 heavy chain in VH")
        n = min(len(fab_h), heavy.find(HINGE) + len(HINGE))
        diffs = [f"{heavy[i]}{i + 1}{fab_h[i]}" for i in range(vh_len, n) if fab_h[i] != heavy[i]]
        if len(diffs) > 2:
            raise SystemExit(f"{pid} heavy chain differs from the SASDMX3 heavy chain in CH1: {diffs}")
        if diffs:
            ch1_differences[pid] = diffs
        if entity(pid, "light")[:107] != light[:107]:
            raise SystemExit(f"{pid} light chain differs from 4KAQ in VL")

    nist_h, nist_l = entity("5K8A", "heavy"), entity("5K8A", "lite")
    sequences = {
        "rituximab": {
            "heavy": heavy,
            "light": light,
            "sources": {"heavy": "SASDMX3 fit1_model1 (VH identical to 4KAQ/2OSL/8VGN)",
                        "light": "4KAQ entity 1 (the SASDMX3 model lacks residues 1-2)"},
            "ch1_differences_vs_crystal_fabs": ch1_differences,
            **variable_domains(heavy, light),
            "igg1": igg1_landmarks(heavy, light),
        },
        "nistmab": {"sources": {"heavy": "5K8A heavy chain", "light": "5K8A light chain"},
                    **variable_domains(nist_h, nist_l)},
    }
    save("sequences.json", json.dumps(sequences, indent=1).encode(), "derived")
    save("literature_values.json", json.dumps(LITERATURE, indent=1).encode(), "papers (see citations)")
    summary = {"pdb": pdb, "sasbdb": sas, "emdb": emdb}
    save("summary.json", json.dumps(summary, indent=1).encode(), "derived")
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))

    r = sequences["rituximab"]
    print(f"rituximab heavy {len(heavy)}, light {len(light)}; VH {len(r['vh'])}, VL {len(r['vl'])}; "
          f"CDR-H3 {r['cdr_h3']} ({len(r['cdr_h3'])}); landmarks {r['igg1']}")
    n = sequences["nistmab"]
    print(f"nistmab VH {len(n['vh'])}, VL {len(n['vl'])}; CDR-H3 {n['cdr_h3']} ({len(n['cdr_h3'])})")
    for pid, rec in pdb.items():
        print(f"{pid}  {rec['method']:<22} {rec['resolution_A']}  released {rec['release_date']}")
    for code, rec in sas.items():
        print(f"{code}  Rg {rec['guinier_rg_nm']} nm  Dmax {rec['dmax_nm']} nm  fits {rec['fits']}")
    print(f"{len(manifest)} files in {OUT}")


if __name__ == "__main__":
    sys.exit(main())

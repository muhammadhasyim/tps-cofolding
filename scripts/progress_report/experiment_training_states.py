"""Part B3 for the protein-state targets (EF-Tu, Src): does any training structure hold the model's states?

For a target, every protein chain released before Boltz-2's training cutoff (1 Jun 2023) whose sequence matches the
model's (RCSB sequence search, identity >= ``--min-identity``) is fetched as C-alpha only, its residues are mapped to
the model's by a global alignment, it is superposed on the model's rigid core, and each element of the target (EF-Tu
domain I; Src alphaC + activation segment, SH3, SH2, the SH2-kinase linker and the C-terminal tail) is compared, by
C-alpha RMSD in that frame, with the model's state means (weighted, from ``experiment_ensembles``) and with the two
crystals. An element counts only where at least ``MIN_COVER`` of its residues are resolved and mapped.

    python -m scripts.progress_report.experiment_training_states --target cryptic [--download]
Writes outputs/analysis/experiment_check/training/<target>.json; chains are cached under
outputs/analysis/experiment_check/refs/<target>_ca/.
"""
from __future__ import annotations

import argparse
import json
import time
import urllib.request
from pathlib import Path

import gemmi
import numpy as np
import yaml
from Bio import Align
from Bio.Align import substitution_matrices

_REPO = Path(__file__).resolve().parents[2]
ENS = _REPO / "outputs/analysis/experiment_check/ensembles"
OUT = _REPO / "outputs/analysis/experiment_check/training"
REFS = _REPO / "outputs/analysis/experiment_check/refs"
CUTOFF = "2023-06-01"
MIN_COVER = 0.7
#: per target: input YAML (the model's sequence), core spans and elements (model residue numbers), the states (labels
#: of the ensemble accumulators) and the method whose accumulator gives each state mean
TARGETS = {
    "cryptic": {"yaml": "data/boltz_yamls/pilot/eftu_cryptic.yaml", "core": [(211, 403)],
                "elements": {"domain_I": [(1, 210)]},
                "states": {"compact": "region_compact", "half_open": "region_half_open", "open": "region_open"}},
    "kinase": {"yaml": "data/boltz_yamls/pilot/src_dfg.yaml", "core": [(186, 220), (241, 320), (354, 440)],
               "elements": {"alphaC_Aloop": [(221, 240), (321, 353)], "SH3": [(3, 64)], "SH2": [(65, 166)],
                            "linker": [(167, 178)], "C_tail": [(440, 452)]},
               "states": {"basin1": "basin1"}},
}


def residues(spans):
    return [r for a, b in spans for r in range(a, b + 1)]


def kabsch(P, Q):
    pc, qc = P.mean(0), Q.mean(0)
    U, _s, Vt = np.linalg.svd((P - pc).T @ (Q - qc))
    D = np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return R, qc - R @ pc


def post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except Exception:  # noqa: BLE001 - transient network errors: retry, then raise
            if attempt == 2:
                raise
            time.sleep(5)
    return {}


def search(seq: str, identity: float) -> list[str]:
    q = {"query": {"type": "terminal", "service": "sequence",
                   "parameters": {"evalue_cutoff": 0.1, "identity_cutoff": identity, "sequence_type": "protein",
                                  "value": seq}},
         "request_options": {"results_content_type": ["experimental"], "return_all_hits": True},
         "return_type": "polymer_entity"}
    return [x["identifier"] for x in post("https://search.rcsb.org/rcsbsearch/v2/query", q).get("result_set", [])]


def entity_info(ids: list[str]) -> dict:
    out = {}
    for i in range(0, len(ids), 150):
        chunk = ids[i:i + 150]
        gq = ("{ polymer_entities(entity_ids: %s) { rcsb_id rcsb_polymer_entity_container_identifiers { entry_id "
              "asym_ids } rcsb_entity_source_organism { ncbi_scientific_name } entry { rcsb_accession_info { "
              "initial_release_date } exptl { method } rcsb_entry_info { resolution_combined } } } }"
              % json.dumps(chunk))
        for e in post("https://data.rcsb.org/graphql", {"query": gq})["data"]["polymer_entities"] or []:
            ent = e["entry"]
            out[e["rcsb_id"]] = {
                "entry": e["rcsb_polymer_entity_container_identifiers"]["entry_id"],
                "asym_ids": e["rcsb_polymer_entity_container_identifiers"]["asym_ids"],
                "organism": [o["ncbi_scientific_name"] for o in (e.get("rcsb_entity_source_organism") or [])],
                "release": ent["rcsb_accession_info"]["initial_release_date"][:10],
                "method": [x["method"] for x in ent["exptl"]],
                "resolution": (ent["rcsb_entry_info"].get("resolution_combined") or [None])[0]}
    return out


def fetch_ca(entry: str, asym: str, dest: Path) -> Path:
    f = dest / f"{entry}_{asym}.cif"
    if not f.is_file():
        dest.mkdir(parents=True, exist_ok=True)
        url = (f"https://models.rcsb.org/v1/{entry.lower()}/atoms?label_asym_id={asym}&label_atom_id=CA"
               f"&model_nums=1&encoding=cif")
        with urllib.request.urlopen(url, timeout=120) as r:
            f.write_bytes(r.read())
    return f


def read_ca(f: Path) -> tuple[str, np.ndarray]:
    doc = gemmi.cif.read(str(f))
    st = gemmi.make_structure_from_block(doc[0])
    seq, xyz = [], []
    for ch in st[0]:
        for r in ch:
            a = r.find_atom("CA", "*")
            info = gemmi.find_tabulated_residue(r.name)
            if a is None or info is None or not info.is_amino_acid():
                continue
            seq.append(info.one_letter_code.upper() if info.one_letter_code.isalpha() else "X")
            xyz.append(a.pos.tolist())
    return "".join(seq), np.array(xyz)


def mapping(model_seq: str, seq: str) -> tuple[dict[int, int], float]:
    """Model residue number (1-based) -> index into ``seq``, and the identity over aligned pairs."""
    al = Align.PairwiseAligner()
    al.mode = "global"
    al.substitution_matrix = substitution_matrices.load("BLOSUM62")
    al.open_gap_score, al.extend_gap_score = -10.0, -0.5
    a = al.align(model_seq, seq)[0]
    m, same = {}, 0
    for (s0, e0), (s1, e1) in zip(*a.aligned):
        for k in range(e0 - s0):
            m[s0 + k + 1] = s1 + k
            same += model_seq[s0 + k] == seq[s1 + k]
    return m, same / max(len(m), 1)


def per_sample(target: str, T: dict, kept: dict, n: int) -> dict:
    """Each i.i.d. structure of a state against every training chain: superpose the chain's core on the structure's
    core, then the C-alpha RMSD of each element; per state, the quantiles over structures of the distance to the
    nearest training chain and which chains are nearest. States are the regions of ``basin_fes_by_method.REGIONS``
    (EF-Tu) or the map's basins."""
    from scripts.progress_report.basin_fes_by_method import REGIONS, in_region
    from scripts.progress_report.convergence_basins import basin_of
    from scripts.progress_report.render_paper_insets import LIVE, Terminal

    rng = np.random.default_rng(20261020)
    Tm = Terminal(LIVE / f"{target}/iid")
    B = json.loads((_REPO / f"outputs/analysis/basin_fes/{target}.json").read_text())
    ca = {r: i for (c, r, at), i in Tm.atom_index().items() if c == "A" and at == "CA"}
    if target in REGIONS:
        xy = np.stack([Tm.col(B["cv_x"]), Tm.col(B["cv_y"])], 1)
        masks = {name: in_region(xy, r) for name, r in REGIONS[target].items()}
    else:
        lab = basin_of(Tm.cv, Tm.names, B)[0]
        masks = {f"basin{k}": lab == k for k in range(1, len(B["basins"]) + 1)}
    core_res = residues(T["core"])
    out = {}
    for state, mask in masks.items():
        rows = np.flatnonzero(mask)
        if len(rows) > n:
            rows = np.sort(rng.choice(rows, n, replace=False))
        if not len(rows):
            continue
        X = Tm.coords(rows)
        for el, spans in T["elements"].items():
            er = residues(spans)
            best = np.full(len(rows), np.inf)
            who = np.full(len(rows), "", dtype=object)
            for name, cmap in kept.items():
                cr = [r for r in core_res if r in cmap and r in ca]
                ee = [r for r in er if r in cmap and r in ca]
                if len(ee) < MIN_COVER * len(er):
                    continue
                Pc = np.array([cmap[r] for r in cr])
                Pe = np.array([cmap[r] for r in ee])
                for j, x in enumerate(X):
                    R, t = kabsch(Pc, x[[ca[r] for r in cr]])
                    d = float(np.sqrt((((Pe @ R.T + t) - x[[ca[r] for r in ee]]) ** 2).sum(1).mean()))
                    if d < best[j]:
                        best[j], who[j] = d, name
            ok = np.isfinite(best)
            if not ok.any():
                continue
            names, counts = np.unique(who[ok].astype(str), return_counts=True)
            order = np.argsort(counts)[::-1]
            out[f"{el}:{state}"] = {
                "n_structures": int(ok.sum()), "n_in_state": int(mask.sum()),
                "nearest_rmsd_A_q10_50_90": [float(x) for x in np.percentile(best[ok], [10, 50, 90])],
                "frac_within_2A": float((best[ok] <= 2).mean()), "frac_within_3A": float((best[ok] <= 3).mean()),
                "nearest_counts": [(str(names[i]), int(counts[i])) for i in order[:8]]}
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--target", required=True, choices=sorted(TARGETS))
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--min-identity", type=float, default=0.5)
    ap.add_argument("--max-chains", type=int, default=3, help="chains read per entity (copies in one entry)")
    ap.add_argument("--per-sample", action="store_true",
                    help="also compare each i.i.d. structure of every state with every training chain")
    ap.add_argument("--n-per-state", type=int, default=400, help="i.i.d. structures per state (all if fewer)")
    a = ap.parse_args()
    T = TARGETS[a.target]
    model_seq = yaml.safe_load((_REPO / T["yaml"]).read_text())["sequences"][0]["protein"]["sequence"]
    z = np.load(ENS / f"{a.target}__iid.npz")
    labels = [str(x) for x in z["labels"]]
    resn = np.asarray(z["resn"])
    means = {}
    for st, lab in T["states"].items():
        i = labels.index(lab)
        means[st] = z["S1"][i].sum(0) / z["S0"][i].sum()
    for k in z.files:
        if k.startswith("ref_"):
            ok = z[f"refmask_{k[4:]}"].astype(bool)
            x = np.where(ok[:, None], z[k], np.nan)
            core = ok & np.isin(resn, residues(T["core"]))
            R, t = kabsch(x[core], means[next(iter(means))][core])
            means[f"xtal_{k[4:]}"] = x @ R.T + t
    ref = means[next(iter(T["states"]))]
    cache = REFS / f"{a.target}_ca"
    idx_file = OUT / f"{a.target}_entities.json"
    if a.download or not idx_file.is_file():
        ids = search(model_seq, a.min_identity)
        info = entity_info(ids)
        OUT.mkdir(parents=True, exist_ok=True)
        idx_file.write_text(json.dumps(info, indent=1))
    info = json.loads(idx_file.read_text())
    pre = {k: v for k, v in info.items() if v["release"] < CUTOFF}
    res = {"target": a.target, "cutoff": CUTOFF, "min_identity": a.min_identity, "n_entities": len(info),
           "n_entities_pre_cutoff": len(pre), "frame": f"model core C-alpha, {T['core']}", "chains": []}
    core_res = residues(T["core"])
    kept: dict[str, dict[int, np.ndarray]] = {}  # chain -> model residue -> C-alpha, for the per-sample test
    for eid, v in sorted(pre.items()):
        for asym in v["asym_ids"][: a.max_chains]:
            try:
                f = fetch_ca(v["entry"], asym, cache) if a.download else cache / f"{v['entry']}_{asym}.cif"
                if not f.is_file():
                    continue
                seq, X = read_ca(f)
            except Exception as e:  # noqa: BLE001 - one bad chain must not stop the survey
                res["chains"].append({"entity": eid, "asym": asym, "error": repr(e)[:200]})
                continue
            if len(seq) < 30:
                continue
            m, ident = mapping(model_seq, seq)
            cr = [r for r in core_res if r in m and np.isfinite(ref[r - 1]).all()]
            rec = {"entity": eid, "entry": v["entry"], "asym": asym, "release": v["release"], "method": v["method"],
                   "organism": v["organism"], "identity": round(ident, 3), "n_res": len(seq),
                   "core_cover": len(cr) / len(core_res)}
            if rec["core_cover"] < MIN_COVER:
                res["chains"].append(rec)
                continue
            P = np.array([X[m[r]] for r in cr])
            Q = np.array([ref[r - 1] for r in cr])
            R, t = kabsch(P, Q)
            kept[f"{v['entry']}_{asym}"] = {r: X[m[r]] for r in m}
            rec["core_rmsd_A"] = float(np.sqrt((((P @ R.T + t) - Q) ** 2).sum(1).mean()))
            rec["elements"] = {}
            for el, spans in T["elements"].items():
                er = [r for r in residues(spans) if r in m]
                cover = len(er) / len(residues(spans))
                if cover < MIN_COVER:
                    continue
                Y = np.array([X[m[r]] for r in er]) @ R.T + t
                d = {}
                for st, M in means.items():
                    Z = np.array([M[r - 1] for r in er])
                    ok = np.isfinite(Z).all(1)
                    if ok.sum() >= MIN_COVER * len(er):
                        d[st] = float(np.sqrt(((Y[ok] - Z[ok]) ** 2).sum(1).mean()))
                rec["elements"][el] = {"cover": round(cover, 3), "rmsd_A": d}
            res["chains"].append(rec)
    # summary: per element and state, the closest training chain and how many lie within 2 and 4 A
    summ = {}
    for el in T["elements"]:
        for st in means:
            v = [(c["entry"] + "_" + c["asym"], c["elements"][el]["rmsd_A"][st], c["identity"]) for c in res["chains"]
                 if el in c.get("elements", {}) and st in c["elements"][el]["rmsd_A"]]
            if not v:
                continue
            v.sort(key=lambda e: e[1])
            summ[f"{el}:{st}"] = {"n_chains": len(v), "closest": v[:5],
                                  "n_within_2A": sum(x[1] <= 2 for x in v), "n_within_4A": sum(x[1] <= 4 for x in v)}
    res["summary"] = summ
    if a.per_sample:
        res["per_sample"] = per_sample(a.target, T, kept, a.n_per_state)
        for k, s in res["per_sample"].items():
            print("per-sample", k, {kk: vv for kk, vv in s.items() if kk != "nearest_counts"},
                  "nearest", s["nearest_counts"][:4])
    (OUT / f"{a.target}.json").write_text(json.dumps(res, indent=1))
    for k, s in summ.items():
        print(k, "n", s["n_chains"], "<=2A", s["n_within_2A"], "<=4A", s["n_within_4A"], "closest",
              [(c[0], round(c[1], 2), c[2]) for c in s["closest"][:3]])


if __name__ == "__main__":
    main()

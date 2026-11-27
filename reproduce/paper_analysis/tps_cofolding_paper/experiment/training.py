"""The states of the model against structures deposited before the training cutoff of Boltz-2.

``fetch_chains`` / ``deposited_states``  protein states (EF-Tu, Src): every chain related by sequence, superposed on
                                         the core of the model, against the mean structures of the states and
                                         against single generated structures;
``p38_precedents`` / ``tyr35_census``    p38alpha: which deposited entries hold each ligand arrangement of the
                                         model, and how often the Tyr35 gate is closed in deposited chains;
``mek1_scan`` / ``mek1_score`` / ``mek1_report``
                                         MAP2K1 with FZC: every training ligand of the systems similar to 7XLP,
                                         carried into the pocket of the model and compared with both poses.

Only :func:`fetch_chains` and :func:`mek1_scan` use the network (the search and file services of the RCSB); the
requests carry the sequence of the model or entry codes and nothing else.
"""
from __future__ import annotations

import csv
import json
import time
import urllib.request
from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.analysis import (
    DepositedSettings,
    ResidueMoments,
    chain_against_states,
    closest_chains,
    nearest_chain,
    nearest_summary,
    pocket_frame,
    read_ca_chain,
    residues_of,
    sequence_map,
    site_distances,
    state_census,
    superposition,
)
from tps_cofolding_paper.experiment.ensembles import cell_labels, cell_of, load_moments
from tps_cofolding_paper.experiment.tables import (
    CUTOFF,
    DEPOSITED,
    ENSEMBLES,
    MEK1,
    P38_SERIES,
    SEED,
    TYR35,
    package_table,
)
from tps_cofolding_paper.settings import MissingPaperData, PaperPaths

__all__ = [
    "NearestPass",
    "deposited_chains",
    "deposited_states",
    "fetch_chains",
    "mek1_frame",
    "mek1_report",
    "mek1_scan",
    "mek1_score",
    "model_sequence",
    "p38_precedents",
    "tyr35_census",
]

SEARCH = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL = "https://data.rcsb.org/graphql"
CA_ATOMS = "https://models.rcsb.org/v1/{entry}/atoms?label_asym_id={asym}&label_atom_id=CA&model_nums=1&encoding=cif"


def model_sequence(target: str, paths: PaperPaths) -> str:
    """The protein sequence the model was given for a target (the first protein of its input file)."""
    import yaml

    index = yaml.safe_load((paths.reproduce / "index.yaml").read_text())
    entries = index["cells"] if isinstance(index, dict) else index
    (boltz_input,) = {e["boltz_input"] for e in entries if e.get("target") == target}
    return yaml.safe_load(paths.indexed(boltz_input).read_text())["sequences"][0]["protein"]["sequence"]


def _post(url: str, payload: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"})
    for attempt in range(3):
        try:
            return json.load(urllib.request.urlopen(req, timeout=120))
        except Exception:  # noqa: BLE001 - a transient network error: try again, then raise
            if attempt == 2:
                raise
            time.sleep(5)
    return {}


def fetch_chains(target: str, paths: PaperPaths, log: Callable[[str], None] | None = None) -> Path:
    """Search the PDB for chains related to the model's sequence and fetch their C-alpha atoms.

    Writes ``deposited/<target>_entities.json`` (per entity: entry, chains, organism, release date, method,
    resolution) and one small mmCIF per chain under ``deposited/<target>_ca/`` in the ``data`` root. Files that
    are there are kept.
    """
    spec = DEPOSITED[target]
    seq = model_sequence(target, paths)
    q = {"query": {"type": "terminal", "service": "sequence",
                   "parameters": {"evalue_cutoff": 0.1, "identity_cutoff": spec.min_identity, "sequence_type": "protein", "value": seq}},
         "request_options": {"results_content_type": ["experimental"], "return_all_hits": True}, "return_type": "polymer_entity"}
    ids = [x["identifier"] for x in _post(SEARCH, q).get("result_set", [])]
    info: dict[str, Any] = {}
    for i in range(0, len(ids), 150):
        gq = ("{ polymer_entities(entity_ids: %s) { rcsb_id rcsb_polymer_entity_container_identifiers { entry_id "
              "asym_ids } rcsb_entity_source_organism { ncbi_scientific_name } entry { rcsb_accession_info { "
              "initial_release_date } exptl { method } rcsb_entry_info { resolution_combined } } } }" % json.dumps(ids[i:i + 150]))
        for e in _post(GRAPHQL, {"query": gq})["data"]["polymer_entities"] or []:
            ent = e["entry"]
            info[e["rcsb_id"]] = {
                "entry": e["rcsb_polymer_entity_container_identifiers"]["entry_id"],
                "asym_ids": e["rcsb_polymer_entity_container_identifiers"]["asym_ids"],
                "organism": [o["ncbi_scientific_name"] for o in (e.get("rcsb_entity_source_organism") or [])],
                "release": ent["rcsb_accession_info"]["initial_release_date"][:10],
                "method": [x["method"] for x in ent["exptl"]],
                "resolution": (ent["rcsb_entry_info"].get("resolution_combined") or [None])[0]}
    index = paths.deposited(f"{target}_entities.json")
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text(json.dumps(info, indent=1))
    folder = paths.deposited(f"{target}_ca")
    folder.mkdir(parents=True, exist_ok=True)
    for v in info.values():
        if v["release"] >= CUTOFF:
            continue
        for asym in v["asym_ids"][:spec.max_chains]:
            f = folder / f"{v['entry']}_{asym}.cif"
            if not f.is_file():
                with urllib.request.urlopen(CA_ATOMS.format(entry=v["entry"].lower(), asym=asym), timeout=120) as r:
                    f.write_bytes(r.read())
    if log:
        log(f"{target}: {len(info)} entities, chains under {folder}")
    return index


def _state_means(m: ResidueMoments, spec, core: list[int]) -> dict[str, np.ndarray]:
    """Mean C-alpha positions of every state, then every crystal superposed on the core of the first mean."""
    means = {st: m.mean(lab) for st, lab in spec.states.items()}
    first = next(iter(means.values()))
    for s in m.states:
        ok = m.refmask[s]
        x = np.where(ok[:, None], m.ref[s], np.nan)
        in_core = ok & np.isin(m.resn, core)
        R, t = superposition(x[in_core], first[in_core])
        means[f"xtal_{s}"] = x @ R.T + t
    return means


def deposited_chains(target: str, paths: PaperPaths, settings: DepositedSettings = DepositedSettings()
                     ) -> tuple[dict[str, Any], dict[str, dict[int, np.ndarray]]]:
    """Every fetched chain released before the cutoff against the mean structures of the states of the model.

    Returns the document (one record per chain, and per element and state the closest chains) and, for the
    chains that cover the core, ``chain -> residue of the model -> C-alpha position`` for the comparison with
    single structures.
    """
    spec = DEPOSITED[target]
    index = paths.deposited(f"{target}_entities.json")
    if not index.is_file():
        raise MissingPaperData(f"{index} is not there; run the command 'fetch-chains' for {target}")
    got = load_moments(target, "iid", paths)
    if got is None:
        raise MissingPaperData(f"the moments of {target} are not stored; run the command 'moments' first")
    m = got[0]
    core = residues_of(spec.core)
    means = _state_means(m, spec, core)
    by_residue = {st: dict(zip([int(r) for r in m.resn], M)) for st, M in means.items()}
    model_seq = model_sequence(target, paths)
    info = json.loads(index.read_text())
    pre = {k: v for k, v in info.items() if v["release"] < CUTOFF}
    res: dict[str, Any] = {"target": target, "cutoff": CUTOFF, "min_identity": spec.min_identity, "n_entities": len(info),
                           "n_entities_pre_cutoff": len(pre), "frame": f"model core C-alpha, {[list(s) for s in spec.core]}", "chains": []}
    kept: dict[str, dict[int, np.ndarray]] = {}
    for eid, v in sorted(pre.items()):
        for asym in v["asym_ids"][:spec.max_chains]:
            f = paths.deposited(f"{target}_ca", f"{v['entry']}_{asym}.cif")
            if not f.is_file():
                continue
            try:
                seq, X = read_ca_chain(f)
            except Exception as e:  # noqa: BLE001 - one unreadable chain must not stop the survey
                res["chains"].append({"entity": eid, "asym": asym, "error": repr(e)[:200]})
                continue
            if len(seq) < settings.min_length:
                continue
            mp, ident = sequence_map(model_seq, seq, settings)
            rec = {"entity": eid, "entry": v["entry"], "asym": asym, "release": v["release"], "method": v["method"],
                   "organism": v["organism"], "identity": round(ident, 3), "n_res": len(seq),
                   **chain_against_states(X, mp, by_residue, core, spec.elements, settings)}
            if "elements" in rec:
                kept[f"{v['entry']}_{asym}"] = {r: X[mp[r]] for r in mp}
            res["chains"].append(rec)
    res["summary"] = closest_chains(res["chains"], list(spec.elements), list(means))
    return res, kept


class NearestPass:
    """Single structures of every state against every deposited chain (:func:`tps_cofolding.analysis.nearest_chain`).

    The states are the labels of the moments (regions or basins) over the rows up to the analysed round; of a
    state with more structures than the table allows, that many are drawn with the seed of the tables.
    """

    def __init__(self, target: str, paths: PaperPaths, kept: dict[str, dict[int, np.ndarray]], *, round: np.ndarray, cv: np.ndarray,
                 names, atom_index: dict, settings: DepositedSettings = DepositedSettings()) -> None:
        self.spec, self.kept, self.settings = DEPOSITED[target], kept, settings
        cell = cell_of(target, "iid", paths)
        ens_spec = ENSEMBLES[target]
        self.ca = {r: i for (c, r, a), i in atom_index.items() if c == ens_spec.chain and a == "CA"}
        n = int((np.asarray(round) <= cell.analysed_round).sum())
        labels, masks = cell_labels(cell.stored_target, ens_spec, np.asarray(cv, dtype=float)[:n], list(names))
        rng = np.random.default_rng(SEED)
        prefix = "region_" if ens_spec.regions else ""
        self.rows: dict[str, np.ndarray] = {}
        self.n_in_state: dict[str, int] = {}
        for lab, mask in zip(labels, masks):
            if lab == "all" or not lab.startswith(prefix or "basin"):
                continue
            rows = np.flatnonzero(mask)
            if len(rows) > self.spec.n_per_state:
                rows = np.sort(rng.choice(rows, self.spec.n_per_state, replace=False))
            if len(rows):
                self.rows[lab[len(prefix):]], self.n_in_state[lab[len(prefix):]] = rows, int(mask.sum())
        self.wanted = np.unique(np.concatenate(list(self.rows.values()))) if self.rows else np.zeros(0, int)
        self.X: dict[int, np.ndarray] = {}

    def add(self, lo: int, X: np.ndarray) -> None:
        a, b = np.searchsorted(self.wanted, [lo, lo + len(X)])
        for row in self.wanted[a:b]:
            self.X[int(row)] = np.asarray(X[row - lo], dtype=float)

    def finish(self) -> dict[str, Any]:
        core = residues_of(self.spec.core)
        out: dict[str, Any] = {}
        for state, rows in self.rows.items():
            X = np.array([self.X[int(r)] for r in rows])
            for el, spans in self.spec.elements.items():
                best, who = nearest_chain(X, self.ca, self.kept, core, residues_of(spans), self.settings)
                s = nearest_summary(best, who, self.n_in_state[state])
                if s is not None:
                    out[f"{el}:{state}"] = s
        return out


def deposited_states(target: str, paths: PaperPaths, per_structure: bool = True, log: Callable[[str], None] | None = None) -> dict[str, Any]:
    """The whole comparison of one target with deposited chains; with ``per_structure`` the terminal ensemble of
    its independent generation is read for the structures of every state."""
    from tps_cofolding.analysis import TerminalEnsemble
    from tps_cofolding_paper.experiment.ensembles import feed

    res, kept = deposited_chains(target, paths)
    if per_structure:
        ens = TerminalEnsemble(paths.run_dir(cell_of(target, "iid", paths).archived_run))
        p = NearestPass(target, paths, kept, round=ens.round, cv=ens.cv, names=ens.names, atom_index=ens.atom_index())
        feed(ens, [p], log=log)
        res["per_sample"] = p.finish()
    return res


# ------------------------------------------------------------------------------------------------- p38alpha
def p38_precedents() -> dict[str, Any]:
    """Which entries of human p38alpha deposited before the cutoff hold each ligand arrangement of the model.

    From the survey of the entries shipped with this package (``p38_survey.tsv``: deposition date, the molecule
    at the ATP site and the molecule in the lipid pocket of the C-lobe): 4-FPP at the ATP site; 4-FPP in the
    lipid pocket with the ATP site empty or filled; a pyridinylimidazole of the series of SB203580 at the ATP
    site with 4-FPP, or with any ligand, in the lipid pocket; and one of that series in the lipid pocket.
    """
    rows = {r["pdb"]: r for r in package_table("p38_survey.tsv")}
    pre = [r for r in rows.values() if r["date"] and r["date"] < CUTOFF]

    def entries(test) -> list[dict[str, str]]:
        return [{k: r[k] for k in ("pdb", "date", "atp_site_ligand", "lipid_site_ligand")} for r in pre if test(r["atp_site_ligand"], r["lipid_site_ligand"])]

    counts: dict[str, int] = defaultdict(int)
    for r in pre:
        if r["lipid_site_ligand"]:
            counts[r["lipid_site_ligand"]] += 1
    return {"cutoff": CUTOFF, "n_entries": len(rows), "n_pre_cutoff": len(pre),
            "p38_gg5": {"atp_site_4fpp": entries(lambda a, l: a == "GG5"),
                        "lipid_site_4fpp_atp_empty": entries(lambda a, l: l == "GG5" and a == ""),
                        "lipid_site_4fpp_atp_occupied": entries(lambda a, l: l == "GG5" and a != "")},
            "p38_sb2_gg5": {"sb_series_atp_and_4fpp_lipid": entries(lambda a, l: a in P38_SERIES and l == "GG5"),
                            "sb_series_atp_any_lipid_ligand": entries(lambda a, l: a in P38_SERIES and l != ""),
                            "sb203580_at_lipid_site": entries(lambda a, l: l in P38_SERIES),
                            "lipid_site_ligands": dict(sorted(counts.items(), key=lambda kv: -kv[1]))}}


def tyr35_census() -> dict[str, Any]:
    """How often the Tyr35 gate of human p38alpha is closed in chains deposited before the cutoff.

    From the table of chains shipped with this package (``p38_tyr35_chains.tsv``: release date, method, the
    displacement of the Tyr35 hydroxyl from its position in 1A9U, and what occupies the pockets): over all chains
    that resolve the side chain, and over those with no small molecule in the ATP site or the lipid pocket.
    """
    rows = [r for r in package_table("p38_tyr35_chains.tsv")
            if r["is_q16539"] == "True" and r["release_date"] < CUTOFF and r["method"] in TYR35["methods"]]
    resolved = [r for r in rows if r["oh_disp"] not in ("", "nan")]
    closed = lambda rs: state_census([float(r["oh_disp"]) <= TYR35["closed_within"] for r in rs])  # noqa: E731
    empty = [r for r in resolved if r["occupant_cat"] in TYR35["both_pockets_empty"]]
    return {"cutoff": CUTOFF, "closed_within_A": TYR35["closed_within"], "n_chains": len(rows),
            "n_entries": len({r["pdb"] for r in rows}), "all": closed(resolved), "both_pockets_empty": closed(empty)}


# ------------------------------------------------------------------------------------------- MAP2K1 with FZC
def mek1_frame(paths: PaperPaths, settings: DepositedSettings = DepositedSettings()) -> dict[str, Any]:
    """State 2 of the model as the frame, and the ligand of state 1 carried into it through the pocket C-alphas
    (the residues with a C-alpha within the pocket radius of the ligand of state 2)."""
    from tps_cofolding.cvs.sucos import reference as sr

    s1, s2 = (paths.structure(MEK1["landscape"], s) for s in MEK1["states"])
    (c2,), (l2,) = sr.read_system(s2, ligand_code=MEK1["ligand"])
    (c1,), (l1,) = sr.read_system(s1, ligand_code=MEK1["ligand"])
    if c1.seq != c2.seq or l1.names != l2.names:
        raise ValueError("the two representative structures differ in sequence or ligand atoms")
    d = np.linalg.norm(c2.ca[:, None] - l2.xyz[None], axis=-1).min(1)
    pocket = np.where(d < MEK1["pocket_radius"])[0]
    rot, cm, ct = sr._kabsch(c1.ca[pocket], c2.ca[pocket])
    ca1 = (c1.ca - cm) @ rot.T + ct
    return {"chain": c2, "pocket": pocket, "names": l2.names, "elements": l2.elements, "S2": l2.xyz, "S1": (l1.xyz - cm) @ rot.T + ct,
            "pocket_rmsd_S1_S2": float(np.sqrt(((ca1[pocket] - c2.ca[pocket]) ** 2).sum(1).mean()))}


def mek1_entry(pdb: str, rows: list[dict], frame: dict[str, Any], settings: DepositedSettings = DepositedSettings()) -> list[dict]:
    """All training systems of one PDB entry (one download): each ligand in the frame of the model with how close
    its atoms come to the amine of each state and how much of the ring and of the whole ligand they cover."""
    from tps_cofolding.cvs.sucos import reference as sr

    out = []
    try:
        path = sr.entry_path(pdb)
    except Exception as exc:  # noqa: BLE001
        return [{"system": r["target_system"], "status": f"fetch: {type(exc).__name__}"} for r in rows]
    q, names = frame["chain"], frame["names"]
    ring, amine = [names.index(n) for n in MEK1["ring"]], names.index(MEK1["amine"])
    for r in rows:
        sid = r["target_system"]
        base = {"system": sid, "pdb": pdb.upper(), "release": r["target_release_date"], "protein_fident": float(r["protein_fident_max"]),
                "tanimoto": float(r["topological_tanimoto"] or "nan"), "sucos_shape_xtal": float(r["sucos_shape"] or "nan")}
        try:
            _, _, rec, lig = sr.rnp_system_parts(sid)
            chains, ligs = sr.read_system(path, receptor_subchains=rec, ligand_subchains=lig)
        except Exception as exc:  # noqa: BLE001
            out.append({**base, "status": f"read: {type(exc).__name__}"})
            continue
        best = None
        for rc in chains:
            pairs, tm = sr.structure_refined_alignment(q, rc)
            if best is None or tm > best[1]:
                best = (pairs, tm, rc)
        if best is None or best[1] < MEK1["min_tm"] or not ligs:
            out.append({**base, "status": "no alignment" if ligs else "no ligand"})
            continue
        pairs, tm, rc = best
        fr = pocket_frame(q.ca, rc.ca, pairs, frame["pocket"], settings)
        if fr is None:
            out.append({**base, "status": "pocket not aligned", "tm": tm})
            continue
        rot, cm, ct, dev = fr
        for k, lg in enumerate(ligs):
            heavy = [i for i, e in enumerate(lg.elements) if e not in {"H", "D"}]
            if len(heavy) < MEK1["min_heavy"]:
                continue
            xyz = (lg.xyz[heavy] - cm) @ rot.T + ct
            el, nm = [lg.elements[i] for i in heavy], [lg.names[i] for i in heavy]
            row = {**base, "status": "ok", "tm": round(tm, 3), "n_pocket_pairs": int(len(dev)),
                   "pocket_rmsd": round(float(np.sqrt((dev ** 2).mean())), 3), "ligand": lg.code, "lig_index": k, "n_heavy": len(heavy)}
            for s in MEK1["states"]:
                row.update({f"{key}_{s}": v for key, v in site_distances(frame[s], amine, ring, xyz, el, nm, settings).items()})
            row["_xyz"], row["_el"], row["_nm"] = xyz.astype(np.float32), el, nm
            out.append(row)
    return out


def mek1_scan(paths: PaperPaths, entries: list[str] | None = None, log: Callable[[str], None] | None = None) -> Path:
    """Scan the training systems similar to 7XLP (all entries of the list released before the cutoff, or the
    given ones). Writes ``scan.csv``, ``ligands.npz`` and ``frame.json``. Entries are fetched from the RCSB into
    the cache of :mod:`tps_cofolding.cvs.sucos.reference` unless they are there."""
    out = paths.mek1_precedent_dir
    out.mkdir(parents=True, exist_ok=True)
    jobs: dict[str, list[dict]] = defaultdict(list)
    with paths.sucos_ref(MEK1["neighbours"]).open() as fh:
        for row in csv.DictReader(fh):
            if row["target_release_date"] < CUTOFF:
                jobs[row["target_system"][:4]].append(row)
    n_systems, n_entries = sum(map(len, jobs.values())), len(jobs)
    if entries is not None:
        jobs = {k: v for k, v in jobs.items() if k.upper() in {e.upper() for e in entries}}
    frame = mek1_frame(paths)
    rows: list[dict] = []
    for i, (pdb, js) in enumerate(sorted(jobs.items())):
        rows += mek1_entry(pdb, js, frame)
        if log and (i + 1) % 200 == 0:
            log(f"  {i + 1} entries, {len(rows)} rows")
    keys = [k for k in dict.fromkeys(k for r in rows for k in r) if not k.startswith("_")]
    with (out / "scan.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    ok = [r for r in rows if r.get("status") == "ok"]
    np.savez_compressed(out / "ligands.npz", key=np.asarray([f"{r['system']}|{r['lig_index']}|{r['ligand']}" for r in ok]),
                        offsets=np.cumsum([0] + [len(r["_xyz"]) for r in ok]),
                        xyz=np.concatenate([r["_xyz"] for r in ok]) if ok else np.zeros((0, 3), np.float32),
                        el=np.asarray([e for r in ok for e in r["_el"]]), name=np.asarray([n for r in ok for n in r["_nm"]]))
    (out / "frame.json").write_text(json.dumps({
        "names": frame["names"], "elements": frame["elements"], "S1": frame["S1"].tolist(), "S2": frame["S2"].tolist(),
        "pocket_residues_model_numbering": (frame["pocket"] + 1).tolist(), "pocket_rmsd_S1_S2": frame["pocket_rmsd_S1_S2"],
        "n_systems": n_systems, "n_entries": n_entries}))
    return out / "scan.csv"


def atom_kinds(mol: Any) -> dict[str, str]:
    """What kind of polar atom every nitrogen and oxygen of a ligand is, by atom name: amine, cation, aromatic N,
    amide/other N; hydroxyl, phosphate/sulfate O, ether O, carbonyl/carboxylate O."""
    from rdkit import Chem

    amine = Chem.MolFromSmarts("[NX3;!$(N-C=[O,S,N]);!$(N-a);!$(N-S);!$(N=*)]")
    cation = Chem.MolFromSmarts("[NX4+,$([NX3]-C(=[NH2+])),$([NX3]=C)]")
    hits_a = {i for (i,) in mol.GetSubstructMatches(amine)}
    hits_c = {i for (i,) in mol.GetSubstructMatches(cation)}
    kinds = {}
    for a in mol.GetAtoms():
        if a.GetSymbol() == "N":
            k = "amine" if a.GetIdx() in hits_a else "cation" if a.GetIdx() in hits_c else "aromatic N" if a.GetIsAromatic() else "amide/other N"
        elif a.GetSymbol() == "O":
            nb = [n.GetSymbol() for n in a.GetNeighbors()]
            k = ("hydroxyl" if a.GetDegree() == 1 and a.GetTotalNumHs() >= 1 and "P" not in nb and "S" not in nb
                 else "phosphate/sulfate O" if ("P" in nb or "S" in nb) else "ether O" if a.GetDegree() == 2 else "carbonyl/carboxylate O")
        else:
            continue
        kinds[a.GetProp("_Name")] = k
    return kinds


def mek1_score(paths: PaperPaths, log: Callable[[str], None] | None = None) -> Path:
    """SuCOS of both poses of the model against every scanned training ligand where it lies (no overlay), and
    the kind of its nitrogens and oxygens. Writes ``scores.json``."""
    from tps_cofolding.cvs.sucos import reference as sr
    from tps_cofolding.cvs.sucos.rdkit_exact import oracle

    out = paths.mek1_precedent_dir
    fr = json.loads((out / "frame.json").read_text())
    base = sr.ccd_mol(MEK1["ligand"])
    poses = {s: sr.mol_with_coords(base, fr["names"], np.asarray(fr[s])) for s in MEK1["states"]}
    res = []
    with np.load(out / "ligands.npz") as z:
        off = z["offsets"]
        for i, key in enumerate(z["key"]):
            a, b = int(off[i]), int(off[i + 1])
            rec: dict[str, Any] = {"key": str(key)}
            try:
                mol = sr.mol_with_coords(sr.ccd_mol(str(key).split("|")[2]), [str(n) for n in z["name"][a:b]], z["xyz"][a:b].astype(float))
            except Exception as exc:  # noqa: BLE001 - missing atoms, odd components
                rec["error"] = type(exc).__name__
                res.append(rec)
                continue
            rec["kinds"] = atom_kinds(mol)
            for s in MEK1["states"]:
                try:
                    su, fm, pr = oracle.sucos_score(poses[s], mol)
                    rec[f"sucos_{s}"], rec[f"feat_{s}"], rec[f"protrude_{s}"] = float(su), float(fm), float(pr)
                except Exception as exc:  # noqa: BLE001
                    rec["error"] = f"sucos: {type(exc).__name__}"
            res.append(rec)
            if log and (i + 1) % 500 == 0:
                log(f"  {i + 1} / {len(z['key'])}")
    (out / "scores.json").write_text(json.dumps(res))
    return out / "scores.json"


def mek1_report(paths: PaperPaths) -> dict[str, Any]:
    """What the scan says about the second pose, from ``scan.csv``, ``ligands.npz``, ``frame.json`` and
    ``scores.json``:

    * the training ligands with the highest SuCOS against each pose (one per entry);
    * the highest topological Tanimoto similarity to FZC of a ligand on another protein;
    * among the MEK1 entries with a nucleotide, in how many the ribose hydroxyl lies within the site distance of
      the amine of each state, and in how many any nitrogen or oxygen of the nucleotide does;
    * among the other proteins, in how many entries an amine or cationic nitrogen of an inhibitor is the nearest
      polar atom of the amine of each state and lies within the site distance;
    * the distances from the amine of each state to the nitrogen and oxygen nearest to it in the sibling
      inhibitor.
    """
    out = paths.mek1_precedent_dir
    fr = json.loads((out / "frame.json").read_text())
    with (out / "scan.csv").open() as fh:
        rows = [r for r in csv.DictReader(fh) if r["status"] == "ok"]
    scores = {r["key"]: r for r in json.loads((out / "scores.json").read_text())}
    amine = fr["names"].index(MEK1["amine"])
    site = {s: np.asarray(fr[s])[amine] for s in MEK1["states"]}
    lig: dict[str, tuple[np.ndarray, list[str], list[str]]] = {}
    with np.load(out / "ligands.npz") as z:
        off = z["offsets"]
        for i, key in enumerate(z["key"]):
            a, b = int(off[i]), int(off[i + 1])
            lig[str(key)] = (z["xyz"][a:b].astype(float), [str(e) for e in z["el"][a:b]], [str(n) for n in z["name"][a:b]])
    for r in rows:
        r["key"] = f"{r['system']}|{int(float(r['lig_index']))}|{r['ligand']}"
        r["mek"] = float(r["protein_fident"]) >= MEK1["mek1_identity"]
        r["nuc"] = r["ligand"] in MEK1["nucleotides"]
    within = MEK1["site_within"]
    rep: dict[str, Any] = {"n_systems": fr.get("n_systems"), "n_entries": fr.get("n_entries"), "n_ligands": len(rows),
                           "pocket_residues": len(fr["pocket_residues_model_numbering"]), "pocket_rmsd_S1_S2": fr["pocket_rmsd_S1_S2"]}
    best: dict[str, dict[str, float]] = {}
    for r in rows:
        sc = scores.get(r["key"], {})
        if all(f"sucos_{s}" in sc for s in MEK1["states"]):
            cur = best.get(r["pdb"])
            top = MEK1["states"][-1]
            if cur is None or sc[f"sucos_{top}"] > cur[f"sucos_{top}"]:
                best[r["pdb"]] = {"ligand": r["ligand"], **{f"sucos_{s}": sc[f"sucos_{s}"] for s in MEK1["states"]}}
    rep["sucos_highest"] = [{"pdb": p, **v} for p, v in sorted(best.items(), key=lambda kv: -kv[1][f"sucos_{MEK1['states'][-1]}"])[:5]]
    other = [float(r["tanimoto"]) for r in rows if not r["mek"] and r["tanimoto"] not in ("", "nan")]
    rep["tanimoto_highest_other_protein"] = max(other) / 100.0 if other else None
    nuc = [r for r in rows if r["mek"] and r["nuc"]]
    rep["mek1_entries"] = len({r["pdb"] for r in rows if r["mek"]})
    rep["mek1_nucleotide_entries"] = len({r["pdb"] for r in nuc})
    rep["ribose_hydroxyl_within"], rep["nucleotide_polar_atom_within"], rep["other_protein_amine_within"] = {}, {}, {}
    for s in MEK1["states"]:
        rep["nucleotide_polar_atom_within"][s] = len({r["pdb"] for r in nuc if float(r[f"d_polar_{s}"]) <= within})
        hit = set()
        for r in nuc:
            xyz, _el, nm = lig[r["key"]]
            d = [np.linalg.norm(xyz[i] - site[s]) for i, n in enumerate(nm) if n == MEK1["ribose_atom"]]
            if d and min(d) <= within:
                hit.add(r["pdb"])
        rep["ribose_hydroxyl_within"][s] = len(hit)
        hit = set()
        for r in rows:
            if r["mek"] or r["nuc"] or float(r[f"d_polar_{s}"]) > within:
                continue
            kind = scores.get(r["key"], {}).get("kinds", {}).get(r[f"polar_atom_{s}"].split(":", 1)[-1])
            if kind in ("amine", "cation"):
                hit.add(r["pdb"])
        rep["other_protein_amine_within"][s] = len(hit)
    sib = [r for r in rows if r["pdb"] == MEK1["sibling"]]
    if sib:
        xyz, el, _nm = lig[sib[0]["key"]]
        rep["sibling"] = {"pdb": MEK1["sibling"], "ligand": sib[0]["ligand"],
                          **{f"amine_{s}_to_nearest_{e}": float(min(np.linalg.norm(xyz[i] - site[s]) for i, x in enumerate(el) if x == e))
                             for s in MEK1["states"] for e in ("N", "O")}}
    return rep

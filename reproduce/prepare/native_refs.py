"""Reference coordinates ``<name>_native_x1.npz`` of the matrix and two-site campaigns, in the model's atom order.

Each file holds ``x1`` (1, N, 3) in angstrom in the atom order of a prepared Boltz-2 structure, ``atom_mask``
(1, N) and its provenance (``tps_cofolding.io.native_cache``). The builders, one subcommand each:

``pilot``       ``bm_targets/pilot/{cryptic_apo,cryptic_holo}_native_x1.npz`` (EF-Tu, 1EXM / 1HA3) and
                ``{kinase_dfg_in,kinase_dfg_out}_native_x1.npz`` (Src, 2SRC / 1Y57): the heavy atoms of chain A of
                the crystal (PDB format) placed on the prepared structure by a local sequence alignment; atoms the
                crystal lacks keep the prepared coordinates. The released files mark every atom in ``atom_mask``
                (they were written on 24 Jul 2026, before the first commit of the code; 92 atoms of cryptic_holo and
                31/30 of kinase_dfg_in/out are not from the crystal); ``--mask placed`` marks only the placed atoms. From ``scripts/prep_pilot_cryptic_apo_holo.py``,
                ``scripts/prep_pilot_kinase_dfg.py`` and ``tps_cofolding.data.pilot_prep`` of the working repository.
``eftu-gdp``    ``bm_targets/pilot/cryptic_gdp_form_native_x1.npz`` (1TUI, T. aquaticus EF-Tu with GDP) and the
                domain frame ``cryptic_domain_swing.json`` of the domain-swing CVs (domains II+III superposed,
                domain I read; live numbering). Crystal residues are placed on the live residues by a gemmi sequence
                alignment; a residue whose name differs keeps only its backbone. From
                ``scripts/build_eftu_gdp_reference.py``.
``p38-dfg``     ``bm_targets/twosite/{p38_dfg_in,p38_dfg_out}_native_x1.npz`` (1A9U / 1KV2) on the ligand-free
                p38alpha structure and ``p38_dfg_frames.json``, the same way. From ``scripts/build_p38_dfg_references.py``.
``mek1``        ``bm_targets/hero/mek1_fzc_7xlp_bound_heavy_native_x1.npz``: the protein and FZC heavy atoms of 7XLP
                mapped onto the prepared MAP2K1 structure by ``tps_cofolding.io.deposited_holo``. Atoms 7XLP does
                not resolve (381 of 2,759) are zero with mask 1, as in the file the runs read. The working
                repository has no script for this file (it was written on 31 Aug 2026 with ``x1_source``
                ``mdd_holo_7xlp_overlay``); this subcommand rebuilds it to float32 rounding.
``p38-pockets`` ``bm_targets/twosite/{p38_lipid_open,p38_atp_holo}_native_x1.npz``: the model's own ligand-bound
                conformations, each the structure nearest the mean (after a C-alpha superposition) of replica 0 of
                the last structure dump of an independent-generation run with 4-FPP in that pocket
                (``p38_sb2_gg5`` for the lipid pocket, ``p38_gg5`` for the ATP site), and ``p38_apo_summary.json``.
                From ``scripts/prep_p38_apo.py``.

The chignolin campaigns name ``study.native_cache_dir: reproduce/data/bm_targets/torchmd_all_atom`` but read no
file from it: their CVs (hydrogen-bond distances, radius of gyration, end-to-end distance) need no reference, so
no builder is given for it.

Crystals are read from ``--crystals`` and downloaded there from RCSB when absent. Prepared structures are the
``processed/structures/<stem>.npz`` files of ``reproduce/data/boltz_prep`` (``reproduce/prepare/boltz_prep.py``).

    python -m reproduce.prepare.native_refs pilot --target cryptic \\
        --prep reproduce/data/boltz_prep/pilot/boltz_prep_eftu_cryptic/processed/structures/eftu_cryptic.npz \\
        --crystals <folder> --out reproduce/data/bm_targets/pilot
    python -m reproduce.prepare.native_refs pilot --target kinase \\
        --prep reproduce/data/boltz_prep/pilot/boltz_prep_src_dfg/processed/structures/src_dfg.npz \\
        --crystals <folder> --out reproduce/data/bm_targets/pilot
    python -m reproduce.prepare.native_refs eftu-gdp \\
        --prep reproduce/data/boltz_prep/pilot/boltz_prep_eftu_cryptic/processed/structures/eftu_cryptic.npz \\
        --width-from reproduce/data/bm_targets/pilot/cryptic_apo_native_x1.npz --crystals <folder> \\
        --out reproduce/data/bm_targets/pilot
    python -m reproduce.prepare.native_refs p38-dfg \\
        --prep reproduce/data/boltz_prep/twosite/boltz_prep_p38_apo/processed/structures/p38_apo.npz \\
        --width-from reproduce/data/bm_targets/twosite/p38_lipid_open_native_x1.npz --crystals <folder> \\
        --out reproduce/data/bm_targets/twosite
    python -m reproduce.prepare.native_refs mek1 \\
        --prep reproduce/data/boltz_prep/hero/boltz_prep_mek1_fzc_7xlp/processed/structures/mek1_fzc_7xlp.npz \\
        --crystals <folder> --out reproduce/data/bm_targets/hero
    python -m reproduce.prepare.native_refs p38-pockets \\
        --prep reproduce/data/boltz_prep/twosite/boltz_prep_p38_apo/processed/structures/p38_apo.npz \\
        --runs <folder holding p38_sb2_gg5/iid and p38_gg5/iid> --out reproduce/data/bm_targets/twosite
"""
from __future__ import annotations

import argparse
import glob
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

CACHE_VERSION = "holo-v17"  # the version the released files carry (X1_CACHE_VERSION of tps_cofolding.io.native_cache)
BACKBONE = {"N", "CA", "C", "O"}
AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H",
    "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "MSE": "M", "SEC": "C", "PYL": "K",
}
PILOT = {
    "cryptic": {"cryptic_apo": "1EXM", "cryptic_holo": "1HA3"},
    "kinase": {"kinase_dfg_in": "2SRC", "kinase_dfg_out": "1Y57"},
}
#: EF-Tu domains in T. aquaticus numbering (Polekhina et al. 1996).
EFTU_DOMAINS = {"I": (1, 212), "II": (213, 312), "III": (313, 405)}
#: p38alpha DFG frame, live numbering (UniProt = live + 3): the kinase core without the glycine-rich loop, alphaC,
#: the activation segment and the lipid-pocket elements is superposed; Leu167-Phe169 is read.
P38_DFG_ALIGN = [[1, 27], [35, 57], [76, 161], [200, 226], [260, 285], [296, 320]]
P38_DFG_MEASURE = [[164, 166]]
P38_DFG_OFFSET = 3
P38_DFG_STATES = {"dfg_in": "1A9U", "dfg_out": "1KV2"}
#: p38alpha pocket references: state -> the independent-generation run whose ligand fills that pocket.
P38_POCKET_SOURCES = {"lipid_open": "p38_sb2_gg5", "atp_holo": "p38_gg5"}
P38_LIPID_POCKET = [188, 189, 194, 195, 229, 233, 239, 243, 246, 247, 248, 256, 288, 289, 290, 291, 293]
P38_ATP_SITE = [32, 35, 48, 50, 72, 81, 83, 101, 102, 103, 104, 105, 106, 165]
P38_LIPID_ALIGN = [[110, 185], [200, 226], [260, 285], [296, 320]]
P38_ATP_ALIGN = [[10, 28], [38, 47], [52, 70], [74, 80], [85, 100], [108, 160]]
PROTEIN = set("ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL".split())


# --------------------------------------------------------------------------------------------- inputs
def fetch_crystal(pid: str, folder: Path, fmt: str = "cif") -> Path:
    """``<folder>/<PID>.<fmt>``, downloaded from RCSB when absent."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{pid.upper()}.{fmt}"
    if not path.is_file() or path.stat().st_size == 0:
        urllib.request.urlretrieve(f"https://files.rcsb.org/download/{pid.upper()}.{fmt}", path)
    return path


def save_reference(path: Path, x: np.ndarray, mask: np.ndarray, *, source: str, pdb_id: str, name: str) -> Path:
    """Write one ``_native_x1.npz`` with the keys ``tps_cofolding.io.native_cache.load_x1_cache`` reads."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path, x1=np.asarray(x, np.float32)[None], atom_mask=np.asarray(mask, np.float32)[None],
        cache_version=np.array(CACHE_VERSION), x1_source=np.array(source), pdb_id=np.array(pdb_id),
        target_name=np.array(name), h_provenance=np.array(""),
    )
    return path


def live_table(prep: Path):
    from tps_cofolding.cvs.live_atoms import LiveAtomTable
    from tps_cofolding.io.boltz_npz_export import load_topo

    return LiveAtomTable.from_boltz_structure(load_topo(Path(prep))[0])


def ranges(vals) -> list[list[int]]:
    out: list[list[int]] = []
    for v in sorted(vals):
        if out and v == out[-1][1] + 1:
            out[-1][1] = v
        else:
            out.append([v, v])
    return out


def kabsch(x: np.ndarray, y: np.ndarray):
    """Rotation and centres that superpose ``x`` on ``y``: ``(x - xc) @ r + yc``."""
    xc, yc = x.mean(0), y.mean(0)
    u, _, vt = np.linalg.svd((x - xc).T @ (y - yc))
    d = np.sign(np.linalg.det(u @ vt))
    return u @ np.diag([1, 1, d]) @ vt, xc, yc


# ------------------------------------------------------------------------------- pilot (Biopython path)
def _pdb_heavy_by_residue(pdb_path: Path, chain_id: str = "A") -> tuple[str, dict[tuple[int, str], np.ndarray]]:
    """Observed one-letter sequence and ``{(residue index, atom name): xyz}`` of the standard residues of a chain."""
    from Bio.PDB import PDBParser

    chain = PDBParser(QUIET=True).get_structure("x", str(pdb_path))[0][chain_id]
    seq: list[str] = []
    coords: dict[tuple[int, str], np.ndarray] = {}
    i = -1
    for residue in chain:
        if residue.id[0] != " ":
            continue
        name = residue.get_resname().strip().upper()
        if name not in AA3_TO_1:
            continue
        i += 1
        seq.append(AA3_TO_1[name])
        for atom in residue:
            if atom.element.strip().upper() == "H":
                continue
            coords[(i, atom.get_name().strip().upper())] = np.asarray(atom.coord, dtype=np.float64)
    return "".join(seq), coords


def _local_alignment(query: str, target: str) -> dict[int, int]:
    """Query residue index -> target residue index (Biopython local alignment, scores 2/-1/-0.5/-0.1)."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        from Bio import pairwise2

    best = pairwise2.align.localms(target, query, 2, -1, -0.5, -0.1)[0]
    mapping: dict[int, int] = {}
    ti = qi = 0
    for ta, qa in zip(best.seqA, best.seqB, strict=True):
        if ta != "-" and qa != "-":
            mapping[qi] = ti
            ti += 1
            qi += 1
        elif ta != "-":
            ti += 1
        elif qa != "-":
            qi += 1
    if len(mapping) < max(10, int(0.5 * len(query))):
        raise ValueError(f"weak crystal-to-model alignment: {len(mapping)} of {len(query)} residues")
    return mapping


def heavy_native_from_pdb(prep: Path, pdb_path: Path, chain_id: str = "A") -> tuple[np.ndarray, np.ndarray, int]:
    """Crystal heavy atoms on the prepared structure; unmatched atoms keep the prepared coordinates, mask 0."""
    from tps_cofolding.io.boltz_npz_export import coords_frame_from_npz, load_topo

    structure, n = load_topo(Path(prep))
    base = np.asarray(coords_frame_from_npz(np.load(prep), frame_idx=0, n_struct=n), dtype=np.float64)
    names = np.array([str(a).strip().upper() for a in structure.atoms["name"]], dtype=object)
    res_idx = np.full(n, -1, dtype=np.int64)
    letters = []
    for residue in structure.residues:
        letters.append(AA3_TO_1.get(str(residue["name"]).strip().upper(), "X"))
        a0, an = int(residue["atom_idx"]), int(residue["atom_num"])
        res_idx[a0:a0 + an] = int(residue["res_idx"])
    query, coords = _pdb_heavy_by_residue(pdb_path, chain_id)
    q2b = _local_alignment(query, "".join(letters))
    out = base.copy()
    mask = np.zeros(n, np.float32)
    mapped = 0
    for (qi, name), xyz in coords.items():
        if qi not in q2b:
            continue
        hits = np.where((res_idx == q2b[qi]) & (names == name))[0]
        if hits.size:
            out[int(hits[0])] = xyz
            mask[int(hits[0])] = 1.0
            mapped += 1
    if mapped < 50:
        raise ValueError(f"only {mapped} heavy atoms of {pdb_path.name} placed")
    return out, mask, mapped


def build_pilot(target: str, prep: Path, crystals: Path, out: Path, *, mask: str = "all") -> list[Path]:
    """``mask="all"`` marks every atom (the released files), ``"placed"`` only the atoms taken from the crystal."""
    written = []
    for stem, pid in PILOT[target].items():
        x, m, mapped = heavy_native_from_pdb(prep, fetch_crystal(pid, crystals, "pdb"))
        if mask == "all":
            m = np.ones_like(m)
        written.append(save_reference(Path(out) / f"{stem}_native_x1.npz", x, m, source="rcsb_heavy_aligned",
                                      pdb_id=pid, name=stem))
        print(f"{stem}: {pid}, {mapped} of {len(m)} atoms placed")
    return written


# --------------------------------------------------------------------------------- gemmi placement
def _crystal_residues(cif: Path, min_length: int = 300):
    """Full entity sequence and ``{label_seq: (resname, {atom: xyz})}`` of the first long protein chain."""
    import gemmi

    st = gemmi.read_structure(str(cif))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    for ch in st[0]:
        pol = ch.get_polymer()
        if len(pol) < min_length:
            continue
        seq = gemmi.one_letter_code(st.get_entity_of(pol).full_sequence)
        res = {int(r.label_seq): (r.name, {a.name: np.array(a.pos.tolist()) for a in r}) for r in pol if r.label_seq}
        return seq, res
    raise ValueError(f"{cif}: no protein chain of {min_length} residues")


def _gemmi_alignment(a: str, b: str) -> dict[int, int]:
    """0-based index in ``a`` -> 1-based position in ``b`` of the aligned residues."""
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


def _live_residues(table) -> tuple[list[int], list[str], list[int]]:
    ca_rows = [k for k in range(table.n_live) if table.is_protein[k] and str(table.atom_name[k]).upper() == "CA"]
    return [int(table.resseq[k]) for k in ca_rows], [str(table.res_name[k]).upper() for k in ca_rows], ca_rows


def place_crystal(table, cif: Path) -> tuple[np.ndarray, np.ndarray, dict[int, int], float]:
    """Crystal atoms on the live protein rows; a residue whose name differs keeps only its backbone."""
    import gemmi

    live_res, live_names, _ = _live_residues(table)
    seq, res = _crystal_residues(cif)
    amap = _gemmi_alignment(gemmi.one_letter_code(live_names), seq)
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
    return x, m, pos, same / max(1, len(pos))


def build_eftu_gdp(prep: Path, width_from: Path, crystals: Path, out: Path) -> list[Path]:
    table = live_table(prep)
    live_res, _, _ = _live_residues(table)
    width = int(np.load(width_from)["x1"].shape[1])
    x, m, pos, ident = place_crystal(table, fetch_crystal("1TUI", crystals))
    path = save_reference(Path(out) / "cryptic_gdp_form_native_x1.npz", x[:width], m[:width],
                          source="rcsb_heavy_aligned", pdb_id="1TUI", name="cryptic_gdp_form")
    dom = {k: [r for r in live_res if r in pos and lo <= pos[r] <= hi] for k, (lo, hi) in EFTU_DOMAINS.items()}
    spec = {"align": ranges(dom["II"] + dom["III"]), "measure": ranges(dom["I"])}
    frame = Path(out) / "cryptic_domain_swing.json"
    frame.write_text(json.dumps(spec))
    print(f"1TUI: {int(m.sum())} atoms placed, residue-name identity {100 * ident:.0f}%; frame {spec}")
    return [path, frame]


def build_p38_dfg(prep: Path, width_from: Path, crystals: Path, out: Path) -> list[Path]:
    table = live_table(prep)
    live_res, live_names, _ = _live_residues(table)
    dfg = [live_names[live_res.index(r)] for r in (165, 166, 167)]
    if dfg != ["ASP", "PHE", "GLY"]:
        raise ValueError(f"live 165-167 should be Asp168-Phe169-Gly170, got {dfg}")
    width = int(np.load(width_from)["x1"].shape[1])
    written = []
    for state, pid in P38_DFG_STATES.items():
        x, m, _pos, ident = place_crystal(table, fetch_crystal(pid, crystals))
        written.append(save_reference(Path(out) / f"p38_{state}_native_x1.npz", x[:width], m[:width],
                                      source="rcsb_heavy_aligned", pdb_id=pid, name=f"p38_{state}"))
        print(f"{pid} ({state}): {int(m.sum())} atoms placed, residue-name identity {100 * ident:.0f}%")
    frame = Path(out) / "p38_dfg_frames.json"
    frame.write_text(json.dumps({"align": P38_DFG_ALIGN, "measure": P38_DFG_MEASURE,
                                 "uniprot_offset": P38_DFG_OFFSET, "states": P38_DFG_STATES}))
    return [*written, frame]


# ----------------------------------------------------------------------------------------- MAP2K1
def build_mek1(prep: Path, crystals: Path, out: Path) -> list[Path]:
    from tps_cofolding.io.boltz_npz_export import load_topo
    from tps_cofolding.io.deposited_holo import map_heavy_coords_from_holo, parse_pdb_holo_records
    from tps_cofolding.io.deposited_pdb import resolve_bm_pdb_text

    cif = fetch_crystal("7XLP", crystals)
    structure, _ = load_topo(Path(prep))
    text = resolve_bm_pdb_text(cif, use_pdbfixer=False, keep_ligands=True, remove_heterogens=False)
    holo = parse_pdb_holo_records(cif, pdb_text=text)
    x, n_missing, _, _ = map_heavy_coords_from_holo(structure, holo, target_name="mek1_fzc_7xlp")
    print(f"7XLP: {len(x) - n_missing} of {len(x)} heavy atoms placed ({n_missing} zero, kept in the mask)")
    return [save_reference(Path(out) / "mek1_fzc_7xlp_bound_heavy_native_x1.npz", x, np.ones(len(x), np.float32),
                           source="mdd_holo_7xlp_overlay", pdb_id="7XLP", name="mek1_fzc_7xlp")]


# ---------------------------------------------------------------------------------- p38 pockets
def protein_frames(run: Path):
    """Protein atoms ``(resname, resseq, atom)`` and replica-0 coordinates of the last structure dump of a run."""
    import gemmi

    d = sorted(glob.glob(str(Path(run) / "checkpoints" / "step_*" / "structures")))[-1]
    st = gemmi.read_structure(sorted(glob.glob(d + "/r000_w*.cif"))[0])
    atoms = [(res.name, res.seqid.num, a.name) for ch in st[0] for res in ch for a in res]
    prot = [i for i, a in enumerate(atoms) if a[0] in PROTEIN]
    if prot != list(range(len(prot))):
        raise ValueError(f"{run}: protein atoms are expected first in the dump")
    z = np.load(d + "/all_walkers.npz")
    return [atoms[i] for i in prot], z["coords"][z["replica_idx"] == 0][:, : len(prot)].astype(np.float64)


def nearest_mean(frames: np.ndarray, ca: np.ndarray) -> int:
    """Index of the frame nearest the mean after superposing every frame's C-alpha on the first frame's."""
    fit = []
    for f in frames:
        r, xc, yc = kabsch(f[ca], frames[0][ca])
        fit.append((f - xc) @ r + yc)
    fit = np.array(fit)
    return int(np.sqrt(((fit - fit.mean(0)) ** 2).sum(-1).mean(1)).argmin())


def build_p38_pockets(prep: Path, runs: Path, out: Path, *, summary_topo: str | None = None) -> list[Path]:
    table = live_table(prep)
    live = [(str(table.res_name[i]), int(table.resseq[i]), str(table.atom_name[i])) for i in range(table.n_live)]
    summary: dict[str, Any] = {"topo_npz": summary_topo or str(prep), "n_live": int(table.n_live), "states": {}}
    written, refs, frames = [], {}, {}
    for state, system in P38_POCKET_SOURCES.items():
        atoms, x = protein_frames(Path(runs) / system / "iid")
        if atoms != live:
            raise SystemExit(f"{system}: protein atoms of the dump do not match the ligand-free live layout")
        frames[system] = x
        k = nearest_mean(x, np.array([i for i, a in enumerate(atoms) if a[2] == "CA"]))
        refs[state] = x[k]
        path = save_reference(Path(out) / f"p38_{state}_native_x1.npz", x[k], np.ones(len(atoms), np.float32),
                              source="model_live_layout", pdb_id="2P5A", name=f"p38_{state}")
        written.append(path)
        summary["states"][state] = {"npz": f"{Path(out).as_posix()}/{path.name}", "from": f"{system}/iid",
                                    "structure": k, "n_structures": len(x)}
    resnum = np.array([a[1] for a in live])
    for state, align, measure in (("lipid_open", P38_LIPID_ALIGN, P38_LIPID_POCKET),
                                  ("atp_holo", P38_ATP_ALIGN, P38_ATP_SITE)):
        a = np.zeros(len(live), bool)
        for lo, hi in align:
            a |= (resnum >= lo) & (resnum <= hi)
        m = np.isin(resnum, measure)
        row = {}
        for system in ("p38_sb2_gg5", "p38_gg5"):
            v = []
            for f in frames[system]:
                r, xc, yc = kabsch(f[a], refs[state][a])
                v.append(np.sqrt((((f[m] - xc) @ r + yc - refs[state][m]) ** 2).sum(-1).mean()))
            row[system] = [round(float(np.quantile(v, q)), 2) for q in (0.05, 0.5, 0.95)]
        summary["states"][state]["rmsd_angstrom_5_50_95"] = row
    path = Path(out) / "p38_apo_summary.json"
    path.write_text(json.dumps(summary, indent=1))
    return [*written, path]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("pilot", "eftu-gdp", "p38-dfg", "mek1", "p38-pockets"):
        p = sub.add_parser(name)
        p.add_argument("--prep", type=Path, required=True, help="prepared structure processed/structures/<stem>.npz")
        p.add_argument("--out", type=Path, required=True, help="folder the references are written to")
        if name != "p38-pockets":
            p.add_argument("--crystals", type=Path, required=True, help="folder of the crystal files (downloaded when absent)")
        if name == "pilot":
            p.add_argument("--target", choices=sorted(PILOT), required=True)
            p.add_argument("--mask", choices=("all", "placed"), default="all",
                           help="all: every atom marked, as in the released files; placed: only crystal atoms")
        if name in ("eftu-gdp", "p38-dfg"):
            p.add_argument("--width-from", type=Path, required=True,
                           help="a reference of the same target whose atom count the new ones are cut to")
        if name == "p38-pockets":
            p.add_argument("--runs", type=Path, required=True, help="folder holding p38_sb2_gg5/iid and p38_gg5/iid")
    a = ap.parse_args(argv)
    if a.cmd == "pilot":
        written = build_pilot(a.target, a.prep, a.crystals, a.out, mask=a.mask)
    elif a.cmd == "eftu-gdp":
        written = build_eftu_gdp(a.prep, a.width_from, a.crystals, a.out)
    elif a.cmd == "p38-dfg":
        written = build_p38_dfg(a.prep, a.width_from, a.crystals, a.out)
    elif a.cmd == "mek1":
        written = build_mek1(a.prep, a.crystals, a.out)
    else:
        written = build_p38_pockets(a.prep, a.runs, a.out)
    for path in written:
        print("wrote", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

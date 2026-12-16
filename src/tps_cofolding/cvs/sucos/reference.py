"""Reference pose bundle builder for the SuCOS-pocket collective variable.

Paper: Eqs. (25)-(28) [eq:sucos-feature, eq:sucos-shape, eq:sucos-pocket, eq:sucos].

Everything slow or chemistry-aware happens here, once, on the login node:
fetching structures (RCSB) and chemical components (CCD), typing ligand
atoms and pharmacophore features with RDKit, and aligning each reference
protein onto the sampled one residue by residue. The runtime kernel
(:mod:`tps_cofolding.cvs.sucos.pocket`) only reads the resulting
arrays.

Residues are keyed by ``(chain, resseq)`` in the *live* numbering of the
sampled system -- the numbering of the structure-dump mmCIFs and of the CV
topology -- so the bundle can be mapped onto the live tensor of any backend
through :class:`~tps_cofolding.cvs.live_atoms.LiveAtomTable`.

Runs N' Poses (``similarity_scoring.py`` of its repository) aligns
residues with Foldseek, which is not installed here. We use a sequence
alignment refined structurally (a TM-align-style loop: superpose, rescore by
distance, re-align by dynamic programming), which recovers remote homologue
pocket correspondences that sequence alone misses.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from tps_cofolding.cvs.live_atoms import STANDARD_PROTEIN_RESIDUES, LiveAtomTable
from tps_cofolding.cvs.sucos.pocket import POCKET_CUTOFF, SucosQuery, SucosReferences, gaussian_alpha

logger = logging.getLogger(__name__)

__all__ = [
    "FEATURE_FAMILIES",
    "BUNDLE_VERSION",
    "Ligand",
    "ProteinChain",
    "build_reference_entry",
    "ccd_mol",
    "load_bundle",
    "ligand_features",
    "rdkit_ligand_block",
    "read_system",
    "reference_ligands",
    "require_rdkit_blocks",
    "save_bundle",
    "structure_refined_alignment",
    "sucos_tensors_for_live_table",
    "upgrade_bundle",
]

#: 2 (14 Oct 2026): every ligand also carries an ``rdkit`` block (atom names and coordinates in
#: CCD atom order plus :class:`~tps_cofolding.cvs.sucos.rdkit_exact.mol_prep.MolStatic`), which the
#: exact Runs N' Poses score needs. Version-1 bundles still load for the soft CV; see :func:`upgrade_bundle`.
BUNDLE_VERSION = 2
_READABLE_VERSIONS = (1, 2)
# Runs N' Poses PHARMACOPHORE_FEATURES (similarity_scoring.py L66-75).
FEATURE_FAMILIES = (
    "Donor", "Acceptor", "NegIonizable", "PosIonizable",
    "ZnBinder", "Aromatic", "Hydrophobe", "LumpedHydrophobe",
)
_FAMILY_ID = {name: i for i, name in enumerate(FEATURE_FAMILIES)}
_THREE_TO_ONE = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
    "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
    "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
    "TYR": "Y", "VAL": "V", "HID": "H", "HIE": "H", "HIP": "H", "HSD": "H",
    "HSE": "H", "HSP": "H", "CYX": "C", "ASH": "D", "GLH": "E", "MSE": "M",
}
# First-order Gaussian overlap overstates overlap volume relative to RDKit's
# grid-encoded ``ShapeProtrudeDist`` (vdW radii x 0.8 plus soft layers).
# Scaling the radii by 0.9 matched ``1 - ShapeProtrudeDist`` best over 540
# 7xlp-vs-MEK1-homologue placements spanning 0.01--1.0: Spearman 0.989,
# MAE 0.049 (tests/test_sucos_pocket.py re-checks a subset).
SHAPE_RADIUS_SCALE = 0.9
_RCSB_ENTRY = "https://files.rcsb.org/download/{code}.cif.gz"
_RCSB_CCD = "https://files.rcsb.org/ligands/download/{code}.cif"


# ---- fetching ------------------------------------------------------------------


def _cache_root() -> Path:
    """Where structures fetched from the RCSB are kept: ``$TPS_SUCOS_CACHE``, else ``cache/sucos`` under the
    explicit root or the working directory (:func:`tps_cofolding.campaign.files.output_path`)."""
    env = os.environ.get("TPS_SUCOS_CACHE")
    if env:
        return Path(env)
    from tps_cofolding.campaign import files as campaign_files  # noqa: PLC0415

    return campaign_files.output_path(Path("cache") / "sucos")


def _fetch(url: str, dest: Path) -> Path:
    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url, timeout=60) as resp:  # noqa: S310 (fixed RCSB hosts)
        tmp.write_bytes(resp.read())
    tmp.replace(dest)
    return dest


def entry_path(pdb_id: str) -> Path:
    code = pdb_id.upper()
    return _fetch(_RCSB_ENTRY.format(code=code), _cache_root() / "pdb" / f"{code}.cif.gz")


# ---- chemistry -----------------------------------------------------------------


def ccd_mol(code: str) -> Any:
    """Heavy-atom RDKit molecule for a CCD component, atoms named by ``atom_id``.

    Built from the component's ``_chem_comp_atom``/``_chem_comp_bond`` tables
    rather than a SMILES, so each atom keeps the name the structure files and
    the sampler topology use.
    """
    import gemmi  # noqa: PLC0415
    from rdkit import Chem  # noqa: PLC0415

    path = _fetch(_RCSB_CCD.format(code=code.upper()), _cache_root() / "ccd" / f"{code.upper()}.cif")
    block = gemmi.cif.read(str(path)).sole_block()
    atoms = block.find("_chem_comp_atom.", ["atom_id", "type_symbol", "charge"])
    bonds = block.find("_chem_comp_bond.", ["atom_id_1", "atom_id_2", "value_order", "pdbx_aromatic_flag"])
    rw = Chem.RWMol()
    index: dict[str, int] = {}
    for row in atoms:
        name = gemmi.cif.as_string(row[0])
        element = gemmi.cif.as_string(row[1]).capitalize()
        if element in {"H", "D"}:
            continue
        atom = Chem.Atom(element)
        charge = gemmi.cif.as_string(row[2])
        if charge not in {"", "?", "."}:
            atom.SetFormalCharge(int(float(charge)))
        atom.SetProp("_Name", name)
        index[name] = rw.AddAtom(atom)
    order = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE}
    for row in bonds:
        a, b = gemmi.cif.as_string(row[0]), gemmi.cif.as_string(row[1])
        if a not in index or b not in index:
            continue
        kind = order.get(gemmi.cif.as_string(row[2]).upper(), Chem.BondType.SINGLE)
        rw.AddBond(index[a], index[b], kind)
    mol = rw.GetMol()
    Chem.SanitizeMol(mol)
    return mol


def mol_with_coords(mol: Any, names: Sequence[str], xyz: np.ndarray) -> Any:
    """Copy of ``mol`` with a conformer placing each named atom at ``xyz``."""
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    pos = {str(n): np.asarray(p, dtype=float) for n, p in zip(names, xyz, strict=True)}
    out = Chem.Mol(mol)
    conf = Chem.Conformer(out.GetNumAtoms())
    missing = []
    for atom in out.GetAtoms():
        name = atom.GetProp("_Name")
        if name not in pos:
            missing.append(name)
            continue
        conf.SetAtomPosition(atom.GetIdx(), Point3D(*pos[name].tolist()))
    if missing:
        raise ValueError(f"no coordinates for CCD atoms {missing}")
    out.RemoveAllConformers()
    out.AddConformer(conf, assignId=True)
    return out


def _feature_factory() -> Any:
    from rdkit import RDConfig  # noqa: PLC0415
    from rdkit.Chem import AllChem  # noqa: PLC0415

    return AllChem.BuildFeatureFactory(os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef"))


def ligand_features(mol: Any) -> list[tuple[int, list[str], list[float]]]:
    """Pharmacophore points as ``(family id, atom names, weights)``.

    RDKit places each feature at a fixed weighted mean of its atoms (the
    ``Weights`` of its ``BaseFeatures.fdef`` definition -- equal for rings,
    one-hot for e.g. ``ZnBinder``), but does not expose the weights. Since the
    position is linear in the atom coordinates, each weight is read off
    exactly by displacing that atom by 1 Å; the reconstruction is checked
    against RDKit on the original conformer.
    """
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    factory = _feature_factory()
    base = [f for f in factory.GetFeaturesForMol(mol) if f.GetFamily() in _FAMILY_ID]
    pos0 = mol.GetConformer().GetPositions()
    keys = [(f.GetFamily(), f.GetType(), tuple(f.GetAtomIds())) for f in base]
    weights: list[dict[int, float]] = [{} for _ in base]
    for atom in sorted({i for k in keys for i in k[2]}):
        moved = Chem.Mol(mol)
        conf = moved.GetConformer()
        x = pos0[atom]
        conf.SetAtomPosition(atom, Point3D(float(x[0]) + 1.0, float(x[1]), float(x[2])))
        shifted = {
            (f.GetFamily(), f.GetType(), tuple(f.GetAtomIds())): f.GetPos().x
            for f in factory.GetFeaturesForMol(moved)
            if f.GetFamily() in _FAMILY_ID
        }
        for n, (key, f) in enumerate(zip(keys, base, strict=True)):
            if atom in key[2] and key in shifted:
                weights[n][atom] = shifted[key] - f.GetPos().x
    out = []
    for key, f, w in zip(keys, base, weights, strict=True):
        ids = list(key[2])
        wv = [float(w.get(i, 0.0)) for i in ids]
        rebuilt = np.sum([pos0[i] * wi for i, wi in zip(ids, wv, strict=True)], axis=0)
        if float(np.linalg.norm(rebuilt - np.asarray(f.GetPos()))) > 1e-4:
            raise ValueError(f"{key[0]}/{key[1]}: could not recover feature weights")
        names = [mol.GetAtomWithIdx(i).GetProp("_Name") for i in ids]
        out.append((_FAMILY_ID[key[0]], names, wv))
    return out


def _rvdw(element: str) -> float:
    from rdkit import Chem  # noqa: PLC0415

    return float(Chem.GetPeriodicTable().GetRvdw(element.capitalize()))


# ---- structures -----------------------------------------------------------------


@dataclass
class ProteinChain:
    chain: str
    keys: list[tuple[str, int]]
    seq: str
    ca: np.ndarray  # (n, 3)
    heavy: list[np.ndarray] = field(default_factory=list)  # per residue (a, 3)


@dataclass
class Ligand:
    code: str
    names: list[str]
    elements: list[str]
    xyz: np.ndarray


def read_system(
    path: str | Path,
    *,
    receptor_subchains: Sequence[str] | None = None,
    ligand_subchains: Sequence[str] | None = None,
    ligand_code: str | None = None,
    use_label_numbering: bool = False,
) -> tuple[list[ProteinChain], list[Ligand]]:
    """Protein chains and ligands of one structure (first model, altloc A).

    ``receptor_subchains``/``ligand_subchains`` select by ``label_asym_id``
    (PLINDER system ids name chains that way); ``ligand_code`` keeps only
    ligand residues with that CCD code. Chains are keyed by ``auth`` chain
    name and residue number unless ``use_label_numbering``.
    """
    import gemmi  # noqa: PLC0415

    st = gemmi.read_structure(str(path))
    st.setup_entities()
    st.remove_alternative_conformations()
    st.remove_hydrogens()
    chains: list[ProteinChain] = []
    ligands: list[Ligand] = []
    for ch in st[0]:
        pc: ProteinChain | None = None
        for res in ch:
            # PLINDER system files name subchains ``<instance>.<asym>``.
            sub = res.subchain.split(".")[-1]
            name = res.name.upper()
            if name in STANDARD_PROTEIN_RESIDUES or name == "MSE":
                if receptor_subchains is not None and sub not in receptor_subchains:
                    continue
                ca = res.find_atom("CA", "*")
                if ca is None:
                    continue
                if pc is None:
                    pc = ProteinChain(chain=ch.name, keys=[], seq="", ca=np.zeros((0, 3)))
                num = res.label_seq if use_label_numbering and res.label_seq else res.seqid.num
                pc.keys.append((ch.name, int(num)))
                pc.seq += _THREE_TO_ONE.get(name, "X")
                pc.ca = np.vstack([pc.ca, np.asarray(ca.pos.tolist())])
                pc.heavy.append(np.asarray([a.pos.tolist() for a in res]))
            elif res.het_flag == "H" and name not in {"HOH", "WAT", "DOD"}:
                if ligand_subchains is not None and sub not in ligand_subchains:
                    continue
                if ligand_code is not None and name != ligand_code.upper():
                    continue
                ligands.append(
                    Ligand(
                        code=name,
                        names=[a.name for a in res],
                        elements=[a.element.name.upper() for a in res],
                        xyz=np.asarray([a.pos.tolist() for a in res]),
                    ),
                )
        if pc is not None and pc.keys:
            chains.append(pc)
    return chains, ligands


def pocket_residues(chain: ProteinChain, ligand_xyz: np.ndarray, cutoff: float = POCKET_CUTOFF) -> set[int]:
    """Residue indices with a heavy atom within ``cutoff`` (6 A) of the ligand (Paper Eq. 27)."""
    out = set()
    for i, atoms in enumerate(chain.heavy):
        d = np.linalg.norm(atoms[:, None, :] - ligand_xyz[None, :, :], axis=-1)
        if float(d.min()) < cutoff:
            out.add(i)
    return out


# ---- alignment ---------------------------------------------------------------------


def _kabsch(mobile: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    cm, ct = mobile.mean(0), target.mean(0)
    h = (mobile - cm).T @ (target - ct)
    u, _, vt = np.linalg.svd(h)
    d = np.sign(np.linalg.det(vt.T @ u.T))
    rot = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return rot, cm, ct


def _dp_align(score: np.ndarray, gap: float) -> list[tuple[int, int]]:
    """Needleman--Wunsch maximising ``score`` with a linear gap penalty."""
    n, m = score.shape
    f = np.zeros((n + 1, m + 1))
    f[1:, 0] = -gap * np.arange(1, n + 1)
    f[0, 1:] = -gap * np.arange(1, m + 1)
    tb = np.zeros((n + 1, m + 1), dtype=np.int8)
    for i in range(1, n + 1):
        diag = f[i - 1, :-1] + score[i - 1]
        up = f[i - 1, 1:] - gap
        # Left moves depend on the row being filled; resolve them sequentially.
        row = np.maximum(diag, up)
        choice = np.where(diag >= up, 0, 1).astype(np.int8)
        for j in range(1, m + 1):
            left = f[i, j - 1] - gap
            if left > row[j - 1]:
                row[j - 1] = left
                choice[j - 1] = 2
            f[i, j] = row[j - 1]
        tb[i, 1:] = choice
    pairs = []
    i, j = n, m
    while i > 0 and j > 0:
        c = tb[i, j]
        if c == 0:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif c == 1:
            i -= 1
        else:
            j -= 1
    return pairs[::-1]


def _sequence_pairs(seq_a: str, seq_b: str) -> list[tuple[int, int]]:
    from Bio import Align  # noqa: PLC0415
    from Bio.Align import substitution_matrices  # noqa: PLC0415

    aligner = Align.PairwiseAligner()
    aligner.substitution_matrix = substitution_matrices.load("BLOSUM62")
    aligner.open_gap_score = -10
    aligner.extend_gap_score = -0.5
    aligner.mode = "local"
    aln = aligner.align(seq_a.replace("X", "A"), seq_b.replace("X", "A"))[0]
    pairs = []
    for (a0, a1), (b0, b1) in zip(*aln.aligned, strict=True):
        pairs.extend(zip(range(a0, a1), range(b0, b1), strict=True))
    return pairs


def structure_refined_alignment(
    query: ProteinChain,
    ref: ProteinChain,
    *,
    iterations: int = 6,
    gap: float = 0.6,
) -> tuple[list[tuple[int, int]], float]:
    """Residue pairs ``(query idx, ref idx)`` and a TM-score-like quality.

    Starts from a local BLOSUM62 alignment, then alternates Kabsch superposition
    on the current pairs with dynamic programming on the TM-align similarity
    ``1 / (1 + (d / d0)^2)``.
    """
    n = min(len(query.keys), len(ref.keys))
    d0 = max(0.5, 1.24 * (max(n, 19) - 15) ** (1.0 / 3.0) - 1.8)
    pairs = _sequence_pairs(query.seq, ref.seq)
    if len(pairs) < 3:
        return [], 0.0
    best: tuple[list[tuple[int, int]], float] = (pairs, 0.0)
    for _ in range(iterations):
        qi = np.asarray([p[0] for p in pairs])
        ri = np.asarray([p[1] for p in pairs])
        rot, cm, ct = _kabsch(query.ca[qi], ref.ca[ri])
        moved = (query.ca - cm) @ rot.T + ct
        d = np.linalg.norm(moved[:, None, :] - ref.ca[None, :, :], axis=-1)
        sim = 1.0 / (1.0 + (d / d0) ** 2)
        pairs = _dp_align(sim, gap)
        if len(pairs) < 3:
            break
        tm = float(sum(sim[a, b] for a, b in pairs)) / float(n)
        if tm <= best[1] + 1e-6:
            break
        best = (pairs, tm)
    return best


# ---- bundle ---------------------------------------------------------------------------


def build_reference_entry(
    ref_id: str,
    *,
    query_chains: Sequence[ProteinChain],
    ref_chains: Sequence[ProteinChain],
    ligand: Ligand,
    release_date: str | None = None,
    source: str = "rnp",
    rnp_scores: dict[str, float] | None = None,
    min_tm: float = 0.3,
) -> dict[str, Any] | None:
    """One reference system: ligand chemistry, pocket coverage and frame pairs.

    Each query chain is aligned to its best-matching reference chain; query
    residues aligned to reference pocket residues form both the coverage set
    and the Kabsch pairs for the pocket frame. Returns ``None`` when no chain
    aligns (TM-like score below ``min_tm``) or no pocket residue is covered.
    """
    mol = mol_with_coords(ccd_mol(ligand.code), ligand.names, ligand.xyz)
    feats = ligand_features(mol)
    feat_pos = []
    name_to_xyz = dict(zip(ligand.names, ligand.xyz, strict=True))
    for fam, names, w in feats:
        pos = np.sum([name_to_xyz[n] * wi for n, wi in zip(names, w, strict=True)], axis=0)
        feat_pos.append((fam, pos.tolist()))
    covered: list[list[Any]] = []
    frame: list[list[Any]] = []
    tms = {}
    for qc in query_chains:
        best = None
        for rc in ref_chains:
            pairs, tm = structure_refined_alignment(qc, rc)
            if best is None or tm > best[1]:
                best = (pairs, tm, rc)
        if best is None or best[1] < min_tm:
            continue
        pairs, tm, rc = best
        tms[qc.chain] = tm
        pocket = pocket_residues(rc, ligand.xyz)
        for qi, ri in pairs:
            if ri in pocket:
                key = list(qc.keys[qi])
                covered.append(key)
                frame.append([key, rc.ca[ri].tolist()])
    if not covered:
        return None
    heavy = [i for i, e in enumerate(ligand.elements) if e not in {"H", "D"}]
    return {
        "id": ref_id,
        "source": source,
        "release_date": release_date,
        "ligand_code": ligand.code,
        "ligand_elements": [ligand.elements[i] for i in heavy],
        "ligand_atom_names": [ligand.names[i] for i in heavy],
        "ligand_xyz": ligand.xyz[heavy].tolist(),
        "rdkit": rdkit_ligand_block(mol),
        "features": feat_pos,
        "covered_query_residues": covered,
        "frame_pairs": frame,
        "alignment_tm": tms,
        "rnp_scores": rnp_scores or {},
    }


def query_ligand_definition(code: str) -> dict[str, Any]:
    """Topology-only description of the sampled ligand (names, elements, features)."""
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Chem import AllChem  # noqa: PLC0415

    mol = ccd_mol(code)
    # Features need a conformer only to be enumerated; positions come per frame.
    embedded = Chem.AddHs(mol)
    AllChem.EmbedMolecule(embedded, randomSeed=0xF00D)
    embedded = Chem.RemoveHs(embedded)
    names = [a.GetProp("_Name") for a in mol.GetAtoms()]
    from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import mol_static  # noqa: PLC0415

    return {
        "code": code.upper(),
        "atom_names": names,
        "elements": [a.GetSymbol().upper() for a in mol.GetAtoms()],
        "features": [[fam, atoms, w] for fam, atoms, w in ligand_features(embedded)],
        # Inputs of the exact score (graph, Crippen, pharmacophores), in the same (CCD) atom order as ``atom_names``.
        "molblock": Chem.MolToMolBlock(embedded),
        "static": mol_static(embedded).to_json(),
    }


def rdkit_ligand_block(mol: Any) -> dict[str, Any]:
    """The exact-score inputs of a placed ligand: the molecule (mol block), CCD-ordered names and coordinates, its static data."""
    from rdkit import Chem  # noqa: PLC0415

    from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import mol_static  # noqa: PLC0415

    return {
        "atom_names": [a.GetProp("_Name") for a in mol.GetAtoms()],
        "xyz": np.asarray(mol.GetConformer().GetPositions(), dtype=float).tolist(),
        "molblock": Chem.MolToMolBlock(mol),
        "static": mol_static(mol).to_json(),
    }


def mol_from_rdkit_block(block: dict[str, Any]) -> Any:
    """The RDKit molecule of an ``rdkit`` block, atoms named and checked against the stored static data."""
    from rdkit import Chem  # noqa: PLC0415

    from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import MolStatic, mol_static  # noqa: PLC0415

    from rdkit.Geometry import Point3D  # noqa: PLC0415

    mol = Chem.MolFromMolBlock(block["molblock"], removeHs=False)
    if mol is None or mol.GetNumAtoms() != len(block["atom_names"]):
        raise ValueError("rdkit block: mol block does not parse to the stored atom list")
    for atom, name in zip(mol.GetAtoms(), block["atom_names"], strict=True):
        atom.SetProp("_Name", str(name))
    if "xyz" in block:  # the mol block carries 4-decimal coordinates; the pose is the full-precision array
        conf = mol.GetConformer()
        for i, p in enumerate(np.asarray(block["xyz"], dtype=float)):
            conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
    want = MolStatic.from_json(block["static"])
    got = mol_static(mol)
    if (got.atomic_num != want.atomic_num).any() or not np.allclose(got.crippen_logp, want.crippen_logp) or got.pubchem_features != want.pubchem_features:
        raise ValueError("rdkit block: the molecule rebuilt from the mol block differs from the stored static data")
    return mol


def reference_ligands(system_id: str) -> tuple[list[ProteinChain], list[Ligand]]:
    """Chains and ligands of a PLINDER-style system id read from the cached RCSB entry."""
    pdb, _biounit, rec, lig = rnp_system_parts(system_id)
    return read_system(entry_path(pdb), receptor_subchains=rec, ligand_subchains=lig)


def require_rdkit_blocks(bundle: dict[str, Any], path: str | Path | None = None) -> None:
    """Raise unless every ligand of ``bundle`` carries its ``rdkit`` block (bundle version >= 2)."""
    q = bundle.get("query_ligand", {})
    ok = "static" in q and "molblock" in q and all("molblock" in r.get("rdkit", {}) for r in bundle.get("references", []))
    if not ok:
        where = f" ({path})" if path else ""
        raise ValueError(
            f"bundle{where} predates the exact Runs N' Poses score; rebuild it with "
            "`python -m reproduce.prepare.sucos_bundles upgrade <bundle>` (from the repository root)",
        )


def upgrade_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Bring a version-1 bundle to version 2 in place: adds the ``rdkit`` blocks and nothing else.

    The reference set, pocket coverage and frame pairs are left exactly as built (the running
    cells depend on them); each reference ligand is re-read from the cached entry and matched by
    its stored coordinates.
    """
    from tps_cofolding.cvs.sucos.rdkit_exact.mol_prep import mol_static  # noqa: PLC0415

    q = bundle["query_ligand"]
    if "static" not in q or "molblock" not in q:
        fresh = query_ligand_definition(q["code"])
        if fresh["atom_names"] != q["atom_names"]:
            raise ValueError(f"query ligand {q['code']}: CCD atom order changed since the bundle was built")
        q["static"], q["molblock"] = fresh["static"], fresh["molblock"]
    else:  # static data follows the current mol_prep (cheap; the molecule is unchanged)
        q["static"] = mol_static(mol_from_rdkit_block({"molblock": q["molblock"], "atom_names": q["atom_names"], "static": q["static"]})).to_json()
    ligands: dict[str, list[Ligand]] = {}
    for ref in bundle["references"]:
        if "rdkit" in ref and "molblock" in ref["rdkit"]:
            ref["rdkit"]["static"] = mol_static(mol_from_rdkit_block(ref["rdkit"])).to_json()
            continue
        sid, code = ref["id"].rsplit(":", 1)
        if sid not in ligands:
            ligands[sid] = reference_ligands(sid)[1]
        stored = np.asarray(ref["ligand_xyz"], dtype=float)
        match = None
        for lig in ligands[sid]:
            heavy = [i for i, e in enumerate(lig.elements) if e not in {"H", "D"}]
            if lig.code == code and lig.xyz[heavy].shape == stored.shape and np.allclose(lig.xyz[heavy], stored, atol=1e-5):
                match, heavy_idx = lig, heavy
                break
        if match is None:
            raise ValueError(f"{ref['id']}: no ligand in the cached entry matches the stored coordinates")
        ref["ligand_atom_names"] = [match.names[i] for i in heavy_idx]
        ref["rdkit"] = rdkit_ligand_block(mol_with_coords(ccd_mol(code), match.names, match.xyz))
    bundle["version"] = BUNDLE_VERSION
    return bundle


def save_bundle(path: str | Path, bundle: dict[str, Any]) -> Path:
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(bundle, indent=1))
    return out


def load_bundle(path: str | Path) -> dict[str, Any]:
    data = json.loads(Path(path).read_text())
    if int(data.get("version", 0)) not in _READABLE_VERSIONS:
        raise ValueError(f"{path}: bundle version {data.get('version')} not in {_READABLE_VERSIONS}")
    return data


# ---- runtime assembly ----------------------------------------------------------------


def sucos_tensors_for_live_table(
    bundle: dict[str, Any],
    table: LiveAtomTable,
    *,
    radius_scale: float = SHAPE_RADIUS_SCALE,
) -> tuple[SucosQuery, SucosReferences]:
    """Map a prebuilt SuCOS reference bundle onto the live atom slots of ``table``.

    Paper: Eqs. (25)-(28) [eq:sucos-feature, eq:sucos-shape, eq:sucos-pocket, eq:sucos].

    ``radius_scale`` shrinks van der Waals radii for the Gaussian shape term;
    see :data:`SHAPE_RADIUS_SCALE`.

    Raises
    ------
    ValueError
        The query ligand or a covered residue is missing from the live layout
        (wrong bundle for this system).
    """
    qdef = bundle["query_ligand"]
    lig_mask = table.is_ligand & (table.res_name == qdef["code"])
    slot_by_name = {str(table.atom_name[i]): int(i) for i in np.flatnonzero(lig_mask)}
    missing = [n for n in qdef["atom_names"] if n not in slot_by_name]
    if missing:
        raise ValueError(
            f"query ligand {qdef['code']} atoms {missing[:8]} are not in the live "
            "layout; the bundle was built for a different system",
        )
    lig_idx = np.asarray([slot_by_name[n] for n in qdef["atom_names"]], dtype=np.int64)
    pos_of = {n: k for k, n in enumerate(qdef["atom_names"])}
    radii = np.asarray([_rvdw(e) for e in qdef["elements"]]) * float(radius_scale)
    feat_w = np.zeros((len(qdef["features"]), len(lig_idx)))
    for f, (_fam, names, w) in enumerate(qdef["features"]):
        for n, wi in zip(names, w, strict=True):
            feat_w[f, pos_of[n]] = wi
    feat_fam = np.asarray([int(f[0]) for f in qdef["features"]], dtype=np.int64)

    # Protein residues of the live layout, keyed like the bundle.
    rid = table.residue_ids()
    prot = table.is_protein
    res_keys: list[tuple[str, int]] = []
    res_slots: list[list[int]] = []
    ca_slot: list[int] = []
    seen: dict[int, int] = {}
    for i in np.flatnonzero(prot):
        r = int(rid[i])
        if r not in seen:
            seen[r] = len(res_keys)
            res_keys.append((str(table.chain[i]), int(table.resseq[i])))
            res_slots.append([])
            ca_slot.append(-1)
        k = seen[r]
        res_slots[k].append(int(i))
        if table.atom_name[i] == "CA":
            ca_slot[k] = int(i)
    width = max(len(s) for s in res_slots)
    res_atom_idx = np.full((len(res_keys), width), -1, dtype=np.int64)
    for k, s in enumerate(res_slots):
        res_atom_idx[k, : len(s)] = s
    key_to_res = {key: k for k, key in enumerate(res_keys)}
    query = SucosQuery(
        lig_idx=lig_idx,
        lig_alpha=gaussian_alpha(radii),
        feat_weights=feat_w,
        feat_family=feat_fam,
        res_atom_idx=res_atom_idx,
    )

    refs = bundle["references"]
    k_ref = len(refs)
    r_max = max(len(r["ligand_xyz"]) for r in refs)
    g_max = max(1, max(len(r["features"]) for r in refs))
    p_max = max(len(r["frame_pairs"]) for r in refs)
    lig_xyz = np.zeros((k_ref, r_max, 3))
    lig_alpha = np.ones((k_ref, r_max))
    lig_m = np.zeros((k_ref, r_max), dtype=bool)
    feat_xyz = np.zeros((k_ref, g_max, 3))
    feat_f = np.full((k_ref, g_max), -1, dtype=np.int64)
    cover = np.zeros((k_ref, len(res_keys)))
    frame_res = np.zeros((k_ref, p_max), dtype=np.int64)
    frame_ref = np.zeros((k_ref, p_max, 3))
    frame_m = np.zeros((k_ref, p_max))
    for k, r in enumerate(refs):
        n = len(r["ligand_xyz"])
        lig_xyz[k, :n] = r["ligand_xyz"]
        lig_alpha[k, :n] = gaussian_alpha(np.asarray([_rvdw(e) for e in r["ligand_elements"]]) * float(radius_scale))
        lig_m[k, :n] = True
        for g, (fam, pos) in enumerate(r["features"]):
            feat_xyz[k, g] = pos
            feat_f[k, g] = int(fam)
        for key in r["covered_query_residues"]:
            kk = key_to_res.get((str(key[0]), int(key[1])))
            if kk is not None:
                cover[k, kk] = 1.0
        for p, (key, ca) in enumerate(r["frame_pairs"]):
            kk = key_to_res.get((str(key[0]), int(key[1])))
            if kk is None or ca_slot[kk] < 0:
                continue
            frame_res[k, p] = kk
            frame_ref[k, p] = ca
            frame_m[k, p] = 1.0
        if frame_m[k].sum() < 3:
            raise ValueError(f"reference {r['id']}: fewer than 3 pocket frame pairs map to live residues")
    references = SucosReferences(
        lig_xyz=lig_xyz,
        lig_alpha=lig_alpha,
        lig_mask=lig_m,
        feat_xyz=feat_xyz,
        feat_family=feat_f,
        cover=cover,
        frame_res=frame_res,
        frame_ref_ca=frame_ref,
        frame_mask=frame_m,
        query_ca_idx=np.asarray([max(c, 0) for c in ca_slot], dtype=np.int64),
        ids=tuple(r["id"] for r in refs),
    )
    return query, references


def rnp_system_parts(system_id: str) -> tuple[str, int, list[str], list[str]]:
    """``7b33__1__1.A__1.F`` -> ``("7b33", 1, ["A"], ["F"])`` (instance-1 chains only)."""
    parts = system_id.split("__")
    if len(parts) != 4:
        raise ValueError(f"not a PLINDER system id: {system_id}")
    pdb, biounit, rec, lig = parts

    def _chains(spec: str) -> list[str]:
        out = []
        for item in spec.split("_"):
            inst, _, asym = item.partition(".")
            if inst != "1":
                raise ValueError(f"{system_id}: symmetry-copy chain {item} is not supported")
            out.append(asym)
        return out

    return pdb, int(biounit), _chains(rec), _chains(lig)


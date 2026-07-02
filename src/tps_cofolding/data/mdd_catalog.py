"""MDD protein-ligand catalog: Zenodo trajectories + starting structures.

Enumerates protein-ligand complexes from
``data/external/mdd_zenodo/extracted/`` (Zenodo record 11172815).
Each complex directory contains GROMACS ``.gro`` topology and ``.xtc`` trajectory.
"""

from __future__ import annotations

import dataclasses
import logging
import re
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

_REPO_ROOT = __import__("tps_cofolding.paths", fromlist=["repo_root"]).repo_root()
_DEFAULT_ZENODO = _REPO_ROOT / "data" / "external" / "mdd_zenodo" / "extracted"
_DEFAULT_STRUCTURES = _REPO_ROOT / "cache" / "bm_targets" / "mdd_structures"

_AA3_TO1 = {
    "ALA": "A",
    "ARG": "R",
    "ASN": "N",
    "ASP": "D",
    "CYS": "C",
    "GLN": "Q",
    "GLU": "E",
    "GLY": "G",
    "HIS": "H",
    "ILE": "I",
    "LEU": "L",
    "LYS": "K",
    "MET": "M",
    "PHE": "F",
    "PRO": "P",
    "SER": "S",
    "THR": "T",
    "TRP": "W",
    "TYR": "Y",
    "VAL": "V",
    "HID": "H",
    "HIE": "H",
    "HIP": "H",
    "CYX": "C",
    "ASH": "D",
    "GLH": "E",
    "LYN": "K",
}

_COMMON_NON_LIGANDS = {
    "HOH", "WAT", "DOD", "SOL", "TIP", "TIP3", "T3P",
    "NA", "K", "CL", "MG", "CA", "MN", "ZN", "FE", "CU", "CO", "NI",
    "SO4", "PO4", "NO3", "ACT", "ACE", "NH4", "NA+", "CL-",
}

__all__ = [
    "LigandSpec",
    "MddTarget",
    "TrajectoryRef",
    "build_catalog",
    "extract_chain_sequences_from_gro",
    "extract_ligands_from_gro",
    "find_target",
    "gro_to_pdb",
    "list_complex_dirs",
    "resolve_complex_files",
    "resolve_zenodo_extract_root",
    "sanitize_name",
]


@dataclasses.dataclass(frozen=True)
class TrajectoryRef:
    """One MD trajectory file reference."""

    kind: str
    path: str
    topology: str | None = None


@dataclasses.dataclass(frozen=True)
class LigandSpec:
    """One ligand entity in a protein-ligand complex."""

    chain_id: str
    resname: str
    smiles: str = ""
    ccd: str = ""


@dataclasses.dataclass
class MddTarget:
    """One MDD protein-ligand Boltz predict target."""

    name: str
    complex_dir: str
    gro_path: str
    pdb_path: str
    n_chains: int
    n_res: int
    n_ligands: int
    chain_sequences: dict[str, str]
    ligands: list[LigandSpec]
    trajectories: list[TrajectoryRef] = dataclasses.field(default_factory=list)
    split: str = ""
    cluster_id: str = ""
    yaml: str = ""
    hard_merge_key: str = ""
    category: str = "protein_ligand"

    def __post_init__(self) -> None:
        if not self.yaml:
            self.yaml = f"{self.name}.yaml"
        if not self.hard_merge_key:
            self.hard_merge_key = self.name

    def to_manifest_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "split": self.split,
            "cluster_id": self.cluster_id,
            "category": self.category,
            "complex_dir": self.complex_dir,
            "gro_path": self.gro_path,
            "pdb_path": self.pdb_path,
            "yaml": self.yaml,
            "n_chains": self.n_chains,
            "n_res": self.n_res,
            "n_ligands": self.n_ligands,
            "chain_sequences": self.chain_sequences,
            "ligands": [dataclasses.asdict(lig) for lig in self.ligands],
            "trajectories": [dataclasses.asdict(t) for t in self.trajectories],
            "hard_merge_key": self.hard_merge_key,
        }


@dataclasses.dataclass(frozen=True)
class _GroAtom:
    resname: str
    resseq: int
    atomname: str
    x: float
    y: float
    z: float


def sanitize_name(stem: str) -> str:
    """Convert complex directory name to manifest/YAML stem."""
    name = stem.lower().replace("-", "_")
    name = re.sub(r"[^a-z0-9_]+", "_", name)
    return re.sub(r"_+", "_", name).strip("_")


def _rel(path: Path, repo_root: Path) -> str:
    try:
        return str(path.resolve().relative_to(repo_root.resolve()))
    except ValueError:
        return str(path.resolve())


def _parse_gro(path: Path) -> list[_GroAtom]:
    """Parse GROMACS GRO coordinates (positions in nanometers)."""
    lines = path.read_text(errors="replace").splitlines()
    if len(lines) < 3:
        raise ValueError(f"invalid GRO file: {path}")
    try:
        n_atoms = int(lines[1].strip())
    except ValueError as exc:
        raise ValueError(f"invalid GRO atom count in {path}") from exc

    atoms: list[_GroAtom] = []
    for line_no, line in enumerate(lines[2 : 2 + n_atoms], start=3):
        if len(line) < 44:
            logger.warning(
                "skipping malformed GRO line %d in %s (len=%d, need >= 44)",
                line_no,
                path,
                len(line),
            )
            continue
        resname = line[5:10].strip()
        atomname = line[10:15].strip()
        resseq_raw = line[0:5].strip()
        try:
            resseq = int(resseq_raw)
        except ValueError as exc:
            raise ValueError(
                f"invalid GRO residue number {resseq_raw!r} on line {line_no} in {path} "
                f"(columns 0-5; atom serial is columns 15-20)"
            ) from exc
        x = float(line[20:28])
        y = float(line[28:36])
        z = float(line[36:44])
        atoms.append(
            _GroAtom(
                resname=resname,
                resseq=resseq,
                atomname=atomname,
                x=x,
                y=y,
                z=z,
            )
        )
    if len(atoms) != n_atoms:
        raise ValueError(
            f"GRO atom count mismatch in {path}: header declares {n_atoms} "
            f"but parsed {len(atoms)} atom line(s)"
        )
    return atoms


def _is_protein_residue(resname: str) -> bool:
    return resname in _AA3_TO1


def _is_non_ligand_residue(resname: str) -> bool:
    return resname.upper() in _COMMON_NON_LIGANDS


def extract_chain_sequences_from_gro(gro_path: Path) -> dict[str, str]:
    """Extract one-letter protein sequences per chain from a GRO file."""
    atoms = _parse_gro(gro_path)
    chains: dict[str, list[tuple[int, str]]] = {"A": []}
    seen: dict[str, set[int]] = {"A": set()}

    for atom in atoms:
        if not _is_protein_residue(atom.resname):
            continue
        if atom.resseq in seen["A"]:
            continue
        seen["A"].add(atom.resseq)
        chains["A"].append((atom.resseq, _AA3_TO1[atom.resname]))

    out: dict[str, str] = {}
    for chain_id, residues in chains.items():
        residues.sort(key=lambda x: x[0])
        if residues:
            out[chain_id] = "".join(aa for _, aa in residues)
    return out


def extract_ligands_from_gro(gro_path: Path) -> list[LigandSpec]:
    """Identify ligand residues and derive SMILES when RDKit is available."""
    atoms = _parse_gro(gro_path)
    ligand_resnames: list[str] = []
    seen: set[str] = set()
    for atom in atoms:
        resname = atom.resname.strip()
        if _is_protein_residue(resname) or _is_non_ligand_residue(resname):
            continue
        if resname not in seen:
            seen.add(resname)
            ligand_resnames.append(resname)

    ligands: list[LigandSpec] = []
    chain_ids = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
    for idx, resname in enumerate(ligand_resnames):
        chain_id = chain_ids[idx] if idx < len(chain_ids) else f"L{idx}"
        smiles = _ligand_smiles_from_gro(gro_path, resname)
        ccd = resname if len(resname) <= 3 and resname.isalnum() else ""
        ligands.append(
            LigandSpec(
                chain_id=chain_id,
                resname=resname,
                smiles=smiles,
                ccd=ccd if ccd and not smiles else "",
            )
        )
    return ligands


def _ligand_smiles_from_gro(gro_path: Path, resname: str) -> str:
    """Best-effort SMILES for one ligand residue via RDKit."""
    try:
        from rdkit import Chem
    except ImportError:
        return ""

    atoms = _parse_gro(gro_path)
    pdb_lines = [
        "HEADER    MDD LIGAND",
        "COMPND    MDD LIGAND",
    ]
    serial = 1
    for atom in atoms:
        if atom.resname != resname:
            continue
        pdb_lines.append(
            f"HETATM{serial:5d} {atom.atomname:>4s} {resname:>3s} A{atom.resseq:4d}    "
            f"{atom.x * 10.0:8.3f}{atom.y * 10.0:8.3f}{atom.z * 10.0:8.3f}  1.00  0.00           C  "
        )
        serial += 1
    if serial == 1:
        return ""
    pdb_lines.append("END")
    mol = Chem.MolFromPDBBlock("\n".join(pdb_lines), sanitize=False, removeHs=False)
    if mol is None:
        return ""
    try:
        Chem.SanitizeMol(mol)
    except Exception:  # noqa: BLE001
        return ""
    return Chem.MolToSmiles(mol)


def _gro_chain_id_for_atom(
    atom: _GroAtom,
    *,
    ligand_chain_by_resname: dict[str, str],
) -> str:
    """Map one GRO atom to a PDB chain id (protein A; ligands B, C, ...)."""
    if _is_protein_residue(atom.resname):
        return "A"
    if _is_non_ligand_residue(atom.resname):
        return "A"
    return ligand_chain_by_resname.get(atom.resname.strip(), "A")


def gro_to_pdb(gro_path: Path, pdb_path: Path) -> None:
    """Write a minimal PDB from a GRO topology (for native X1 mapping).

    GRO coordinates are in nanometers; PDB columns are written in ångströms.
    Protein residues use chain A; each distinct ligand resname maps to B, C, ...
    consistent with :func:`extract_ligands_from_gro`.
    """
    atoms = _parse_gro(gro_path)
    ligand_resnames: list[str] = []
    seen_lig: set[str] = set()
    for atom in atoms:
        resname = atom.resname.strip()
        if _is_protein_residue(resname) or _is_non_ligand_residue(resname):
            continue
        if resname not in seen_lig:
            seen_lig.add(resname)
            ligand_resnames.append(resname)
    chain_ids = "BCDEFGHIJKLMNOPQRSTUVWXYZ"
    ligand_chain_by_resname = {
        resname: chain_ids[idx] if idx < len(chain_ids) else f"L{idx}"
        for idx, resname in enumerate(ligand_resnames)
    }

    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "HEADER    MDD HOLO STRUCTURE",
        "COMPND    MDD HOLO STRUCTURE",
    ]
    for serial, atom in enumerate(atoms, start=1):
        record = "ATOM" if _is_protein_residue(atom.resname) else "HETATM"
        chain_id = _gro_chain_id_for_atom(
            atom,
            ligand_chain_by_resname=ligand_chain_by_resname,
        )
        x_ang = atom.x * 10.0
        y_ang = atom.y * 10.0
        z_ang = atom.z * 10.0
        lines.append(
            f"{record:<6}{serial:5d} {atom.atomname:>4s} {atom.resname:>3s} "
            f"{chain_id}{atom.resseq:4d}    {x_ang:8.3f}{y_ang:8.3f}{z_ang:8.3f}"
            f"  1.00  0.00           C  "
        )
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n")


def resolve_zenodo_extract_root(zenodo_root: Path) -> Path:
    """Return the directory that directly contains per-complex subdirs.

    Zenodo ships ``MD_dataset.tar.gz`` with a top-level ``MD_dataset/`` folder.
    Accept either ``extracted/{id}/`` or ``extracted/MD_dataset/{id}/``.
    """
    nested = zenodo_root / "MD_dataset"
    if nested.is_dir():
        return nested
    return zenodo_root


def list_complex_dirs(zenodo_root: Path) -> list[Path]:
    """Return sorted complex directories under *zenodo_root*."""
    root = resolve_zenodo_extract_root(zenodo_root)
    if not root.is_dir():
        return []
    dirs = [p for p in root.iterdir() if p.is_dir()]
    return sorted(dirs, key=lambda p: p.name.lower())


def resolve_complex_files(complex_dir: Path) -> tuple[Path | None, Path | None]:
    """Return ``(gro_path, xtc_path)`` for one complex directory."""
    gro_files = sorted(complex_dir.glob("*.gro"))
    xtc_files = sorted(complex_dir.glob("*.xtc"))
    gro = gro_files[0] if gro_files else None
    xtc = xtc_files[0] if xtc_files else None
    return gro, xtc


def build_catalog(
    *,
    zenodo_root: Path | str | None = None,
    structures_root: Path | str | None = None,
    repo_root: Path | str | None = None,
    write_pdbs: bool = True,
) -> list[MddTarget]:
    """Enumerate all MDD protein-ligand complexes with trajectory links."""
    root = Path(repo_root) if repo_root is not None else _REPO_ROOT
    zenodo = Path(zenodo_root) if zenodo_root is not None else _DEFAULT_ZENODO
    structures = Path(structures_root) if structures_root is not None else _DEFAULT_STRUCTURES

    targets: list[MddTarget] = []
    for complex_dir in list_complex_dirs(zenodo):
        gro, xtc = resolve_complex_files(complex_dir)
        if gro is None:
            logger.warning("skipping %s: no .gro topology", complex_dir.name)
            continue

        name = sanitize_name(complex_dir.name)
        seqs = extract_chain_sequences_from_gro(gro)
        ligands = extract_ligands_from_gro(gro)
        if not seqs:
            logger.warning("skipping %s: no protein sequence", complex_dir.name)
            continue
        if not ligands:
            logger.warning("skipping %s: no ligand residues", complex_dir.name)
            continue

        pdb_path = structures / f"{name}.pdb"
        if write_pdbs:
            gro_to_pdb(gro, pdb_path)

        trajs: list[TrajectoryRef] = []
        if xtc is not None:
            trajs.append(
                TrajectoryRef(
                    kind="explicit_solv_amber99sbildn",
                    path=_rel(xtc, root),
                    topology=_rel(gro, root),
                )
            )

        n_res = sum(len(s) for s in seqs.values())
        targets.append(
            MddTarget(
                name=name,
                complex_dir=_rel(complex_dir, root),
                gro_path=_rel(gro, root),
                pdb_path=_rel(pdb_path, root),
                n_chains=len(seqs),
                n_res=n_res,
                n_ligands=len(ligands),
                chain_sequences=seqs,
                ligands=ligands,
                trajectories=trajs,
            )
        )

    return targets


def find_target(name: str, *, repo_root: Path | str | None = None) -> MddTarget:
    """Look up one catalog target by name."""
    targets = build_catalog(repo_root=repo_root, write_pdbs=False)
    for target in targets:
        if target.name == name:
            return target
    known = ", ".join(sorted(t.name for t in targets[:20]))
    raise KeyError(f"unknown MDD target {name!r}; known targets include: {known}")

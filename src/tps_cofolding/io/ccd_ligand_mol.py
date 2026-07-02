"""CCD-pickle ligand loading and deterministic Boltz↔RDKit heavy-atom matching."""

from __future__ import annotations

import logging
import pickle
import re
from pathlib import Path
from typing import Any, Sequence

import numpy as np

logger = logging.getLogger(__name__)

# Boltz assigns synthetic residue names (LIG1, LIG2, …) to YAML SMILES ligands.
# These are not real CCD codes and must not be resolved via the global CCD cache.
_SYNTHETIC_LIG_RE = re.compile(r"^LIG\d+$", re.IGNORECASE)


def is_synthetic_lig_ccd_code(ccd_code: str | None) -> bool:
    """Return True when *ccd_code* is a Boltz synthetic SMILES-ligand token."""
    if not ccd_code:
        return False
    return _SYNTHETIC_LIG_RE.match(str(ccd_code).strip()) is not None


def _normalized_molecule_search_dirs(
    mol_dirs: Path | str | Sequence[Path | str] | None,
) -> tuple[Path, ...]:
    if mol_dirs is None:
        return ()
    if isinstance(mol_dirs, (str, Path)):
        return (Path(mol_dirs),)
    return tuple(Path(p) for p in mol_dirs)


def load_ccd_ligand_mol(
    ccd_code: str,
    mol_dirs: Path | str | Sequence[Path | str] | None,
) -> Any:
    """Load a heavy-atom RDKit mol from a Boltz ``{CCD}.pkl`` cache file."""
    from rdkit import Chem  # noqa: PLC0415

    code = str(ccd_code).strip().upper()
    dirs = _normalized_molecule_search_dirs(mol_dirs)
    pkl_path: Path | None = None
    for mdir in dirs:
        candidate = mdir / f"{code}.pkl"
        if candidate.is_file():
            pkl_path = candidate
            break
    if pkl_path is None:
        dirs_str = ", ".join(str(d) for d in dirs) or "(none)"
        raise FileNotFoundError(
            f"CCD '{code}' molecule pickle not found in mol_dirs ({dirs_str})."
        )
    with pkl_path.open("rb") as fh:
        mol = pickle.load(fh)  # noqa: S301 — trusted local Boltz cache file
    if mol is None:
        raise ValueError(f"CCD pickle {pkl_path} did not contain a valid RDKit mol.")
    return mol


def rdkit_atom_name(atom: Any) -> str:
    """Return the CCD/Boltz atom name from an RDKit atom, or empty string."""
    if atom.HasProp("name"):
        return str(atom.GetProp("name")).strip().upper()
    if atom.HasProp("atom_name"):
        return str(atom.GetProp("atom_name")).strip().upper()
    return ""


def rdkit_name_to_idx(mol: Any) -> dict[str, int]:
    """Map upper-case atom names to RDKit indices (first wins on duplicates)."""
    out: dict[str, int] = {}
    for atom in mol.GetAtoms():
        name = rdkit_atom_name(atom)
        if name and name not in out:
            out[name] = int(atom.GetIdx())
    return out


def match_heavy_by_ccd_names(
    boltz_atom_names: Sequence[str],
    ccd_mol: Any,
) -> dict[int, int]:
    """Map Boltz/PDB slot index → RDKit heavy index by exact CCD atom name."""
    name_to_idx = rdkit_name_to_idx(ccd_mol)
    pdb_to_rk: dict[int, int] = {}
    missing: list[str] = []
    for pdb_i, raw_name in enumerate(boltz_atom_names):
        name = str(raw_name).strip().upper()
        rk_idx = name_to_idx.get(name)
        if rk_idx is None:
            missing.append(name)
            continue
        pdb_to_rk[pdb_i] = int(rk_idx)
    if missing:
        raise ValueError(
            f"CCD name match missing {len(missing)} Boltz atom name(s): "
            f"{missing[:8]}{'...' if len(missing) > 8 else ''}"
        )
    if len(pdb_to_rk) != len(boltz_atom_names):
        raise ValueError(
            f"CCD name match incomplete: matched {len(pdb_to_rk)}/"
            f"{len(boltz_atom_names)} heavy atoms."
        )
    return pdb_to_rk


def _match_heavy_by_substructure(
    boltz_atom_names: Sequence[str],
    heavy_positions_ang: np.ndarray,
    heavy_z: np.ndarray,
    smiles: str,
) -> dict[int, int]:
    """Fallback: AssignBondOrdersFromTemplate + GetSubstructMatch, then Hungarian."""
    from tps_cofolding.physics.openmm.boltz_pdb import _match_pdb_to_rdkit_heavy_atoms

    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Chem import AllChem  # noqa: PLC0415

    template = Chem.MolFromSmiles(smiles)
    if template is None:
        raise ValueError(f"could not parse ligand SMILES {smiles!r} for substructure match")

    pdb_block = Chem.MolToPDBBlock(
        _coords_to_rdkit_mol(boltz_atom_names, heavy_positions_ang, heavy_z)
    )
    pdb_mol = Chem.MolFromPDBBlock(pdb_block, removeHs=False, sanitize=False)
    if pdb_mol is None:
        raise ValueError("could not build RDKit mol from Boltz heavy coordinates")

    prepared = AllChem.AssignBondOrdersFromTemplate(template, Chem.RemoveHs(pdb_mol))
    prepared_h = Chem.AddHs(prepared, addCoords=True)

    params = AllChem.ETKDGv3()
    params.randomSeed = 0
    if AllChem.EmbedMolecule(prepared_h, params) < 0:
        AllChem.EmbedMolecule(prepared_h, AllChem.EmbedParameters())

    heavy_rk_idx = sorted(
        a.GetIdx() for a in prepared_h.GetAtoms() if a.GetAtomicNum() > 1
    )
    conf = prepared_h.GetConformer()
    pos_embed = np.array(
        [
            [conf.GetAtomPosition(j).x, conf.GetAtomPosition(j).y, conf.GetAtomPosition(j).z]
            for j in heavy_rk_idx
        ],
        dtype=np.float64,
    )
    rdkit_z = np.array(
        [int(prepared_h.GetAtomWithIdx(j).GetAtomicNum()) for j in heavy_rk_idx],
        dtype=np.int64,
    )
    pdb_to_heavy = _match_pdb_to_rdkit_heavy_atoms(
        heavy_positions_ang, pos_embed, heavy_z, rdkit_z,
    )
    return {
        pdb_i: int(heavy_rk_idx[heavy_i])
        for pdb_i, heavy_i in pdb_to_heavy.items()
    }


def _coords_to_rdkit_mol(
    atom_names: Sequence[str],
    coords: np.ndarray,
    z_arr: np.ndarray,
) -> Any:
    """Build a minimal RDKit mol from names/coords/elements (for template assignment)."""
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    rw = Chem.RWMol()
    for z in z_arr:
        rw.AddAtom(Chem.Atom(int(z)))
    conf = Chem.Conformer(len(atom_names))
    for i, (name, xyz) in enumerate(zip(atom_names, coords, strict=True)):
        atom = rw.GetAtomWithIdx(i)
        atom.SetProp("name", str(name).strip().upper())
        conf.SetAtomPosition(i, Point3D(float(xyz[0]), float(xyz[1]), float(xyz[2])))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    return mol


def prepare_ligand_h_mol(
    *,
    heavy_positions_ang: np.ndarray,
    heavy_z: np.ndarray,
    boltz_atom_names: Sequence[str],
    smiles: str | None = None,
    ccd_code: str | None = None,
    mol_dirs: Path | str | Sequence[Path | str] | None = None,
) -> tuple[Any, dict[int, int], list[int]]:
    """Return ``(rdmol_h, pdb_to_rk, heavy_rk_idx)`` with constrained heavy coords.

    Prefer CCD-name matching when *ccd_code* and *mol_dirs* are available; otherwise
    fall back to SMILES substructure matching, then distance/element Hungarian.
    """
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Chem import AllChem  # noqa: PLC0415
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    n_heavy = heavy_positions_ang.shape[0]
    if len(boltz_atom_names) != n_heavy:
        raise ValueError(
            f"boltz_atom_names length ({len(boltz_atom_names)}) != "
            f"heavy count ({n_heavy})"
        )

    pdb_to_rk: dict[int, int] | None = None
    base_mol: Any | None = None

    if ccd_code and mol_dirs is not None and not is_synthetic_lig_ccd_code(ccd_code):
        try:
            base_mol = load_ccd_ligand_mol(ccd_code, mol_dirs)
            pdb_to_rk = match_heavy_by_ccd_names(boltz_atom_names, base_mol)
            logger.debug(
                "CCD name match for %s: %d/%d heavy atoms.",
                ccd_code,
                len(pdb_to_rk),
                n_heavy,
            )
        except (FileNotFoundError, ValueError) as exc:
            logger.warning(
                "CCD name match failed for %r (%s); falling back to SMILES path.",
                ccd_code,
                exc,
            )

    if pdb_to_rk is None:
        if smiles is None:
            raise ValueError(
                "prepare_ligand_h_mol requires ccd_code+mol_dirs or smiles for fallback."
            )
        try:
            pdb_to_rk = _match_heavy_by_substructure(
                boltz_atom_names, heavy_positions_ang, heavy_z, smiles,
            )
            template = Chem.MolFromSmiles(smiles)
            if template is None:
                raise ValueError(f"invalid SMILES {smiles!r}")
            base_mol = template
        except ValueError as exc:
            logger.warning(
                "Substructure ligand match failed (%s); using distance fallback.",
                exc,
            )
            from tps_cofolding.physics.openmm.boltz_pdb import _match_pdb_to_rdkit_heavy_atoms

            rdmol = Chem.MolFromSmiles(smiles)
            if rdmol is None:
                raise ValueError(f"could not parse ligand SMILES {smiles!r}") from exc
            base_mol = rdmol
            rdmol_h_tmp = Chem.AddHs(rdmol)
            params = AllChem.ETKDGv3()
            params.randomSeed = 0
            if AllChem.EmbedMolecule(rdmol_h_tmp, params) < 0:
                AllChem.EmbedMolecule(rdmol_h_tmp, AllChem.EmbedParameters())
            conf_tmp = rdmol_h_tmp.GetConformer()
            heavy_rk_idx_tmp = sorted(
                a.GetIdx() for a in rdmol_h_tmp.GetAtoms() if a.GetAtomicNum() > 1
            )
            pos_embed = np.array(
                [
                    [
                        conf_tmp.GetAtomPosition(j).x,
                        conf_tmp.GetAtomPosition(j).y,
                        conf_tmp.GetAtomPosition(j).z,
                    ]
                    for j in heavy_rk_idx_tmp
                ],
                dtype=np.float64,
            )
            rdkit_z = np.array(
                [
                    int(rdmol_h_tmp.GetAtomWithIdx(j).GetAtomicNum())
                    for j in heavy_rk_idx_tmp
                ],
                dtype=np.int64,
            )
            pdb_to_heavy = _match_pdb_to_rdkit_heavy_atoms(
                heavy_positions_ang, pos_embed, heavy_z, rdkit_z,
            )
            pdb_to_rk = {
                pdb_i: int(heavy_rk_idx_tmp[heavy_i])
                for pdb_i, heavy_i in pdb_to_heavy.items()
            }

    assert pdb_to_rk is not None and base_mol is not None
    rdmol_h = Chem.AddHs(base_mol, addCoords=True)
    if rdmol_h.GetNumConformers() == 0:
        params = AllChem.ETKDGv3()
        params.randomSeed = 0
        if AllChem.EmbedMolecule(rdmol_h, params) < 0:
            AllChem.EmbedMolecule(rdmol_h, AllChem.EmbedParameters())

    conf = rdmol_h.GetConformer()
    heavy_rk_idx = sorted(
        a.GetIdx() for a in rdmol_h.GetAtoms() if a.GetAtomicNum() > 1
    )
    if len(heavy_rk_idx) != n_heavy:
        raise ValueError(
            f"RDKit heavy count ({len(heavy_rk_idx)}) != Boltz heavy count ({n_heavy})"
        )

    for pdb_i in range(n_heavy):
        rk_j = pdb_to_rk[pdb_i]
        x, y, z = heavy_positions_ang[pdb_i]
        conf.SetAtomPosition(rk_j, Point3D(float(x), float(y), float(z)))

    mp = AllChem.MMFFGetMoleculeProperties(rdmol_h, mmffVariant="MMFF94s")
    if mp is not None:
        mmff = AllChem.MMFFGetMoleculeForceField(rdmol_h, mp)
        for j in heavy_rk_idx:
            mmff.AddFixedPoint(j)
        mmff.Minimize(maxIts=500)

    return rdmol_h, pdb_to_rk, heavy_rk_idx


__all__ = [
    "is_synthetic_lig_ccd_code",
    "load_ccd_ligand_mol",
    "match_heavy_by_ccd_names",
    "prepare_ligand_h_mol",
    "rdkit_atom_name",
    "rdkit_name_to_idx",
]

"""Shared test molecules and poses for the exact-port tests (RDKit builds them, the ports never see RDKit).

Every port is validated against the RDKit oracle on these: varied chemistry (rings of several sizes,
donors/acceptors, charged groups, halogens, flexible chains, a cofactor-sized ligand) and random
rigid poses / conformers, so sign conventions, feature typing and iteration structure are all
exercised. Deterministic: seeds are fixed.
"""

from __future__ import annotations

import numpy as np

SMILES: dict[str, str] = {
    "aspirin": "CC(=O)Oc1ccccc1C(=O)O",
    "salicylamide": "NC(=O)c1ccccc1O",
    "ibuprofen": "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "lidocaine": "CCN(CC)CC(=O)Nc1c(C)cccc1C",
    "chlorobenzamide_pip": "O=C(NCC1CCN(CC1)C)c1ccc(Cl)cc1",
    "indole_acid": "OC(=O)CCc1c[nH]c2ccccc12",
    "sulfonamide": "NS(=O)(=O)c1ccc(cc1)C(=O)Nc1ncccn1",
    "cyclopropyl_fluoro": "FC(F)(F)c1ccc(cc1)C(=O)N1CC1",
    "flexible_ether": "CCCCOc1ccccc1C(=O)NCC",
    "propranolol_like": "CC(C)NCC(O)COc1cccc2ccccc12",
    "biotin_like": "O=C1N[C@@H]2[C@H](CCCCC(=O)O)SC[C@@H]2N1",
    "fad_fragment": "Cc1cc2nc3c(=O)[nH]c(=O)nc-3n(C[C@H](O)[C@H](O)[C@H](O)COP(=O)(O)O)c2cc1C",
    "bromotryptophan": "N[C@@H](Cc1c[nH]c2cc(Br)ccc12)C(=O)O",
}


def embed(smiles: str, seed: int = 7, name: str | None = None):
    """Heavy-atom RDKit molecule with one ETKDG conformer (hydrogens removed after embedding), named atoms."""
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Chem import AllChem  # noqa: PLC0415

    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) < 0:
        raise RuntimeError(f"embedding failed: {smiles}")
    mol = Chem.RemoveHs(mol)
    for a in mol.GetAtoms():
        a.SetProp("_Name", f"{a.GetSymbol()}{a.GetIdx()}")
    if name:
        mol.SetProp("_Name", name)
    return mol


def all_molecules(seed: int = 7) -> dict[str, object]:
    return {k: embed(s, seed=seed, name=k) for k, s in SMILES.items()}


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    """Uniform random rotation matrix (QR of a Gaussian matrix, sign-fixed, det +1)."""
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 2] *= -1
    return q


def random_rigid_pose(xyz: np.ndarray, rng: np.random.Generator, shift: float = 3.0) -> np.ndarray:
    """``xyz`` rotated about its centroid by a random rotation and translated by ``N(0, shift)``."""
    c = xyz.mean(0)
    return (xyz - c) @ random_rotation(rng).T + c + rng.normal(0.0, shift, size=3)


def with_coords(mol, xyz: np.ndarray):
    """Copy of ``mol`` whose conformer is ``xyz`` (RDKit atom order)."""
    from rdkit import Chem  # noqa: PLC0415
    from rdkit.Geometry import Point3D  # noqa: PLC0415

    out = Chem.Mol(mol)
    conf = out.GetConformer()
    for i, p in enumerate(np.asarray(xyz, dtype=np.float64)):
        conf.SetAtomPosition(i, Point3D(float(p[0]), float(p[1]), float(p[2])))
    return out


def conformers(smiles: str, n: int, seed: int = 11) -> list:
    """``n`` distinct conformers of one molecule, each as its own heavy-atom molecule."""
    return [embed(smiles, seed=seed + k) for k in range(n)]

"""``canonical_frame`` against ``rdMolTransforms.ComputeCanonicalTransform`` (RDKit = the oracle, never the port)."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms
from rdkit.Geometry import Point3D

from tests.rdkit_exact.molecules import all_molecules, random_rigid_pose, random_rotation, with_coords
from tps_cofolding.physics.cv.rdkit_exact import canonical_frame as cf

ABS_TOL = 1e-12  # the contract; the achieved agreement is bit-exact and asserted as such below


def rdkit_transform(mol, **kw) -> tuple[np.ndarray, np.ndarray]:
    m = np.asarray(rdMolTransforms.ComputeCanonicalTransform(mol.GetConformer(), **kw), dtype=np.float64)
    return m[:3, :3], m[:3, 3]


def atomic_nums(mol) -> np.ndarray:
    return np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=np.int64)


def point_cloud_mol(xyz: np.ndarray, atomic_num: int = 6):
    """Unbonded atoms with a conformer, enough for ``ComputeCanonicalTransform``."""
    rw = Chem.RWMol()
    for _ in range(len(xyz)):
        rw.AddAtom(Chem.Atom(atomic_num))
    conf = Chem.Conformer(len(xyz))
    for i, p in enumerate(np.asarray(xyz, dtype=np.float64)):
        conf.SetAtomPosition(i, Point3D(*map(float, p)))
    mol = rw.GetMol()
    mol.AddConformer(conf, assignId=True)
    return mol


@pytest.fixture(scope="module")
def molecules():
    return all_molecules()


def _compare(mol, xyz, ignore_hs: bool = True, normalize: bool = False) -> float:
    """Largest |port - RDKit| over the rotation and translation entries."""
    rot, tr = cf.compute_canonical_transform(xyz, atomic_nums(mol), ignore_hs=ignore_hs, normalize_covar=normalize)
    r_ref, t_ref = rdkit_transform(with_coords(mol, xyz), normalizeCovar=normalize, ignoreHs=ignore_hs)
    return max(float(np.abs(rot - r_ref).max()), float(np.abs(tr - t_ref).max()))


def test_matches_rdkit_on_random_rigid_poses(molecules):
    rng = np.random.default_rng(0)
    diffs = []
    for mol in molecules.values():
        xyz0 = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
        for k in range(100):
            xyz = random_rigid_pose(xyz0, rng) if k else xyz0
            diffs.append(_compare(mol, xyz))
    diffs = np.asarray(diffs)
    assert len(diffs) == 100 * len(molecules)
    assert diffs.max() <= ABS_TOL
    assert (diffs == 0.0).all(), f"{int((diffs > 0).sum())} of {len(diffs)} poses are not bit-exact (worst {diffs.max():.3e})"


def test_eigen_33_deflation_is_what_rdkit_uses(molecules, monkeypatch):
    """With Eigen 3.4.0's deflation test some poses take one QR step more or less and flip eigenvector signs."""
    monkeypatch.setattr(cf, "EIGEN_33", False)
    rng = np.random.default_rng(0)
    worst = 0.0
    for mol in molecules.values():
        xyz0 = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
        for k in range(100):
            xyz = random_rigid_pose(xyz0, rng) if k else xyz0
            worst = max(worst, _compare(mol, xyz))
    assert worst > 1e-3, "the installed RDKit no longer behaves like Eigen 3.3; revisit EIGEN_33"


@pytest.mark.parametrize("normalize", [False, True])
@pytest.mark.parametrize("ignore_hs", [True, False])
def test_hydrogens_and_normalisation_flags(molecules, ignore_hs, normalize):
    rng = np.random.default_rng(3)
    for mol in molecules.values():
        mol_h = Chem.AddHs(mol, addCoords=True)
        xyz0 = np.asarray(mol_h.GetConformer().GetPositions(), dtype=np.float64)
        for k in range(5):
            xyz = random_rigid_pose(xyz0, rng) if k else xyz0
            assert _compare(mol_h, xyz, ignore_hs=ignore_hs, normalize=normalize) == 0.0


def test_degenerate_point_sets():
    rng = np.random.default_rng(5)
    clouds = {
        "planar": np.c_[rng.normal(size=(12, 2)) * [4.0, 1.5], np.zeros(12)],
        "collinear_noisy": np.c_[np.linspace(-6, 6, 9), rng.normal(scale=1e-7, size=9), rng.normal(scale=1e-7, size=9)],
        "collinear_exact": np.c_[np.linspace(-6, 6, 9), np.zeros(9), np.zeros(9)],
        "cube": np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], dtype=float),
        "square_prism": np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-2.5, 2.5)], dtype=float),
        "xz_decoupled": np.array([[1, 0.3, 0], [-1, -0.2, 0], [0, 0.7, 1], [0, -0.4, -1], [0.5, 0.1, 0]], dtype=float),
        "two_atoms": np.array([[0.0, 0.0, 0.0], [1.0, 2.0, 3.0]]),
        "single_atom": np.array([[1.5, -2.5, 0.5]]),
        "elongated_chain": np.c_[np.linspace(-9, 9, 19), 0.3 * np.sin(np.linspace(0, 6, 19)), 0.1 * np.cos(np.linspace(0, 6, 19))],
    }
    for name, xyz in clouds.items():
        for k in range(6):
            pts = xyz if k == 0 else (xyz - xyz.mean(0)) @ random_rotation(rng).T + rng.normal(size=3)
            mol = point_cloud_mol(pts)
            rot, tr = cf.compute_canonical_transform(pts, atomic_nums(mol))
            r_ref, t_ref = rdkit_transform(mol)
            assert np.array_equal(rot, r_ref) and np.array_equal(tr, t_ref), (name, k)


def test_self_adjoint_eigen_3x3_values_and_vectors():
    rng = np.random.default_rng(11)
    for _ in range(300):
        a = rng.normal(size=(3, 3)) * rng.choice([1e-3, 1.0, 1e3])
        m = a @ a.T if rng.random() < 0.7 else (a + a.T)
        vals, vecs = cf.self_adjoint_eigen_3x3(m)
        assert np.all(np.diff(vals) >= 0)
        ref = np.linalg.eigvalsh(m)
        assert np.allclose(vals, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())
        assert np.allclose(vecs.T @ vecs, np.eye(3), atol=1e-13)
        assert np.allclose(m @ vecs, vecs * vals, atol=1e-12 * np.abs(ref).max())


def test_self_adjoint_eigen_3x3_signs_match_eigen_via_rdkit():
    """Rebuild RDKit's transform from the solver alone: rows are the eigenvectors in descending order with the det fix."""
    rng = np.random.default_rng(13)
    for _ in range(200):
        n = int(rng.integers(3, 30))
        pts = rng.normal(size=(n, 3)) @ np.diag(rng.uniform(0.2, 5.0, size=3)) @ random_rotation(rng).T + rng.normal(size=3) * 5
        z = np.full(n, 6)
        c = cf.centroid(pts, z)
        xx, xy, xz, yy, yz, zz = cf.covariance_terms(pts, z, c)
        vals, vecs = cf.self_adjoint_eigen_3x3(np.array([[xx, xy, xz], [xy, yy, yz], [xz, yz, zz]]))
        order = sorted(range(3), key=lambda i: vals[i], reverse=True)
        rot = np.stack([vecs[:, i] for i in order])
        if np.linalg.det(rot) < 0:
            rot[2] *= -1
        r_ref, _ = rdkit_transform(point_cloud_mol(pts))
        assert np.array_equal(rot, r_ref)


def test_transform_points_matches_rdkit_transform_conformer(molecules):
    rng = np.random.default_rng(17)
    for mol in molecules.values():
        xyz = random_rigid_pose(np.asarray(mol.GetConformer().GetPositions()), rng)
        m = with_coords(mol, xyz)
        t4 = rdMolTransforms.ComputeCanonicalTransform(m.GetConformer())
        rdMolTransforms.TransformConformer(m.GetConformer(), t4)
        moved = cf.transform_points(t4[:3, :3], t4[:3, 3], xyz)
        assert np.array_equal(moved, np.asarray(m.GetConformer().GetPositions()))


def test_torch_inputs_give_the_same_result(molecules):
    torch = pytest.importorskip("torch")
    mol = molecules["ibuprofen"]
    xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    rot_np, tr_np = cf.compute_canonical_transform(xyz, atomic_nums(mol))
    rot_t, tr_t = cf.compute_canonical_transform(torch.as_tensor(xyz), torch.as_tensor(atomic_nums(mol)))
    assert np.array_equal(rot_np, rot_t) and np.array_equal(tr_np, tr_t)

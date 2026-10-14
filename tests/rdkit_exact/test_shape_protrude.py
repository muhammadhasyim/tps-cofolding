"""``shape_protrude`` against ``rdShapeHelpers.ShapeProtrudeDist`` and RDKit's grid primitives, value for value."""

from __future__ import annotations

import numpy as np
import pytest
from rdkit import Chem
from rdkit.Chem import rdMolTransforms, rdShapeHelpers
from rdkit.Geometry import Point3D, rdGeometry

from tests.rdkit_exact.molecules import SMILES, all_molecules, conformers, random_rigid_pose, random_rotation, with_coords
from tps_cofolding.physics.cv.rdkit_exact import shape_protrude as sp
from tps_cofolding.physics.cv.rdkit_exact.mol_prep import mol_static


def vect_values(v) -> np.ndarray:
    """Decode a ``DiscreteValueVect`` pickle (version, type, bitsPerVal, mask, length, numInts, uint32 data)."""
    b = v.__getinitargs__()[0]
    _, bits, mask, length, n_ints = np.frombuffer(b[4:24], dtype="<u4")
    data = np.frombuffer(b[24 : 24 + 4 * int(n_ints)], dtype="<u4")
    idx = np.arange(int(length))
    per_int = 32 // int(bits)
    return ((data[idx // per_int] >> ((idx % per_int) * int(bits))) & int(mask)).astype(np.uint8)


def grid_values(g) -> np.ndarray:
    return vect_values(g.GetOccupancyVect()).reshape(g.GetNumZ(), g.GetNumY(), g.GetNumX())


def place(mol, rng: np.random.Generator, at: np.ndarray, spread: float) -> np.ndarray:
    """Random orientation of ``mol``'s conformer with its centroid at ``at + N(0, spread)``."""
    xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
    return (xyz - xyz.mean(0)) @ random_rotation(rng).T + at + rng.normal(0.0, spread, size=3)


@pytest.fixture(scope="module")
def molecules():
    return all_molecules()


@pytest.fixture(scope="module")
def statics(molecules):
    return {k: mol_static(m) for k, m in molecules.items()}


def port_value(xa, sa, xb, sb, **kw) -> float:
    return sp.shape_protrude_dist(xa, sa.atomic_num, xb, sb.atomic_num, rvdw1=sa.rdkit_rvdw, rvdw2=sb.rdkit_rvdw, **kw)


def test_vect_decoder_matches_getval():
    g = rdGeometry.UniformGrid3D(4.0, 3.0, 2.0, 0.5, offSet=Point3D(-1.0, -2.0, -3.0))
    g.SetSphereOccupancy(Point3D(0.3, -0.7, -2.1), 1.3, 0.25)
    v = g.GetOccupancyVect()
    assert np.array_equal(vect_values(v), np.fromiter((v[i] for i in range(len(v))), dtype=np.uint8, count=len(v)))
    assert int(vect_values(v).sum()) == v.GetTotalVal() > 0


def _pair_cases(molecules, rng):
    """(mol1, xyz1, key1, mol2, xyz2, key2): different molecules, same molecule in two conformers, near and far."""
    names = list(molecules)
    confs = {s: conformers(SMILES[s], 2) for s in ("ibuprofen", "flexible_ether", "lidocaine", "biotin_like")}
    cases = []
    i = 0
    while len(cases) < 330:
        a = names[i % len(names)]
        spread = (0.0, 0.5, 1.5, 3.0, 6.0, 12.0)[i % 6]
        ma = molecules[a]
        xa = random_rigid_pose(np.asarray(ma.GetConformer().GetPositions()), rng)
        if i % 4 == 3:  # the same molecule in another conformer
            s = list(confs)[(i // 4) % len(confs)]
            m1, m2 = confs[s]
            x1 = place(m1, rng, xa.mean(0), 0.0)
            x2 = place(m2, rng, x1.mean(0), spread)
            cases.append((m1, x1, s, m2, x2, s))
        else:
            b = names[int(rng.integers(len(names)))]
            xb = place(molecules[b], rng, xa.mean(0), spread)
            cases.append((ma, xa, a, molecules[b], xb, b))
        i += 1
    return cases


def test_matches_rdkit_on_random_pairs(molecules, statics):
    """Exact float equality on every pair: all inputs to the final division are integers."""
    rng = np.random.default_rng(1)
    cases = _pair_cases(molecules, rng)
    for m1, x1, k1, m2, x2, k2 in cases:  # a conformer of SMILES[k] has the atom order of molecules[k]
        ref = rdShapeHelpers.ShapeProtrudeDist(with_coords(m1, x1), with_coords(m2, x2), allowReordering=False)
        got = port_value(x1, statics[k1], x2, statics[k2])
        assert got == ref, (k1, k2, ref, got)
    assert len(cases) >= 300


def test_allow_reordering_matches_rdkit_default(molecules, statics):
    rng = np.random.default_rng(2)
    names = list(molecules)
    for i in range(60):
        a, b = names[i % len(names)], names[(i * 7 + 3) % len(names)]
        xa = random_rigid_pose(np.asarray(molecules[a].GetConformer().GetPositions()), rng)
        xb = place(molecules[b], rng, xa.mean(0), (0.5, 2.0, 8.0)[i % 3])
        m1, m2 = with_coords(molecules[a], xa), with_coords(molecules[b], xb)
        assert port_value(xa, statics[a], xb, statics[b], allow_reordering=True) == rdShapeHelpers.ShapeProtrudeDist(m1, m2)
        assert port_value(xa, statics[a], xb, statics[b], allow_reordering=False) == rdShapeHelpers.ShapeProtrudeDist(m1, m2, allowReordering=False)


def test_grids_and_geometry_match_rdkit_encoder(molecules, statics):
    """Each stage against RDKit: canonical box, union box, grid dimensions and offset, per-voxel occupancies, grid formula."""
    rng = np.random.default_rng(4)
    names = list(molecules)
    for i in range(40):
        a, b = names[i % len(names)], names[(i * 5 + 1) % len(names)]
        xa = random_rigid_pose(np.asarray(molecules[a].GetConformer().GetPositions()), rng)
        xb = place(molecules[b], rng, xa.mean(0), (0.0, 1.0, 4.0, 10.0)[i % 4])
        m1, m2 = with_coords(molecules[a], xa), with_coords(molecules[b], xb)
        sa, sb = statics[a], statics[b]
        g1, g2, geom = sp.encode_grids(xa, sa.atomic_num, xb, sb.atomic_num, rvdw1=sa.rdkit_rvdw, rvdw2=sb.rdkit_rvdw)

        t4 = rdMolTransforms.ComputeCanonicalTransform(m1.GetConformer())
        assert np.array_equal(geom.rot, t4[:3, :3]) and np.array_equal(geom.trans, t4[:3, 3])
        lb1, rt1 = rdShapeHelpers.ComputeConfBox(m1.GetConformer(), t4, 2.5)
        lb2, rt2 = rdShapeHelpers.ComputeConfBox(m2.GetConformer(), t4, 2.5)
        ulb, urt = rdShapeHelpers.ComputeUnionBox((lb1, rt1), (lb2, rt2))
        dims = urt - ulb
        assert np.array_equal(geom.offset, np.asarray(list(ulb)))
        ref1 = rdGeometry.UniformGrid3D(dims.x, dims.y, dims.z, 0.5, offSet=ulb)
        ref2 = rdGeometry.UniformGrid3D(dims.x, dims.y, dims.z, 0.5, offSet=ulb)
        assert geom.num == (ref1.GetNumX(), ref1.GetNumY(), ref1.GetNumZ())
        assert g1.shape == geom.shape
        rdShapeHelpers.EncodeShape(m1, ref1, -1, t4)
        rdShapeHelpers.EncodeShape(m2, ref2, -1, t4)
        assert np.array_equal(grid_values(ref1), g1)
        assert np.array_equal(grid_values(ref2), g2)
        assert sp.grid_protrude_distance(g1, g2) == rdGeometry.ProtrudeDistance(ref1, ref2)
        assert sp.grid_protrude_distance(g2, g1) == rdGeometry.ProtrudeDistance(ref2, ref1)


@pytest.mark.parametrize("max_layers", [-1, 1, 2, 3, 4])
def test_sphere_occupancy_matches_rdkit(max_layers):
    """Random spheres (also straddling and outside the grid), several step sizes and layer counts."""
    rng = np.random.default_rng(6 + max_layers)
    for _ in range(25):
        dims = rng.uniform(4.0, 14.0, size=3)
        spacing = float(rng.choice([0.5, 0.4, 0.25]))
        offset = rng.normal(size=3) * 3
        step = float(rng.choice([0.25, 0.2, 0.5]))
        n_sph = int(rng.integers(1, 12))
        centers = offset + dims * rng.uniform(-0.15, 1.15, size=(n_sph, 3))
        radii = rng.uniform(0.3, 2.2, size=n_sph)
        ref = rdGeometry.UniformGrid3D(float(dims[0]), float(dims[1]), float(dims[2]), spacing, offSet=Point3D(*map(float, offset)))
        for c, r in zip(centers, radii, strict=True):
            ref.SetSphereOccupancy(Point3D(*map(float, c)), float(r), step, max_layers)
        num = (ref.GetNumX(), ref.GetNumY(), ref.GetNumZ())
        assert num == sp.grid_shape(dims, spacing)
        got = sp.encode_shape(num, offset, spacing, centers, radii, step, max_layers)
        assert np.array_equal(got, grid_values(ref))


def test_atom_order_does_not_matter_for_the_grid(molecules, statics):
    rng = np.random.default_rng(8)
    s = statics["fad_fragment"]
    xyz = np.asarray(molecules["fad_fragment"].GetConformer().GetPositions())
    g1, _, geom = sp.encode_grids(xyz, s.atomic_num, xyz, s.atomic_num, rvdw1=s.rdkit_rvdw, rvdw2=s.rdkit_rvdw)
    centers = sp.transform_points(geom.rot, geom.trans, xyz)
    radii = 0.8 * s.rdkit_rvdw
    perm = rng.permutation(len(xyz))
    assert np.array_equal(sp.encode_shape(geom.num, geom.offset, geom.spacing, centers[perm], radii[perm]), g1)
    one_at_a_time = np.zeros(geom.shape, dtype=np.uint8)
    for i in perm:
        np.maximum(one_at_a_time, sp.encode_shape(geom.num, geom.offset, geom.spacing, centers[i : i + 1], radii[i : i + 1]), out=one_at_a_time)
    assert np.array_equal(one_at_a_time, g1)


@pytest.mark.parametrize("ignore_hs", [True, False])
def test_explicit_hydrogens(molecules, ignore_hs):
    rng = np.random.default_rng(9)
    names = list(molecules)
    for i in range(20):
        a, b = names[i % len(names)], names[(i * 3 + 2) % len(names)]
        ma, mb = Chem.AddHs(molecules[a], addCoords=True), Chem.AddHs(molecules[b], addCoords=True)
        sa, sb = mol_static(ma), mol_static(mb)
        xa = random_rigid_pose(np.asarray(ma.GetConformer().GetPositions()), rng)
        xb = place(mb, rng, xa.mean(0), (0.5, 2.0)[i % 2])
        ref = rdShapeHelpers.ShapeProtrudeDist(with_coords(ma, xa), with_coords(mb, xb), ignoreHs=ignore_hs, allowReordering=False)
        assert port_value(xa, sa, xb, sb, ignore_hs=ignore_hs) == ref


def test_rdkit_molecule_overload_ignores_grid_spacing(molecules, statics):
    """``MolShapes::protrudeDistance(ROMol, ...)`` assigns ``gridSpacing = 0.5``; the port's default is that value."""
    a, b = "aspirin", "caffeine"
    xa = np.asarray(molecules[a].GetConformer().GetPositions())
    xb = place(molecules[b], np.random.default_rng(10), xa.mean(0), 1.0)
    m1, m2 = molecules[a], with_coords(molecules[b], xb)
    got = port_value(xa, statics[a], xb, statics[b])
    assert got == rdShapeHelpers.ShapeProtrudeDist(m1, m2, gridSpacing=0.3, allowReordering=False)
    assert got == rdShapeHelpers.ShapeProtrudeDist(m1, m2, gridSpacing=0.5, allowReordering=False)


def test_torch_inputs_give_the_same_result(molecules, statics):
    torch = pytest.importorskip("torch")
    a, b = "lidocaine", "indole_acid"
    xa = np.asarray(molecules[a].GetConformer().GetPositions())
    xb = place(molecules[b], np.random.default_rng(12), xa.mean(0), 1.0)
    sa, sb = statics[a], statics[b]
    ref = port_value(xa, sa, xb, sb)
    got = sp.shape_protrude_dist(
        torch.as_tensor(xa), torch.as_tensor(sa.atomic_num), torch.as_tensor(xb), torch.as_tensor(sb.atomic_num),
        rvdw1=torch.as_tensor(sa.rdkit_rvdw), rvdw2=torch.as_tensor(sb.rdkit_rvdw),
    )
    assert got == ref

"""``pubchem_shape`` against ``rdShapeAlign``: the port must give RDKit's numbers, not approximate them.

The canonical frame of ``PrepareConformer`` comes from :mod:`canonical_frame` when that port exists and
from ``rdMolTransforms.ComputeCanonicalTransform`` otherwise (both are RDKit's transform to the bit, or
the alignment cases below would not agree).
"""

from __future__ import annotations

import time

import numpy as np
import pytest

rdkit = pytest.importorskip("rdkit")
from rdkit import Chem  # noqa: E402
from rdkit.Chem import AllChem, rdMolTransforms, rdShapeAlign  # noqa: E402

from tests.rdkit_exact.molecules import SMILES, all_molecules, embed, random_rigid_pose, with_coords  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact import oracle  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact import pubchem_shape as ps  # noqa: E402
from tps_cofolding.physics.cv.rdkit_exact.mol_prep import mol_static  # noqa: E402

try:
    from tps_cofolding.physics.cv.rdkit_exact import canonical_frame  # noqa: F401

    HAVE_CANONICAL_PORT = True
except ImportError:
    HAVE_CANONICAL_PORT = False

N_RANDOM_CASES = 200
TANIMOTO_TOL = 1e-9  # spec: <= 1e-6; the port is bitwise exact on the test set
COORD_TOL = 1e-6  # spec: <= 1e-4 Å


def rdkit_canonical(mol) -> tuple[np.ndarray, np.ndarray]:
    """``(rot, trans)`` of ``MolTransforms::computeCanonicalTransform`` with PrepareConformer's defaults."""
    m = np.asarray(rdMolTransforms.ComputeCanonicalTransform(mol.GetConformer()), dtype=np.float64)
    return m[:3, :3].copy(), m[:3, 3].copy()


def canonical_arg(mol):
    """What to pass as ``canonical=``: nothing once the canonical-frame port exists."""
    return None if HAVE_CANONICAL_PORT else rdkit_canonical(mol)


def xyz(mol) -> np.ndarray:
    return np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)


def rdkit_shape_fields(shape) -> dict:
    return {
        "coord": np.asarray(list(shape.coord), dtype=np.float32).reshape(-1, 3),
        "alpha": np.asarray(list(shape.alpha_vector), dtype=np.float64),
        "atom_type": np.asarray(list(shape.atom_type_vector), dtype=np.int64),
        "volume_atom_index": np.asarray(list(shape.volumeAtomIndexVector), dtype=np.int64),
        "shift": np.asarray(list(shape.shift), dtype=np.float64),
        "inertial_rot": np.asarray(list(shape.inertialRot), dtype=np.float64).reshape(3, 3),
        "sov": float(shape.sov),
        "sof": float(shape.sof),
    }


def assert_same_shape(mine: ps.ShapeInput, theirs) -> None:
    f = rdkit_shape_fields(theirs)
    assert mine.coord.dtype == np.float32
    assert np.array_equal(mine.coord, f["coord"]), "float32 coordinates differ"
    assert np.array_equal(mine.alpha, f["alpha"])
    assert np.array_equal(mine.atom_type, f["atom_type"])
    assert np.array_equal(mine.volume_atom_index, f["volume_atom_index"])
    assert np.allclose(mine.shift, f["shift"], rtol=0, atol=1e-13)
    assert np.allclose(mine.inertial_rot, f["inertial_rot"], rtol=0, atol=1e-13)
    assert mine.sov == f["sov"]
    assert mine.sof == f["sof"]
    for t, idx in mine.color_type_to_index.items():
        assert np.array_equal(idx, np.nonzero(f["atom_type"] == t)[0])


@pytest.fixture(scope="module")
def molecules():
    mols = all_molecules()
    return mols, {k: mol_static(m) for k, m in mols.items()}


# ----------------------------------------------------------------------------------------------
# PrepareConformer
# ----------------------------------------------------------------------------------------------


def test_prepare_conformer_fields_match_rdkit(molecules):
    mols, statics = molecules
    for name, mol in mols.items():
        theirs = rdShapeAlign.PrepareConformer(mol)
        mine = ps.prepare_conformer(xyz(mol), statics[name], canonical=canonical_arg(mol))
        assert_same_shape(mine, theirs)
        assert mine.atom_type.tolist().count(0) == mol.GetNumHeavyAtoms()
        assert len(mine.atom_type) == mol.GetNumHeavyAtoms() + len(statics[name].pubchem_features)


def test_prepare_conformer_unnormalized_and_no_colors(molecules):
    mols, statics = molecules
    rng = np.random.default_rng(3)
    for name, mol in mols.items():
        posed = with_coords(mol, random_rigid_pose(xyz(mol), rng))
        opts = rdShapeAlign.ShapeInputOptions()
        opts.normalize = False
        theirs = rdShapeAlign.PrepareConformer(posed, -1, opts)
        mine = ps.prepare_conformer(xyz(posed), statics[name], normalize=False)
        assert_same_shape(mine, theirs)
        assert np.array_equal(mine.shift, np.zeros(3)) and np.array_equal(mine.inertial_rot, np.eye(3))
        opts = rdShapeAlign.ShapeInputOptions()
        opts.useColors = False
        theirs = rdShapeAlign.PrepareConformer(posed, -1, opts)
        mine = ps.prepare_conformer(xyz(posed), statics[name], use_colors=False, canonical=canonical_arg(posed))
        assert_same_shape(mine, theirs)
        assert mine.sof == 0.0 and mine.color_type_to_index == {}


def test_prepare_conformer_skips_hydrogens():
    """Explicit hydrogens are left out of the shape (Z <= 1) and of the canonical frame."""
    mol = Chem.AddHs(Chem.MolFromSmiles(SMILES["lidocaine"]))
    params = AllChem.ETKDGv3()
    params.randomSeed = 5
    assert AllChem.EmbedMolecule(mol, params) >= 0
    static = mol_static(mol)
    theirs = rdShapeAlign.PrepareConformer(mol)
    mine = ps.prepare_conformer(xyz(mol), static, canonical=canonical_arg(mol))
    assert_same_shape(mine, theirs)
    assert mine.atom_type.tolist().count(0) == mol.GetNumHeavyAtoms()
    probe = Chem.Mol(mol)
    ref = embed(SMILES["propranolol_like"], seed=9)
    st, ct = oracle.shape_align(ref, probe, 100, 100)
    moved, st2, ct2 = ps.align_mol(
        xyz(ref), mol_static(ref), xyz(mol), static, max_preiters=100, max_postiters=100,
        ref_canonical=canonical_arg(ref), fit_canonical=canonical_arg(mol),
    )
    assert abs(st - st2) <= TANIMOTO_TOL and abs(ct - ct2) <= TANIMOTO_TOL
    assert np.abs(moved - xyz(probe)).max() <= COORD_TOL


@pytest.mark.skipif(not HAVE_CANONICAL_PORT, reason="canonical_frame port not present")
def test_canonical_frame_port_gives_rdkit_shape(molecules):
    """With the canonical-frame port the ShapeInput is still RDKit's to the bit."""
    mols, statics = molecules
    rng = np.random.default_rng(4)
    for name, mol in mols.items():
        posed = with_coords(mol, random_rigid_pose(xyz(mol), rng))
        a = ps.prepare_conformer(xyz(posed), statics[name])
        b = ps.prepare_conformer(xyz(posed), statics[name], canonical=rdkit_canonical(posed))
        assert np.array_equal(a.coord, b.coord) and a.sov == b.sov and a.sof == b.sof
        assert np.allclose(a.shift, b.shift, rtol=0, atol=1e-13) and np.allclose(a.inertial_rot, b.inertial_rot, rtol=0, atol=1e-13)
        assert_same_shape(a, rdShapeAlign.PrepareConformer(posed))


# ----------------------------------------------------------------------------------------------
# ScoreShape
# ----------------------------------------------------------------------------------------------


def test_score_shape_matches_score_mol(molecules):
    mols, statics = molecules
    rng = np.random.default_rng(11)
    names = list(mols)
    for _ in range(40):
        a, b = rng.choice(names, 2)
        ma = with_coords(mols[a], random_rigid_pose(xyz(mols[a]), rng, shift=1.0))
        mb = with_coords(mols[b], random_rigid_pose(xyz(mols[b]), rng, shift=1.0))
        opts = rdShapeAlign.ShapeInputOptions()
        st, ct = rdShapeAlign.ScoreMol(ma, mb, opts, opts)
        s1 = ps.prepare_conformer(xyz(ma), statics[a], normalize=False)
        s2 = ps.prepare_conformer(xyz(mb), statics[b], normalize=False)
        st2, ct2 = ps.score_shape(s1, s2, True)
        assert st == pytest.approx(st2, abs=TANIMOTO_TOL) and ct == pytest.approx(ct2, abs=TANIMOTO_TOL)
        assert ps.score_shape(s1, s2, False) == (st2, 0.0)
        # the same point set scored against itself is a perfect match
        assert ps.score_shape(s1, s1, True) == pytest.approx((1.0, 1.0), abs=1e-12)


# ----------------------------------------------------------------------------------------------
# AlignMol: random (pair, pose, conformer) cases, both iteration settings
# ----------------------------------------------------------------------------------------------


def random_cases(n: int, seed: int = 2026):
    """``n`` (ref mol, probe mol) pairs: random molecules, independent random rigid poses, fresh conformers."""
    rng = np.random.default_rng(seed)
    names = list(SMILES)
    statics: dict[str, object] = {}
    for k in range(n):
        a, b = (rng.choice(names, 2, replace=False) if rng.random() < 0.8 else (rng.choice(names),) * 2)
        ma = embed(SMILES[a], seed=int(rng.integers(1, 10_000)), name=a)
        mb = embed(SMILES[b], seed=int(rng.integers(1, 10_000)), name=b)
        for key, m in ((a, ma), (b, mb)):
            statics.setdefault(key, mol_static(m))
        ma = with_coords(ma, random_rigid_pose(xyz(ma), rng, shift=3.0))
        mb = with_coords(mb, random_rigid_pose(xyz(mb), rng, shift=3.0))
        yield k, a, b, ma, mb, statics[a], statics[b]


@pytest.mark.parametrize("iters", [(100, 100), (10, 30)])
def test_align_mol_matches_rdkit(iters):
    pre, post = iters
    worst_st = worst_ct = worst_xyz = 0.0
    timings = []
    n_exact = 0
    for k, a, b, ma, mb, sa, sb in random_cases(N_RANDOM_CASES):
        probe = Chem.Mol(mb)
        st, ct = oracle.shape_align(ma, probe, pre, post)
        t0 = time.perf_counter()
        moved, st2, ct2 = ps.align_mol(
            xyz(ma), sa, xyz(mb), sb, max_preiters=pre, max_postiters=post,
            ref_canonical=canonical_arg(ma), fit_canonical=canonical_arg(mb),
        )
        timings.append(time.perf_counter() - t0)
        d_st, d_ct, d_xyz = abs(st - st2), abs(ct - ct2), float(np.abs(moved - xyz(probe)).max())
        n_exact += d_st == 0.0 and d_ct == 0.0 and d_xyz == 0.0
        worst_st, worst_ct, worst_xyz = max(worst_st, d_st), max(worst_ct, d_ct), max(worst_xyz, d_xyz)
        assert d_st <= TANIMOTO_TOL and d_ct <= TANIMOTO_TOL, f"case {k} {a}/{b}: Tanimoto {st, ct} vs {st2, ct2}"
        assert d_xyz <= COORD_TOL, f"case {k} {a}/{b}: moved coordinates differ by {d_xyz:.3e} Å"
        assert moved.shape == xyz(mb).shape and moved.dtype == np.float64
    print(
        f"\n[pubchem_shape {pre}/{post}] {N_RANDOM_CASES} cases, {n_exact} bitwise exact; "
        f"max |dST|={worst_st:.1e} max |dCT|={worst_ct:.1e} max |dxyz|={worst_xyz:.1e} Å; "
        f"port {np.mean(timings) * 1e3:.1f} ms/pair (median {np.median(timings) * 1e3:.1f})"
    )


def test_align_mol_no_colors_and_opt_param(molecules):
    """``useColors=False`` (colour Tanimoto 0) and a shape/colour-weighted objective."""
    mols, statics = molecules
    rng = np.random.default_rng(21)
    names = list(mols)
    for _ in range(10):
        a, b = rng.choice(names, 2, replace=False)
        ma = with_coords(mols[a], random_rigid_pose(xyz(mols[a]), rng))
        mb = with_coords(mols[b], random_rigid_pose(xyz(mols[b]), rng))
        for use_colors, opt_param in ((False, 1.0), (True, 0.5), (True, 0.0)):
            probe = Chem.Mol(mb)
            st, ct = rdShapeAlign.AlignMol(ma, probe, useColors=use_colors, opt_param=opt_param, max_preiters=20, max_postiters=20)
            moved, st2, ct2 = ps.align_mol(
                xyz(ma), statics[a], xyz(mb), statics[b], use_colors=use_colors, opt_param=opt_param,
                max_preiters=20, max_postiters=20, ref_canonical=canonical_arg(ma), fit_canonical=canonical_arg(mb),
            )
            assert abs(st - st2) <= TANIMOTO_TOL and abs(ct - ct2) <= TANIMOTO_TOL
            assert np.abs(moved - xyz(probe)).max() <= COORD_TOL
            if not use_colors:
                assert ct2 == 0.0


def test_align_shape_matches_align_shapes(molecules):
    """``AlignShape`` level: the float32 matrix and the overlaid fit coordinates."""
    mols, statics = molecules
    rng = np.random.default_rng(31)
    names = list(mols)
    for _ in range(10):
        a, b = rng.choice(names, 2, replace=False)
        ma = with_coords(mols[a], random_rigid_pose(xyz(mols[a]), rng))
        mb = with_coords(mols[b], random_rigid_pose(xyz(mols[b]), rng))
        rs, fs = rdShapeAlign.PrepareConformer(ma), rdShapeAlign.PrepareConformer(mb)
        st, ct, mat = rdShapeAlign.AlignShapes(rs, fs, 1.0, 10, 30)
        r2 = ps.prepare_conformer(xyz(ma), statics[a], canonical=canonical_arg(ma))
        f2 = ps.prepare_conformer(xyz(mb), statics[b], canonical=canonical_arg(mb))
        mat2, st2, ct2 = ps.align_shape(r2, f2)
        assert mat2.dtype == np.float32 and mat2.shape == (12,)
        assert abs(st - st2) <= TANIMOTO_TOL and abs(ct - ct2) <= TANIMOTO_TOL
        assert np.abs(np.asarray(list(mat), dtype=np.float32) - mat2).max() <= 1e-7
        assert np.abs(np.asarray(list(fs.coord), dtype=np.float32).reshape(-1, 3) - f2.coord).max() <= 1e-5


def test_identical_molecules_align_perfectly(molecules):
    mols, statics = molecules
    mol = mols["caffeine"]
    rng = np.random.default_rng(41)
    probe_xyz = random_rigid_pose(xyz(mol), rng)
    moved, st, ct = ps.align_mol(xyz(mol), statics["caffeine"], probe_xyz, statics["caffeine"], max_preiters=100, max_postiters=100, ref_canonical=canonical_arg(mol), fit_canonical=canonical_arg(with_coords(mol, probe_xyz)))
    assert st == pytest.approx(1.0, abs=1e-6) and ct == pytest.approx(1.0, abs=1e-6)
    assert np.abs(moved - xyz(mol)).max() < 1e-3

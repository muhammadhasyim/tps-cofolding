"""``o3a_crippen`` against ``rdMolAlign.GetCrippenO3A(...).Align()`` and the pieces it is built from.

200 (probe, reference) cases -- different molecules, two conformers of one molecule, identical
copies, the cofactor-sized ``fad_fragment`` in many of them -- each with a random rigid probe pose,
at ``maxIters=100`` (the paper) and ``50`` (RDKit's default). The agreement expected is bitwise;
the tolerances asserted are the task's.
"""

from __future__ import annotations

import hashlib
import itertools
import math
import time

import numpy as np
import pytest

from tests.rdkit_exact.molecules import SMILES, all_molecules, conformers, embed, random_rigid_pose, with_coords
from tps_cofolding.physics.cv.rdkit_exact import oracle
from tps_cofolding.physics.cv.rdkit_exact.mol_prep import mol_static
from tps_cofolding.physics.cv.rdkit_exact.o3a_crippen import (
    O3_DUMMY_COST,
    _seq_sum,
    align_points,
    apply_transform,
    crippen_o3a,
    crippen_o3a_align,
    distance_matrix,
    jacobi_eigen,
    lap_cost_matrix,
    lap_min_cost_path,
    mol_histogram,
)

rdMolAlign = pytest.importorskip("rdkit.Chem.rdMolAlign")
from rdkit import Chem  # noqa: E402
from rdkit.Chem import rdMolDescriptors  # noqa: E402

NAMES = tuple(SMILES)
XYZ_TOL = 1e-6
RMSD_TOL = 1e-8
WEIGHT_TOL = 1e-8
SCORE_TOL = 1e-8

# ------------------------------------------------------------------------------------------------
# cases: (kind, probe name, probe conformer index (0 = the base conformer), reference name, seed)
# ------------------------------------------------------------------------------------------------


def _build_cases() -> list[tuple[str, str, int, str, int]]:
    rng = np.random.default_rng(2026_10_14)
    cases: list[tuple[str, str, int, str, int]] = []
    for n in NAMES:
        cases.append(("identical", n, 0, n, int(rng.integers(1 << 30))))
    for n in NAMES:
        for k in (1, 2):
            cases.append(("conformer", n, k, n, int(rng.integers(1 << 30))))
    pairs = [(a, b) for a, b in itertools.permutations(NAMES, 2)]
    fad = [p for p in pairs if "fad_fragment" in p]
    rest = [p for p in pairs if "fad_fragment" not in p]
    chosen = fad + [rest[i] for i in rng.choice(len(rest), 200 - len(cases) - len(fad), replace=False)]
    for a, b in chosen:
        cases.append(("pair", a, 0, b, int(rng.integers(1 << 30))))
    return cases


CASES = _build_cases()
assert len(CASES) == 200
_WORST: dict[str, float] = {"xyz": 0.0, "rmsd": 0.0, "weights": 0.0, "score": 0.0, "n": 0, "port_s": 0.0, "rdkit_s": 0.0, "port_s_100": 0.0, "n_100": 0}


@pytest.fixture(scope="module")
def library():
    """Base molecules, their extra conformers and static data (RDKit at build time only)."""
    mols = all_molecules()
    confs = {n: [mols[n]] + conformers(SMILES[n], 2) for n in NAMES}
    statics = {(n, k): mol_static(m) for n, ms in confs.items() for k, m in enumerate(ms)}
    return confs, statics


def _rd_case(library, case):
    """Probe (posed copy), reference molecule, their coordinates and statics for one case."""
    confs, statics = library
    _, pn, pk, rn, seed = case
    rng = np.random.default_rng(seed)
    base = confs[pn][pk]
    xyz = random_rigid_pose(np.asarray(base.GetConformer().GetPositions(), dtype=np.float64), rng)
    prb = with_coords(base, xyz)
    ref = confs[rn][0]
    ref_xyz = np.asarray(ref.GetConformer().GetPositions(), dtype=np.float64)
    return prb, ref, xyz, ref_xyz, statics[(pn, pk)], statics[(rn, 0)]


# ------------------------------------------------------------------------------------------------
# pieces
# ------------------------------------------------------------------------------------------------


def test_crippen_contribs_are_what_the_wrapper_computes(library):
    confs, statics = library
    for n in NAMES:
        mol = confs[n][0]
        pairs = rdMolDescriptors._CalcCrippenContribs(mol)
        st = statics[(n, 0)]
        assert np.array_equal(st.crippen_logp, np.asarray([p[0] for p in pairs]))
        assert np.array_equal(st.crippen_mr, np.asarray([p[1] for p in pairs]))
    # passing those contributions explicitly to GetCrippenO3A changes nothing
    rng = np.random.default_rng(3)
    for pn, rn in (("fad_fragment", "caffeine"), ("ibuprofen", "lidocaine"), ("aspirin", "aspirin")):
        base, ref = confs[pn][0], confs[rn][0]
        xyz = random_rigid_pose(np.asarray(base.GetConformer().GetPositions()), rng)
        a = rdMolAlign.GetCrippenO3A(with_coords(base, xyz), ref, maxIters=100)
        sp, sr = statics[(pn, 0)], statics[(rn, 0)]
        pc = [(float(l), float(m)) for l, m in zip(sp.crippen_logp, sp.crippen_mr, strict=True)]
        rc = [(float(l), float(m)) for l, m in zip(sr.crippen_logp, sr.crippen_mr, strict=True)]
        b = rdMolAlign.GetCrippenO3A(with_coords(base, xyz), ref, prbCrippenContribs=pc, refCrippenContribs=rc, maxIters=100)
        assert list(a.Matches()) == list(b.Matches())
        assert list(a.Weights()) == list(b.Weights())
        assert a.Score() == b.Score()


def test_distance_matrix_and_histogram_vs_rdkit(library):
    confs, statics = library
    rng = np.random.default_rng(5)
    for n in NAMES:
        mol = with_coords(confs[n][0], random_rigid_pose(np.asarray(confs[n][0].GetConformer().GetPositions()), rng))
        xyz = np.asarray(mol.GetConformer().GetPositions(), dtype=np.float64)
        rd = np.asarray(Chem.Get3DDistanceMatrix(mol), dtype=np.float64)
        assert np.array_equal(distance_matrix(xyz), rd)
        z = statics[(n, 0)].atomic_num
        expect = np.zeros((int((z > 1).sum()), 20), dtype=np.int64)
        y = 0
        for i in range(mol.GetNumAtoms()):
            if z[i] == 1:
                continue
            for j in range(mol.GetNumAtoms()):
                b = int(math.floor(rd[i, j]))
                if b < 20:
                    expect[y, b] += 1
            y += 1
        assert np.array_equal(mol_histogram(xyz, z), expect)


def test_seq_sum_is_left_to_right():
    rng = np.random.default_rng(1)
    for n in (1, 2, 3, 7, 8, 9, 31, 64, 200):
        a = rng.normal(size=n) * 10.0 ** rng.integers(-6, 6, size=n)
        s = 0.0
        for v in a.tolist():
            s += v
        assert float(_seq_sum(a)) == s
        m = rng.normal(size=(n, 3))
        acc = [0.0, 0.0, 0.0]
        for row in m.tolist():
            for k in range(3):
                acc[k] += row[k]
        assert _seq_sum(m).tolist() == acc


def test_lap_min_cost_path_vs_brute_force():
    """Optimal (and the unique optimum when there is one) whenever every cost is below ``O3_DUMMY_COST``.

    The C++ uses ``O3_DUMMY_COST`` as its "infinity" in the reduction transfer and the augmenting
    row reduction, so with dummy rows (molecules of different size) the assignment is a permutation
    but not always a minimum -- RDKit's behaviour, reproduced by the port (next test).
    """
    rng = np.random.default_rng(7)
    checked_unique = 0
    for trial in range(400):
        dim = int(rng.integers(1, 7))
        hi = int(rng.choice([3, 10, 1000]))
        cost = rng.integers(0, hi, size=(dim, dim)).astype(np.int64)
        dummy = trial % 5 == 0
        if dummy:
            cost[int(rng.integers(0, dim)) :, :] = O3_DUMMY_COST
        rowsol = lap_min_cost_path(cost)
        assert sorted(rowsol.tolist()) == list(range(dim))
        if dummy:
            continue
        best = None
        best_perms = []
        for perm in itertools.permutations(range(dim)):
            c = int(sum(cost[i, perm[i]] for i in range(dim)))
            if best is None or c < best:
                best, best_perms = c, [perm]
            elif c == best:
                best_perms.append(perm)
        assert int(sum(cost[i, rowsol[i]] for i in range(dim))) == best
        if len(best_perms) == 1:
            assert rowsol.tolist() == list(best_perms[0])
            checked_unique += 1
    assert checked_unique > 100


def _lap_reference_matrices(seed: int, n: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    out = []
    for trial in range(n):
        dim = int(rng.integers(1, 13))
        hi = int(rng.choice([3, 10, 1000, 200000]))
        cost = rng.integers(0, hi, size=(dim, dim)).astype(np.int64)
        kind = trial % 4
        if kind == 1:  # dummy rows (reference smaller than probe)
            cost[int(rng.integers(0, dim)) :, :] = O3_DUMMY_COST
        elif kind == 2:  # dummy columns (probe smaller than reference)
            cost[:, int(rng.integers(0, dim)) :] = O3_DUMMY_COST
        elif kind == 3:  # entries at/above the dummy cost, as large Crippen/histogram costs can be
            mask = rng.random(size=(dim, dim)) < 0.2
            cost[mask] = O3_DUMMY_COST + rng.integers(0, 60000, size=int(mask.sum()))
        out.append(cost)
    return out


# sha256 of the newline-joined, space-separated rowSol vectors that RDKit's own ``LAP::computeMinCostPath``
# (lines 682-923 of O3AAlignMolecules.cpp at Release_2026_03_5, compiled verbatim into a stand-alone
# harness with a std::vector cost matrix) returns for ``_lap_reference_matrices(2026, 3000)``.
_LAP_REFERENCE_SHA256 = "117d48dbaff2dc3fabb8acb91d3f4f9a61a559ffde16a49ba16e1cf8e647e3aa"


def test_lap_min_cost_path_matches_rdkits_lap_on_ties_and_dummies():
    lines = [" ".join(str(int(x)) for x in lap_min_cost_path(m)) for m in _lap_reference_matrices(2026, 3000)]
    assert hashlib.sha256("\n".join(lines).encode()).hexdigest() == _LAP_REFERENCE_SHA256


def test_lap_cost_matrix_values(library):
    """Cost = lround((coeff * 10 * |dlogP| + hSum) * 1e3) with the histogram term accumulated bin by bin."""
    confs, statics = library
    rng = np.random.default_rng(9)
    for pn, rn in (("aspirin", "fad_fragment"), ("fad_fragment", "biotin_like"), ("caffeine", "caffeine")):
        pm, rm = confs[pn][0], confs[rn][0]
        pxyz = random_rigid_pose(np.asarray(pm.GetConformer().GetPositions()), rng)
        rxyz = np.asarray(rm.GetConformer().GetPositions())
        sp, sr = statics[(pn, 0)], statics[(rn, 0)]
        ph, rh = mol_histogram(pxyz, sp.atomic_num), mol_histogram(rxyz, sr.atomic_num)
        plogp, rlogp = sp.crippen_logp[sp.heavy], sr.crippen_logp[sr.heavy]
        for coeff in (0, 3, 5):
            cost = lap_cost_matrix(rh, rlogp, ph, plogp, coeff)
            dim = max(len(rlogp), len(plogp))
            assert cost.shape == (dim, dim)
            for y in range(len(rlogp)):
                for x in range(len(plogp)):
                    h = 0.0
                    for k in range(20):
                        r, p = int(rh[y, k]), int(ph[x, k])
                        if r == 0 and p == 0:
                            continue
                        h += float(r - p) * float(r - p) / float(r + p)
                    v = (float(coeff) * 10.0 * abs(rlogp[y] - plogp[x]) + h) * 1.0e3
                    expect = int(math.floor(v + 0.5)) if v - math.floor(v) != 0.5 else int(math.floor(v)) + 1
                    assert int(cost[y, x]) == expect
            assert (cost[len(rlogp) :, :] == O3_DUMMY_COST).all()
            assert (cost[:, len(plogp) :] == O3_DUMMY_COST).all()


def test_jacobi_eigen_diagonalises():
    """Ascending eigenpairs of a symmetric 4x4 to the solver's own stopping tolerance (off/diag <= 1e-6)."""
    rng = np.random.default_rng(11)
    for _ in range(50):
        a = rng.normal(size=(4, 4)) * 10.0
        a = a + a.T
        vals, vecs = jacobi_eigen(a.tolist(), 100)
        v = np.asarray(vecs)
        assert vals == sorted(vals)
        assert np.abs(a @ v - v @ np.diag(vals)).max() <= 1e-5 * np.abs(a).sum()
        assert np.allclose(v.T @ v, np.eye(4), atol=1e-10)
        assert np.allclose(np.sort(np.linalg.eigvalsh(a)), vals, rtol=1e-5, atol=1e-6)


def test_align_points_vs_rdkit(library):
    confs, statics = library
    rng = np.random.default_rng(13)
    worst = 0.0
    for trial in range(60):
        pn, rn = rng.choice(NAMES, 2)
        pm, rm = confs[pn][0], confs[rn][0]
        n = int(rng.integers(3, min(pm.GetNumAtoms(), rm.GetNumAtoms()) + 1))
        p_idx = rng.choice(pm.GetNumAtoms(), n, replace=False)
        r_idx = rng.choice(rm.GetNumAtoms(), n, replace=False)
        pxyz = random_rigid_pose(np.asarray(pm.GetConformer().GetPositions()), rng)
        prb = with_coords(pm, pxyz)
        rxyz = np.asarray(rm.GetConformer().GetPositions(), dtype=np.float64)
        atom_map = [(int(a), int(b)) for a, b in zip(p_idx, r_idx, strict=True)]
        weights = None if trial % 3 == 0 else (0.5 + rng.random(n) * 5.0)
        reflect = trial % 7 == 6
        max_iters = int(rng.choice([1, 3, 50, 100]))
        kw = {"atomMap": atom_map, "reflect": reflect, "maxIters": max_iters}
        if weights is not None:
            kw["weights"] = weights.tolist()
        rd_rmsd, rd_mat = rdMolAlign.GetAlignmentTransform(prb, rm, **kw)
        rd_mat = np.asarray(rd_mat)
        rot, trans, ssr = align_points(rxyz[r_idx], pxyz[p_idx], weights, reflect, max_iters)
        assert np.array_equal(rot, rd_mat[:3, :3])
        assert np.array_equal(trans, rd_mat[:3, 3])
        assert math.sqrt(ssr / n) == rd_rmsd
        moved_rd = rdMolAlign.AlignMol(prb, rm, **kw)
        assert moved_rd == rd_rmsd
        d = np.abs(apply_transform(pxyz, rot, trans) - np.asarray(prb.GetConformer().GetPositions())).max()
        worst = max(worst, float(d))
        assert d == 0.0
    assert worst == 0.0


# ------------------------------------------------------------------------------------------------
# the whole thing
# ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("max_iters", [100, 50])
@pytest.mark.parametrize("case", CASES, ids=[f"{c[0]}-{c[1]}{c[2] or ''}-{c[3]}" for c in CASES])
def test_crippen_o3a_matches_rdkit(library, case, max_iters):
    prb, ref, xyz, ref_xyz, sp, sr = _rd_case(library, case)
    t0 = time.perf_counter()
    o3a = rdMolAlign.GetCrippenO3A(prb, ref, maxIters=max_iters)
    rd_rmsd = float(o3a.Align())
    t1 = time.perf_counter()
    rd_xyz = np.asarray(prb.GetConformer().GetPositions(), dtype=np.float64)
    rd_matches = [tuple(int(x) for x in m) for m in o3a.Matches()]
    rd_weights = np.asarray(list(o3a.Weights()), dtype=np.float64)
    rd_score = float(o3a.Score())
    t2 = time.perf_counter()
    res = crippen_o3a(xyz, sp, ref_xyz, sr, max_iters=max_iters)
    t3 = time.perf_counter()
    moved = apply_transform(xyz, *res.transform)
    assert res.matches == rd_matches
    assert len(res.matches) >= 3
    d_xyz = float(np.abs(moved - rd_xyz).max())
    d_rmsd = abs(res.rmsd - rd_rmsd)
    d_w = float(np.abs(res.weights - rd_weights).max())
    d_s = abs(res.score - rd_score)
    _WORST["xyz"] = max(_WORST["xyz"], d_xyz)
    _WORST["rmsd"] = max(_WORST["rmsd"], d_rmsd)
    _WORST["weights"] = max(_WORST["weights"], d_w)
    _WORST["score"] = max(_WORST["score"], d_s)
    _WORST["n"] += 1
    _WORST["port_s"] += t3 - t2
    _WORST["rdkit_s"] += t1 - t0
    if max_iters == 100:
        _WORST["port_s_100"] += t3 - t2
        _WORST["n_100"] += 1
    assert d_xyz <= XYZ_TOL
    assert d_rmsd <= RMSD_TOL
    assert d_w <= WEIGHT_TOL
    assert d_s <= SCORE_TOL


@pytest.mark.parametrize("case", [CASES[0], CASES[20], CASES[60], CASES[150]], ids=lambda c: f"{c[0]}-{c[1]}-{c[3]}")
def test_crippen_o3a_align_is_the_paper_call(library, case):
    """``crippen_o3a_align`` == the oracle's ``align_molecules_crippen`` (moves the probe, returns the RMSD)."""
    prb, ref, xyz, ref_xyz, sp, sr = _rd_case(library, case)
    rd_rmsd = oracle.crippen_o3a_align(reference=ref, mobile=prb, iterations=100)
    moved, rmsd = crippen_o3a_align(xyz, sp, ref_xyz, sr, max_iters=100)
    assert np.abs(moved - np.asarray(prb.GetConformer().GetPositions())).max() <= XYZ_TOL
    assert abs(rmsd - rd_rmsd) <= RMSD_TOL


def test_reflect_is_honoured(library):
    prb, ref, xyz, ref_xyz, sp, sr = _rd_case(library, CASES[40])
    o3a = rdMolAlign.GetCrippenO3A(prb, ref, reflect=True, maxIters=100)
    rd_rmsd = float(o3a.Align())
    res = crippen_o3a(xyz, sp, ref_xyz, sr, max_iters=100, reflect=True)
    assert res.matches == [tuple(int(x) for x in m) for m in o3a.Matches()]
    assert np.abs(apply_transform(xyz, *res.transform) - np.asarray(prb.GetConformer().GetPositions())).max() <= XYZ_TOL
    assert abs(res.rmsd - rd_rmsd) <= RMSD_TOL
    assert np.linalg.det(res.transform[0]) < 0


def test_fewer_than_three_heavy_atoms_gives_no_matches():
    """``Align()`` then leaves the probe where it is and returns the heavy-atom centroid distance."""
    rng = np.random.default_rng(17)
    for ps, rs in (("CO", "CC"), ("CC", "CC(=O)O"), ("CCO", "CC")):
        pm, rm = embed(ps), embed(rs)
        xyz = random_rigid_pose(np.asarray(pm.GetConformer().GetPositions(), dtype=np.float64), rng)
        prb = with_coords(pm, xyz)
        o3a = rdMolAlign.GetCrippenO3A(prb, rm, maxIters=100)
        rd_rmsd = float(o3a.Align())
        res = crippen_o3a(xyz, mol_static(pm), np.asarray(rm.GetConformer().GetPositions(), dtype=np.float64), mol_static(rm), max_iters=100)
        assert list(o3a.Matches()) == [] and res.matches == []
        assert res.score == o3a.Score() == 0.0
        assert abs(res.rmsd - rd_rmsd) <= RMSD_TOL
        assert np.array_equal(apply_transform(xyz, *res.transform), np.asarray(prb.GetConformer().GetPositions()))


def test_zz_report_worst_deviations():
    """Runs last: the largest deviations and the mean cost seen over the parametrised cases."""
    n = max(_WORST["n"], 1)
    n100 = max(_WORST["n_100"], 1)
    print(
        f"\nO3A port vs RDKit over {_WORST['n']} cases: max |dxyz| = {_WORST['xyz']:.3e} A, max |drmsd| = {_WORST['rmsd']:.3e}, "
        f"max |dweights| = {_WORST['weights']:.3e}, max |dscore| = {_WORST['score']:.3e}; "
        f"port {1e3 * _WORST['port_s'] / n:.1f} ms/pair ({1e3 * _WORST['port_s_100'] / n100:.1f} ms/pair at maxIters=100), "
        f"RDKit {1e3 * _WORST['rdkit_s'] / n:.1f} ms/pair"
    )
    assert _WORST["xyz"] <= XYZ_TOL

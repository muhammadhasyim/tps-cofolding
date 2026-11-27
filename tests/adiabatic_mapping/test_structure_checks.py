"""Checks on a dragged structure, and the comparison of dragged with model structures."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.adiabatic_mapping import discrepancy as D
from tps_cofolding.adiabatic_mapping.structure_checks import Geometry, bonded, chirality_volumes, kabsch_rmsd

ALA = np.array([[-0.525, 1.363, 0.0], [0.0, 0.0, 0.0], [1.526, 0.0, 0.0], [2.153, 1.062, 0.0], [-0.529, -0.774, -1.205]])
NAMES = ("N", "CA", "C", "O", "CB")


def dipeptide():
    """Two alanines joined by a peptide bond: the second is a copy of the first, placed so that its N sits 1.33 Å
    from the C of the first, on the side away from CA and O. Heavy atoms."""
    away = (ALA[2] - ALA[1]) / np.linalg.norm(ALA[2] - ALA[1]) + (ALA[2] - ALA[3]) / np.linalg.norm(ALA[2] - ALA[3])
    second = ALA + (ALA[2] + 1.33 * away / np.linalg.norm(away) - ALA[0])
    atoms = [(r, "ALA", n, n[0]) for r in (1, 2) for n in NAMES]
    return atoms, np.vstack([ALA, second])


def chain(n: int):
    """n alanines on a screw axis (100 degrees and 1.5 Å per residue): a compact chain for superpositions."""
    a = np.radians(100.0)
    turn = np.array([[np.cos(a), -np.sin(a), 0.0], [np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]])
    x, rot = [], np.eye(3)
    for k in range(n):
        x.append((ALA + [2.3, 0.0, 0.0]) @ rot.T + [0.0, 0.0, 1.5 * k])
        rot = turn @ rot
    return [(r + 1, "ALA", nm, nm[0]) for r in range(n) for nm in NAMES], np.vstack(x)


def rotation(seed: int) -> np.ndarray:
    q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(3, 3)))
    return q * np.sign(np.linalg.det(q))


def test_rmsd_ignores_rotation_and_translation_but_not_reflection():
    _, x = dipeptide()
    assert kabsch_rmsd(x @ rotation(1).T + [3.0, -2.0, 1.0], x) == pytest.approx(0.0, abs=1e-6)
    assert kabsch_rmsd(x * [1.0, 1.0, -1.0], x) > 0.3


def test_bonds_within_residues_and_the_peptide_bond():
    atoms, x = dipeptide()
    b = bonded(atoms, x)
    pairs = {(atoms[i][0], atoms[i][2], atoms[j][0], atoms[j][2]) for i, j in zip(*np.nonzero(np.triu(b)))}
    assert (1, "N", 1, "CA") in pairs and (1, "CA", 1, "CB") in pairs and (1, "C", 1, "O") in pairs
    assert (1, "C", 2, "N") in pairs  # the peptide bond
    assert not any(p[0] != p[2] and (p[1], p[3]) != ("C", "N") for p in pairs)  # no other bond between residues


def test_chirality_volume_changes_sign_on_reflection():
    atoms, x = dipeptide()
    v = chirality_volumes(atoms, x)
    assert v.shape == (2,) and (v > 0).all()
    assert (chirality_volumes(atoms, x * [1.0, 1.0, -1.0]) < 0).all()


def test_geometry_record_of_a_structure():
    atoms, x = dipeptide()

    def cv(xh):
        return np.array([np.linalg.norm(xh[0] - xh[9])]), np.zeros((1, len(xh), 3))

    far = x.copy()
    far[5:] += [4.0, 0.0, 0.0]
    geo = Geometry(atoms, x, [("near", cv(x)[0], x), ("far", cv(far)[0], far)], cv)
    same = geo(x @ rotation(2).T)
    assert same["chir_flips"] == 0.0 and same["bond_dev"] == pytest.approx(0.0, abs=1e-9)
    assert same["rmsd_start"] == pytest.approx(0.0, abs=1e-6) and same["model_ref"] == 0.0
    moved = x.copy()
    moved[4] = 2.0 * x[1] - x[4] + [0.0, 0.0, 0.0]  # CB of residue 1 through its C-alpha: an inverted centre
    rec = geo(moved)
    assert rec["chir_flips"] == 1.0
    stretched = x.copy()
    stretched[3] += 0.3 * (x[3] - x[2]) / np.linalg.norm(x[3] - x[2])
    assert geo(stretched)["bond_dev"] == pytest.approx(0.3, abs=1e-9)
    assert geo(far)["model_ref"] == 1.0 and geo(far)["rmsd_model"] == pytest.approx(0.0, abs=1e-6)
    assert geo(x)["min_contact"] == pytest.approx(min(np.linalg.norm(x[i] - x[j]) for i in range(10) for j in range(i)
                                                      if not bonded(atoms, x)[i, j] and not (bonded(atoms, x)[i] & bonded(atoms, x)[j]).any()))


def test_median_rmsd_over_pairs():
    _, x = dipeptide()
    fit = np.arange(10)
    copies = np.stack([x @ rotation(k).T + k for k in range(4)])
    assert D.median_rmsd(copies, copies[:2], fit, fit) == pytest.approx(0.0, abs=1e-6)
    assert np.isnan(D.median_rmsd(copies[:1], copies[:1], fit, fit, same=True))  # no pair
    shifted = copies.copy()
    shifted[:, 4] += [0.0, 0.0, 1.0]  # one atom moved by 1 Å, measured after fitting on the other nine
    others = np.array([0, 1, 2, 3, 5, 6, 7, 8, 9])
    assert D.median_rmsd(shifted, copies, others, np.array([4])) == pytest.approx(1.0, abs=1e-6)
    np.testing.assert_allclose(D.to_frame(copies, x, fit), np.repeat(x[None], 4, axis=0), atol=1e-6)


def test_default_bin_widths():
    path = np.array([[0.0, 0.0], [8.0, 1.0]])
    np.testing.assert_allclose(D.default_bin_widths(path), [0.2, 0.05])  # 8 / 40, and at least (8 / 4) / 40


def test_dragged_structures_against_a_model_that_moves_one_residue():
    """A pool of model structures in two states that differ by the position of the last residue; dragged
    structures that follow the same motion show no excess over the model's own spread and progress from 0 to 1."""
    atoms, x = chain(24)
    rng = np.random.default_rng(0)
    shift = np.zeros_like(x)
    shift[115:] = [3.0, 0.0, 0.0]
    path = np.stack([np.linspace(0.0, 1.0, 5), np.zeros(5)], axis=1)
    pool, pool_cv = [], []
    for t in path[:, 0]:
        for _ in range(6):
            pool.append(x + t * shift + rng.normal(0.0, 0.02, x.shape))
            pool_cv.append([t, 0.0])
    pool, pool_cv = np.array(pool), np.array(pool_cv)
    drag = np.stack([[x + t * shift + rng.normal(0.0, 0.02, x.shape) for t in path[:, 0]] for _ in range(3)])
    res = D.compare(atoms, path, x, [], drag, pool, pool_cv, np.array([0.1, 0.1]), {"1": 0, "2": 4}, radius=0.5)
    assert res["n_starts"] == 3 and res["n_points"] == 5 and res["n_model"] == [6] * 5
    assert res["moving_part"]["chosen_statistically"] and res["moving_part"]["residues"] == ["ALA24"]
    assert res["moving_part"]["atoms"] == 5
    # progress: 0 at the model's first state and close to 1 at its last (the moving part is defined after
    # superposing all C-alpha atoms and its progress is measured after superposing the rest, so the model's own
    # last state is not exactly 1); the dragged structures follow the model's
    assert res["q_drag"][0] == pytest.approx(0.0, abs=0.05) and res["q_model"][-1] == pytest.approx(1.0, abs=0.25)
    np.testing.assert_allclose(res["q_drag"], res["q_model"], atol=0.05)
    assert (np.diff(res["q_drag"]) > 0.15).all()
    assert max(res["cross_heavy"]) < 0.1 and max(res["model_heavy"]) < 0.1  # same structures up to the noise
    lagging = drag.copy()
    lagging[:, -1] = drag[:, 0]  # dragged structures that never moved
    res2 = D.compare(atoms, path, x, [], lagging, pool, pool_cv, np.array([0.1, 0.1]), {"1": 0, "2": 4}, radius=0.5)
    assert res2["q_drag"][-1] == pytest.approx(0.0, abs=0.05)
    assert res2["cross_moving"][-1] > 2.0 and res2["last_point_per_residue"][0]["residue"] == "ALA24"

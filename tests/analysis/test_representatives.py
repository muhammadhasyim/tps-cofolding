"""The choice of representative structures: nearby draws, the cell that supplies them, the medoid, and states that
are one conformation. Exact where the logic is discrete; ``1e-9`` on distances."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.analysis import (
    INDEPENDENT,
    RepresentativeSettings,
    choose_representative,
    draws_near,
    marks_of,
    medoid,
    same_conformations,
    superposed_max_displacement,
    superposed_rmsd,
)


def rigid(X: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``X`` after a random proper rotation and a translation."""
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.linalg.det(q))
    return X @ q + rng.normal(size=3)


def test_superposed_distances_ignore_rigid_motion_and_see_internal_motion():
    rng = np.random.default_rng(0)
    core, focus = rng.normal(size=(12, 3)), rng.normal(size=(5, 3))
    both = rigid(np.vstack([core, focus]), rng)
    assert superposed_rmsd(both[12:], focus, both[:12], core) == pytest.approx(0.0, abs=1e-9)
    moved = focus.copy()
    moved[0] += [0.0, 0.0, 2.0]  # one focus atom moves by 2 against a fixed core
    both = rigid(np.vstack([core, moved]), rng)
    assert superposed_max_displacement(both[12:], focus, both[:12], core) == pytest.approx(2.0, abs=1e-9)
    assert superposed_rmsd(both[12:], focus, both[:12], core) == pytest.approx(2.0 / np.sqrt(5), abs=1e-9)
    mirror = focus * [1, 1, -1]  # a mirror image is not superposed (proper rotations only)
    assert superposed_rmsd(mirror, focus, mirror, focus) > 0.1


def test_medoid_is_the_structure_closest_to_all_others():
    rng = np.random.default_rng(1)
    base = rng.normal(size=(8, 3))
    # along one axis: the first is the median of an odd number of shifts, so it is the medoid without a tie
    shifts = [0.0, 0.1, -0.1, 0.5, -0.45, 2.0, -0.3]
    X = np.array([rigid(base + [s, 0, 0] * (np.arange(8)[:, None] >= 6), rng) for s in shifts])
    index, D = medoid(X[:, 6:], X[:, :6])
    assert index == 0 and D.shape == (7, 7) and np.allclose(D, D.T) and (np.diag(D) == 0).all()
    assert D[0, 5] == pytest.approx(2.0, abs=1e-9)  # both focus atoms shifted by 2


def test_draws_near_and_the_choice_of_the_cell():
    rng = np.random.default_rng(2)
    point, bins = (1.0, 2.0), (0.1, 0.2)
    iid = np.array(point) + rng.normal(size=(200, 2)) * [0.05, 0.1]
    biased = np.array(point) + rng.normal(size=(2000, 2)) * [0.05, 0.1]
    near, d = draws_near(iid, point, bins, 2.0)
    assert np.array_equal(near, np.flatnonzero(np.hypot((iid[:, 0] - 1.0) / 0.1, (iid[:, 1] - 2.0) / 0.2) <= 2.0))
    s = RepresentativeSettings()
    k, picked = choose_representative([("opes_metad", biased, None), (INDEPENDENT, iid, None)], point, bins, s)
    assert k == 1  # enough independent draws: they are used although the biased cell holds more
    assert len(picked) == s.n_cand and (np.diff(d[picked]) >= 0).all() and d[picked][-1] <= np.sort(d)[s.n_cand - 1]
    k, _ = choose_representative([("opes_metad", biased, None), (INDEPENDENT, iid[:5] + 100.0, None)], point, bins, s)
    assert k == 0  # fewer than min_iid independent draws near the point: the cell with the most
    allowed = np.zeros(len(biased), dtype=bool)
    allowed[:30] = True  # only draws up to the analysed round
    k, picked = choose_representative([("opes_metad", biased, allowed)], point, bins, s)
    assert k == 0 and picked.max() < 30
    k, picked = choose_representative([("opes_metad", biased + 100.0, None)], point, bins, s)
    assert len(picked) == 0  # no draw within the radius


def test_same_conformations_keeps_the_first_of_equals():
    rng = np.random.default_rng(3)
    core, focus = rng.normal(size=(10, 3)), rng.normal(size=(4, 3))
    flipped = focus.copy()
    flipped[1] += [1.5, 0.0, 0.0]  # one atom moved by 1.5: another conformation although the RMSD is 0.75
    nudged = focus + 0.2
    out = same_conformations({"S1": (focus, core), "S2": (flipped, core), "S3": (nudged, core), "S4": (flipped + 0.1, core)})
    assert set(out) == {"S3", "S4"} and out["S3"][0] == "S1" and out["S4"][0] == "S2"
    assert out["S3"][1] == pytest.approx(0.2 * np.sqrt(3))


def test_marks_of_a_document():
    doc = {"states": [{"id": 1, "xy": [0, 0], "layer": "pooled"}, {"id": 2, "xy": [1, 1]}],
           "edges": [{"from": 1, "to": 2, "scale": "core",
                      "transition_states": [{"xy": [0.5, 0.5], "F": 3.0, "s": 0.5}],
                      "intermediates": [{"xy": [0.2, 0.2], "F": 1.0, "s": 0.2, "is_2d_minimum": True, "persistence": 0.9},
                                        {"xy": [0.3, 0.3], "F": 1.1, "s": 0.3, "is_2d_minimum": True, "persistence": 0.5},
                                        {"xy": [0.7, 0.7], "F": 1.2, "s": 0.7, "is_2d_minimum": False, "persistence": 1.0}]}]}
    marks = marks_of(doc)
    assert [m["key"] for m in marks] == ["S1", "S2", "T1-2-0", "I1-2-0"]
    assert marks[2] == {"key": "T1-2-0", "kind": "ts", "xy": [0.5, 0.5], "edge": [1, 2], "F": 3.0, "s": 0.5,
                        "layer": None, "scale": "core"}

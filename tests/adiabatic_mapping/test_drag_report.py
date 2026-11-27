"""Numbers reduced from drags, on records made by hand."""
from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.adiabatic_mapping import report as R

# one alanine: N, CA, C, O, CB (L configuration)
ATOMS = [(1, "ALA", "N", "N"), (1, "ALA", "CA", "C"), (1, "ALA", "C", "C"), (1, "ALA", "O", "O"), (1, "ALA", "CB", "C")]
ALA = np.array([[-0.525, 1.363, 0.0], [0.0, 0.0, 0.0], [1.526, 0.0, 0.0], [2.153, 1.062, 0.0], [-0.529, -0.774, -1.205]])


def one_drag(u_out, u_back, *, xh=None, refined=None, lam=None, s=None) -> dict:
    """The arrays of one start for a path of len(u_out) points with one collective variable."""
    n = len(u_out)
    path = np.arange(n, dtype=float)[:, None]
    order = list(range(n)) + list(range(n - 1, -1, -1))
    z = {"path": path, "leg": np.array([0] * n + [1] * n), "index": np.array(order),
         "u": np.concatenate([u_out, np.asarray(u_back)[::-1]]),
         "s": path[order] if s is None else np.concatenate([s, s[::-1]]),
         "lam": np.zeros((2 * n, 1)) if lam is None else np.concatenate([lam, lam[::-1]]),
         "viol": np.full(2 * n, 1e-3), "converged": np.ones(2 * n, dtype=bool), "rmsd_model": np.full(2 * n, 0.5),
         "rmsd_start": np.linspace(0, 1, 2 * n), "min_contact": np.full(2 * n, 3.0), "n_eval": np.full(2 * n, 10),
         "xh": np.repeat(ALA[None], 2 * n, axis=0).astype(np.float32) if xh is None else xh}
    if refined is not None:
        z.update(ref_u=np.asarray(refined, dtype=float), ref_s=path.copy(), ref_lam=np.zeros((n, 1)),
                 ref_rmsd_model=np.full(n, 0.4), ref_rmsd_start=np.full(n, 0.2), ref_min_contact=np.full(n, 3.1),
                 ref_changed=np.array([2, 0]), ref_xh=np.repeat(ALA[None], n, axis=0).astype(np.float32))
    return z


def three_starts() -> dict:
    return {
        "rep0.npz": one_drag([10.0, 12.0, 15.0, 11.0], [10.5, 13.0, 15.0, 11.0], refined=[10.0, 12.0, 14.0, 11.0]),
        "rep1.npz": one_drag([20.0, 23.0, 24.0, 22.0], [20.0, 23.5, 24.0, 22.0], refined=[20.0, 23.0, 24.0, 21.0]),
        "rep2.npz": one_drag([30.0, 31.0, 36.0, 30.5], [31.0, 31.0, 36.0, 30.5], refined=[30.0, 31.0, 35.0, 30.5]),
    }


def test_stack_puts_both_legs_in_path_order():
    d = R.stack_drags(three_starts(), ATOMS)
    assert d["u_out"].shape == (3, 4) and d["u_back"].shape == (3, 4)
    np.testing.assert_array_equal(d["u_out"][0], [10.0, 12.0, 15.0, 11.0])
    np.testing.assert_array_equal(d["u_back"][0], [10.5, 13.0, 15.0, 11.0])
    np.testing.assert_array_equal(d["ref_sweeps"][0], [2, 0])  # sweeps used, points changed in the last
    assert d["dropped"] == []


def test_zero_is_the_lowest_energy_at_the_first_point():
    d = R.stack_drags(three_starts(), ATOMS)
    assert R.zero(d) == 10.0


def test_summary_medians_over_starts():
    d = R.stack_drags(three_starts(), ATOMS)
    res = R.summarize(d, {"1": 0, "2": 3})
    assert res["n_drags"] == 3 and res["n_points"] == 4
    # energies above the zero (10): out legs are [0, 2, 5, 1], [10, 13, 14, 12], [20, 21, 26, 20.5]
    assert res["energy_out_median"] == [10.0, 13.0, 14.0, 12.0]
    assert res["energy_back_median"] == [10.0, 13.5, 14.0, 12.0]
    assert res["highest_point_out"]["index"] == 2 and res["highest_point_out"]["kcal"] == 14.0
    assert res["marks"]["2"] == {"index": 3, "out": [6.5, 12.0, 16.25], "back": [6.5, 12.0, 16.25]}
    assert res["reliability"]["return_mismatch"] == [5.25, 10.0, 15.5]  # back-leg energies at the first point: 0.5, 10, 21
    assert res["reliability"]["out_back_gap_max_of_median"] == 0.5
    assert res["reliability"]["not_converged_points"] == 0
    assert res["evaluations"] == 3 * 8 * 10
    assert res["start_energies_above_zero"] == [0.0, 10.0, 20.0]
    # refined: lowest of the starts at every point is start 0
    assert res["refined"]["lowest_over_drags"] == [0.0, 2.0, 4.0, 1.0]
    assert res["refined"]["median_over_drags"] == [10.0, 13.0, 14.0, 11.0]
    assert res["refined"]["which_drag_is_lowest"] == [0, 0, 0, 0]
    assert res["refined"]["highest_point_of_lowest"] == {"index": 2, "kcal": 4.0}
    assert res["refined"]["largest_step_of_lowest"] == 3.0


def test_profiles_from_each_starts_own_first_point():
    """Starts that differ by tens of kcal/mol at the first point share a profile once each is measured from its
    own first point; the profile of the system is the median of those."""
    d = R.stack_drags(three_starts(), ATOMS)
    res = R.refined_profiles(d, {"1": 0, "2": 3}, n_path_points=4)
    assert res["within_each_start"] == [[0.0, 2.0, 4.0, 1.0], [0.0, 3.0, 4.0, 1.0], [0.0, 1.0, 5.0, 0.5]]
    assert res["median_within"] == [0.0, 2.0, 4.0, 1.0]
    assert res["at_marks"] == {"1": [0.0, 0.0, 0.0], "2": [1.0, 0.5, 1.0]}  # median, min, max
    assert res["highest"] == {"index": 2, "kcal": 4.0}
    assert res["largest_step"] == 4.5
    assert res["spread_of_starts_at_first_point"] == 20.0
    assert res["n_usable"] == 3


def test_a_mark_keeps_its_place_on_a_strided_drag():
    """A drag over every second point of a 7-point string has 4 points; the mark at string index 6 is its last."""
    d = R.stack_drags(three_starts(), ATOMS)
    res = R.refined_profiles(d, {"end": 6, "middle": 4}, n_path_points=7)
    assert res["at_marks"]["end"][0] == 1.0 and res["at_marks"]["middle"][0] == 4.0


def test_work_is_the_trapezoid_of_force_times_displacement():
    lam = np.array([[[1.0, 0.0], [3.0, 2.0], [3.0, 2.0]]])  # (starts, points, variables)
    s = np.array([[[0.0, 0.0], [1.0, 1.0], [3.0, 0.0]]])
    np.testing.assert_allclose(R.work(lam, s), [[0.0, 2.0 + 1.0, 3.0 + 6.0 - 2.0]])


def test_work_recovers_the_energy_of_a_quadratic_profile():
    """E(s) = s^2 has lam = dE/ds = 2 s; the trapezoid of a linear force is exact."""
    s = np.linspace(0.0, 2.0, 9)[None, :, None]
    np.testing.assert_allclose(R.work(2.0 * s, s)[0], s[0, :, 0] ** 2, atol=1e-12)


def test_incomplete_and_broken_drags_are_dropped():
    drags = three_starts()
    cut = {k: (v[:5] if k not in ("path",) and not k.startswith("ref_") else v) for k, v in drags["rep1.npz"].items()}
    drags["rep1.npz"] = cut
    mirrored = np.repeat((ALA * [1.0, 1.0, -1.0])[None], 8, axis=0)  # D-alanine
    drags["rep2.npz"] = one_drag([30.0, 31.0, 36.0, 30.5], [31.0, 31.0, 36.0, 30.5], xh=mirrored)
    stretched = np.repeat(ALA[None], 8, axis=0)
    stretched[5, 4] += [0.0, -0.6, -0.6]  # the CA-CB bond of one record is 0.8 Å too long
    drags["rep3.npz"] = one_drag([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], xh=stretched)
    d = R.stack_drags(drags, ATOMS)
    assert d["u_out"].shape == (1, 4)
    reasons = dict(d["dropped"])
    assert reasons["rep1.npz"] == "incomplete"
    assert "inverted residues 1" in reasons["rep2.npz"]
    assert "largest bond change 0.8" in reasons["rep3.npz"]
    with pytest.raises(R.NoUsableDrag):
        R.stack_drags({"rep1.npz": cut}, ATOMS)


def test_load_drags_reads_a_folder(tmp_path):
    for name, z in three_starts().items():
        np.savez(tmp_path / name, **z)
    d = R.load_drags(tmp_path, ATOMS)
    assert d["u_out"].shape == (3, 4)
    with pytest.raises(R.NoUsableDrag, match="no usable drag in"):
        R.load_drags(tmp_path / "nothing", ATOMS)


def test_relax_medians_use_converged_structures_only():
    records = [{"mark": "1", "u": 5.0, "converged": True}, {"mark": "1", "u": 7.0, "converged": True},
               {"mark": "1", "u": -99.0, "converged": False}, {"mark": "4", "u": 9.0, "converged": True},
               {"mark": "2", "u": 1.0, "converged": False}]
    res = R.relax_medians(records, ["1", "2", "4"])
    assert res == {"1": {"n": 2, "median": 6.0, "min": 5.0, "max": 7.0}, "4": {"n": 1, "median": 9.0, "min": 9.0, "max": 9.0}}


def test_configurational_temperature():
    """<|grad U|^2> / <laplacian U> = k_B T: a harmonic well U = k x^2 / 2 in d dimensions sampled at
    temperature T has <|grad U|^2> = d k k_B T and laplacian d k."""
    rng = np.random.default_rng(3)
    k, d, kt = 7.0, 30, R.KB_KJ * 300.0
    x = rng.normal(0.0, np.sqrt(kt / k), size=(4000, d))
    res = R.configurational_temperature((k * x) ** 2 @ np.ones(d), np.full(4000, d * k))
    assert res["T_K"] == pytest.approx(300.0, rel=0.02)
    assert res["lo"] < res["T_K"] < res["hi"]
    assert res["kT_kcal"] == pytest.approx(R.KB_KCAL * res["T_K"], abs=1e-4)
    with_gap = R.configurational_temperature([1.0, np.nan, 3.0], [1.0, 1.0, 1.0])
    assert with_gap["n"] == 2 and with_gap["T_K"] == pytest.approx(2.0 / R.KB_KJ, abs=0.1)

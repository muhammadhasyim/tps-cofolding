"""Tests for precision / population metrics (Section 2.2)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from tps_cofolding.evaluation.suite.precision import (
    basin_purity,
    pb_valid_precision,
    per_state_precision,
    per_state_precision_weighted,
    population_error,
    thermodynamic_populations,
)


class TestBasinPurity:
    def test_hand_computed(self) -> None:
        rmsd = np.array(
            [
                [0.5, 2.0],
                [2.0, 0.3],
                [3.0, 3.0],
            ]
        )
        taus = np.array([1.0, 1.0])
        assert basin_purity(rmsd, taus) == 2 / 3


class TestPerStatePrecision:
    def test_hand_computed(self) -> None:
        rmsd = np.array([0.5, 1.5, 0.8, 2.0])
        assert per_state_precision(rmsd, tau=1.0) == 0.5

    def test_weighted_matches_unweighted_when_uniform(self) -> None:
        hits = np.array([1, 0, 1, 0], dtype=bool)
        weights = np.ones(4)
        assert per_state_precision_weighted(hits, weights) == 0.5

    def test_weighted_hand_computed(self) -> None:
        hits = np.array([1, 0, 1], dtype=bool)
        weights = np.array([2.0, 1.0, 1.0])
        assert per_state_precision_weighted(hits, weights) == pytest.approx(0.75)


class TestThermodynamicPopulations:
    def test_analytic_two_basin(self) -> None:
        n = 4
        mask = np.zeros((n, 2), dtype=bool)
        mask[0:2, 0] = True
        mask[2:4, 1] = True
        weights = np.array([2.0, 2.0, 1.0, 1.0])
        pops = thermodynamic_populations(mask, weights)
        np.testing.assert_allclose(pops, [2 / 3, 1 / 3], rtol=0.0, atol=1e-15)

    def test_zero_weight_sum(self) -> None:
        mask = np.ones((3, 2), dtype=bool)
        weights = np.zeros(3)
        pops = thermodynamic_populations(mask, weights)
        assert np.all(np.isnan(pops))


class TestPopulationError:
    def test_identical_zero_error(self) -> None:
        pi = np.array([0.6, 0.4])
        err = population_error(pi, pi)
        assert err["l1"] == 0.0
        np.testing.assert_allclose(err["js"], 0.0, atol=1e-15)


class TestPbValidPrecision:
    def test_hand_computed(self) -> None:
        in_basin = np.array([True, True, False, True])
        pb_valid = np.array([True, False, True, True])
        lddt = np.array([0.9, 0.95, 0.5, 0.7])
        # in basin: 3 samples; pass PB+lddt>0.8: index 0 only
        assert pb_valid_precision(in_basin, pb_valid, lddt, thr=0.8) == 1 / 3

    def test_no_in_basin(self) -> None:
        in_basin = np.array([False, False])
        pb_valid = np.array([True, True])
        lddt = np.array([0.9, 0.9])
        assert math.isnan(pb_valid_precision(in_basin, pb_valid, lddt))

    def test_nan_lddt_fails(self) -> None:
        in_basin = np.array([True, True])
        pb_valid = np.array([True, True])
        lddt = np.array([0.9, np.nan])
        assert pb_valid_precision(in_basin, pb_valid, lddt) == 0.5

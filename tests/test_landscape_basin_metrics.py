"""Tests for basin discovery and first-passage kMC time metrics."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.suite.landscape import (
    count_basins_discovered,
    first_passage_kmc_times,
)


BASIN_DEFS = {
    "folded": {"native_contacts": (0.7, 1.0), "rmsd": (0.0, 0.15)},
    "unfolded": {"native_contacts": (0.0, 0.3), "rmsd": (0.3, 999.0)},
    "misfolded": {"native_contacts": (0.3, 0.7), "rmsd": (0.15, 0.35)},
}


class TestCountBasinsDiscovered:
    def test_empty_terminals(self) -> None:
        assert count_basins_discovered({}, BASIN_DEFS) == 0

    def test_single_basin(self) -> None:
        terminals = {
            "native_contacts": np.array([0.85, 0.90]),
            "rmsd": np.array([0.10, 0.12]),
        }
        assert count_basins_discovered(terminals, BASIN_DEFS) == 1

    def test_all_three_basins(self) -> None:
        terminals = {
            "native_contacts": np.array([0.85, 0.10, 0.50]),
            "rmsd": np.array([0.10, 0.50, 0.25]),
        }
        assert count_basins_discovered(terminals, BASIN_DEFS) == 3

    def test_no_basin_match(self) -> None:
        terminals = {
            "native_contacts": np.array([0.50]),
            "rmsd": np.array([0.50]),
        }
        assert count_basins_discovered(terminals, BASIN_DEFS) == 0


class TestFirstPassageKmcTimes:
    def test_first_accepted_hit_per_basin(self) -> None:
        stream = [
            (1, {"native_contacts": 0.85, "rmsd": 0.10}, True),
            (5, {"native_contacts": 0.10, "rmsd": 0.50}, True),
            (9, {"native_contacts": 0.50, "rmsd": 0.25}, True),
            (12, {"native_contacts": 0.85, "rmsd": 0.11}, True),
        ]
        times = first_passage_kmc_times(stream, BASIN_DEFS)
        assert times["folded"] == 1
        assert times["unfolded"] == 5
        assert times["misfolded"] == 9

    def test_ignores_rejected_proposals(self) -> None:
        stream = [
            (2, {"native_contacts": 0.85, "rmsd": 0.10}, False),
            (4, {"native_contacts": 0.85, "rmsd": 0.10}, True),
        ]
        times = first_passage_kmc_times(stream, BASIN_DEFS)
        assert times["folded"] == 4
        assert times["unfolded"] is None
        assert times["misfolded"] is None

    def test_never_discovered_is_none(self) -> None:
        stream = [
            (1, {"native_contacts": 0.85, "rmsd": 0.10}, True),
        ]
        times = first_passage_kmc_times(stream, BASIN_DEFS)
        assert times["folded"] == 1
        assert times["unfolded"] is None
        assert times["misfolded"] is None

    def test_empty_stream(self) -> None:
        times = first_passage_kmc_times([], BASIN_DEFS)
        assert all(v is None for v in times.values())

    def test_missing_cv_raises(self) -> None:
        stream = [(1, {"rmsd": 0.10}, True)]
        with pytest.raises(ValueError, match="native_contacts"):
            first_passage_kmc_times(stream, BASIN_DEFS)

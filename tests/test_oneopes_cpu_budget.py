"""CPU affinity parsing for OneOPES oversubscription warnings."""

from __future__ import annotations

from tps_cofolding.evaluation.tps.studies.oneopes import (
    _effective_cpu_budget,
    _parse_cpu_list,
)


def test_parse_cpu_list_ranges_and_singles() -> None:
    assert _parse_cpu_list("0-3") == 4
    assert _parse_cpu_list("0,2,4") == 3
    assert _parse_cpu_list("0-1,8-11") == 6
    assert _parse_cpu_list("") == 0


def test_effective_cpu_budget_positive() -> None:
    assert _effective_cpu_budget() >= 1

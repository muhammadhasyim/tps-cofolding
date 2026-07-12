"""OpenMM evaluator cache checkpoint tests."""

from __future__ import annotations

from collections import OrderedDict

from tps_cofolding.physics.openmm.cv import OpenMMEnergy


def test_openmm_energy_cache_roundtrip_without_evaluation() -> None:
    energy = OpenMMEnergy.__new__(OpenMMEnergy)
    energy._cache = OrderedDict([("abc", 12.5), ("def", 3.0)])
    energy._n_calls = 7
    energy._n_cache_hits = 2
    energy._n_failures = 1

    state = energy.cache_state_dict()
    other = OpenMMEnergy.__new__(OpenMMEnergy)
    other._cache = OrderedDict()
    other._n_calls = 0
    other._n_cache_hits = 0
    other._n_failures = 0
    other.load_cache_state_dict(state)

    assert list(other._cache.items()) == [("abc", 12.5), ("def", 3.0)]
    assert other._n_calls == 7
    assert other._n_cache_hits == 2
    assert other._n_failures == 1

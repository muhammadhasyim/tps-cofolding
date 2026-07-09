"""Tests for TPSIntegrator."""

from __future__ import annotations

from tps_cofolding.api.integrator import TPSIntegrator
from tps_cofolding.api.units import kbt_from_temperature


def test_integrator_temperature_to_kbt() -> None:
    integ = TPSIntegrator(temperature=300.0)
    assert abs(kbt_from_temperature(integ.temperature) - 2.4943398) < 1e-5

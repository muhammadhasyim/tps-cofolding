"""The schedule power of a campaign's ``adjoint_sde`` block: its default and its range."""

from __future__ import annotations

import pytest

from tps_cofolding.backends.boltz2.build_kernel import resolve_schedule_power

def test_resolve_schedule_power_defaults_to_production_gate() -> None:
    assert resolve_schedule_power({}) == pytest.approx(2.0)
    assert resolve_schedule_power({"adjoint_sde": {}}) == pytest.approx(2.0)
    assert resolve_schedule_power(
        {"adjoint_sde": {"schedule_power": 0.0}},
        default=2.0,
    ) == pytest.approx(0.0)


def test_resolve_schedule_power_rejects_negative() -> None:
    with pytest.raises(ValueError, match="schedule_power"):
        resolve_schedule_power({"adjoint_sde": {"schedule_power": -1.0}})

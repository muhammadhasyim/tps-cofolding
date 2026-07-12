"""Tests for energy Potentials."""

from __future__ import annotations

import pytest

from tps_cofolding.api.potential import AmberGBPotential, AMAROPotential
from tps_cofolding.api.system import System
from tps_cofolding.backends.base import CofoldBackendCapability
from tests.api.conftest_helpers import FakeKernel


def test_amber_gb_potential_role_and_requires_hydrogens() -> None:
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=FakeKernel(), capability=cap, device="cpu")
    pot = AmberGBPotential(artifact_path="does_not_matter.pt", backend="gb99dms")
    assert pot.role == "energy"
    with pytest.raises(ValueError):
        pot._build_energy(system, kbt=2.4943398)


def test_amaro_potential_role() -> None:
    pot = AMAROPotential()
    assert pot.role == "energy"

"""Tests for System._compose."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.api.potential import TorchOPESPotential
from tps_cofolding.api.system import System
from tps_cofolding.backends.base import CofoldBackendCapability
from tests.api.conftest_helpers import FakeKernel


def test_system_compose_returns_bias_cv_energy() -> None:
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=FakeKernel(), capability=cap, device="cpu")
    system.setCollectiveVariables(["rg"], reference_coords=torch.zeros(2, 3).numpy(), ca_indices=[0, 1])
    system.addPotential(TorchOPESPotential(cvs=("rg",), barrier=5.0))
    bias, cv_fn, energy_fn = system._compose(kbt=2.4943398)
    assert bias is not None and cv_fn is not None and energy_fn is None


def test_system_compose_rejects_two_sampling_biases() -> None:
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=FakeKernel(), capability=cap, device="cpu")
    system.setCollectiveVariables(["rg"], reference_coords=torch.zeros(2, 3).numpy(), ca_indices=[0, 1])
    system.addPotential(TorchOPESPotential(cvs=("rg",)))
    system.addPotential(TorchOPESPotential(cvs=("rg",)))
    with pytest.raises(ValueError):
        system._compose(kbt=2.4943398)

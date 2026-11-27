"""Tests for bias Potentials."""

from __future__ import annotations

import torch

from tps_cofolding.api.potential import TorchOPESPotential, WallPotential
from tps_cofolding.api.system import System
from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.enhanced.base import EnhancedSamplingBias
from tests.api.conftest_helpers import FakeKernel


def _system() -> System:
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    s = System(kernel=FakeKernel(), capability=cap, device="cpu")
    s.setCollectiveVariables(["rg"], reference_coords=torch.zeros(2, 3).numpy(), ca_indices=[0, 1])
    return s


def test_torch_opes_potential_builds_bias() -> None:
    system = _system()
    pot = TorchOPESPotential(cvs=("rg",), barrier=5.0, biasfactor=10.0, pace=1)
    bias = pot._build_bias(system, kbt=2.4943398)
    assert isinstance(bias, EnhancedSamplingBias)
    factor = bias.compute_acceptance_factor(torch.tensor([0.0]), torch.tensor([0.1]))
    assert torch.isfinite(factor).all()


def test_wall_potential_exposes_spec() -> None:
    pot = WallPotential(cv="rg", at=1.0, kappa=500.0, kind="upper")
    assert pot.spec.cv == "rg" and pot.spec.kind == "upper"

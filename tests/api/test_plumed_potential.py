"""Tests for PlumedPotential."""

from __future__ import annotations

import importlib.util

import pytest
import torch

plumed_missing = importlib.util.find_spec("plumed") is None
pytestmark = pytest.mark.skipif(plumed_missing, reason="plumed extra not installed")


def test_plumed_potential_builds_script_bias(tmp_path) -> None:
    from tps_cofolding.api.system import System
    from tps_cofolding.backends.base import CofoldBackendCapability
    from tps_cofolding.plumed import PlumedPotential
    from tests.api.conftest_helpers import FakeKernel

    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=FakeKernel(), capability=cap, device="cpu")
    system.setCollectiveVariables(["rg"], reference_coords=torch.zeros(2, 3).numpy(), ca_indices=[0, 1])
    pot = PlumedPotential("mtd: METAD ARG=rg PACE=1 SIGMA=0.1 HEIGHT=0.5", work_dir=tmp_path)
    bias = pot._build_bias(system, kbt=2.4943398)
    f = bias.compute_acceptance_factor(torch.tensor([0.0]), torch.tensor([0.2]))
    assert torch.isfinite(f).all()

"""Tests for System and collective variables."""

from __future__ import annotations

import torch

from tps_cofolding.api.system import System
from tps_cofolding.backends.base import CofoldBackendCapability
from tests.api.conftest_helpers import FakeKernel


def test_system_from_kernel_holds_kernel_and_capability() -> None:
    kernel = FakeKernel()
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=kernel, capability=cap, device="cpu")
    assert system.kernel is kernel
    assert system.capability.name == "fake"
    assert system.potentials == []


def test_set_collective_variables_builds_cv_fn() -> None:
    kernel = FakeKernel()
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=kernel, capability=cap, device="cpu")
    ref = torch.zeros(2, 3).numpy()
    system.setCollectiveVariables(["rg"], reference_coords=ref, ca_indices=[0, 1])
    assert system.cv_names == ("rg",)
    val = system.cv_fn(torch.zeros(1, 2, 3))
    assert val.reshape(-1).shape[0] == 1


def test_set_collective_variables_accepts_dict_torsion_specs() -> None:
    kernel = FakeKernel()
    cap = CofoldBackendCapability(name="fake", n_atoms=5, has_explicit_hydrogens=False)
    system = System(kernel=kernel, capability=cap, device="cpu")
    system.setCollectiveVariables(
        [{"name": "phi", "type": "torsion", "atoms": [0, 1, 2, 3]}],
        scale_distance_to_nm=False,
    )
    assert system.cv_names == ("phi",)
    val = system.cv_fn(torch.zeros(1, 5, 3))
    assert val.reshape(-1).shape[0] == 1

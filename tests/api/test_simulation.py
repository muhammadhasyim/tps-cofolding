"""Tests for Simulation.step."""

from __future__ import annotations

import torch

from tps_cofolding.api.integrator import TPSIntegrator
from tps_cofolding.api.potential import TorchOPESPotential
from tps_cofolding.api.reporters import StateDataReporter
from tps_cofolding.api.simulation import Simulation
from tps_cofolding.api.system import System
from tps_cofolding.api.topology import Topology
from tps_cofolding.backends.base import CofoldBackendCapability
from tests.api.conftest_helpers import FakeKernel, always_reactive


def test_simulation_step_runs_and_reports(tmp_path) -> None:
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=FakeKernel(), capability=cap, device="cpu")
    system.setCollectiveVariables(["rg"], reference_coords=torch.zeros(2, 3).numpy(), ca_indices=[0, 1])
    system.addPotential(TorchOPESPotential(cvs=("rg",), barrier=5.0, pace=1))
    integ = TPSIntegrator(temperature=300.0, reshuffle_prob=0.0, seed=0)
    sim = Simulation(Topology(boltz_yaml="x"), system, integrator=integ, reactivity_fn=always_reactive)
    log = tmp_path / "mc.jsonl"
    sim.reporters.append(StateDataReporter(str(log), 1))
    sim.step(5)
    assert sim.context.getState().getStepCount() == 5
    assert log.read_text().count("\n") == 5


def test_simulation_step_is_incremental() -> None:
    cap = CofoldBackendCapability(name="fake", n_atoms=2, has_explicit_hydrogens=False)
    system = System(kernel=FakeKernel(), capability=cap, device="cpu")
    system.setCollectiveVariables(["rg"], reference_coords=torch.zeros(2, 3).numpy(), ca_indices=[0, 1])
    system.addPotential(TorchOPESPotential(cvs=("rg",)))
    integ = TPSIntegrator(temperature=300.0, reshuffle_prob=0.0, seed=1)
    sim = Simulation(Topology(boltz_yaml="x"), system, integrator=integ, reactivity_fn=always_reactive)
    sim.step(3)
    sim.step(2)
    assert sim.context.getState().getStepCount() == 5

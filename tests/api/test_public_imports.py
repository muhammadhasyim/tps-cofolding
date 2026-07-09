"""Tests for public namespace exports."""


def test_core_namespace_exports() -> None:
    from tps_cofolding import (
        AMAROPotential,
        AmberGBPotential,
        Model,
        System,
        TPSIntegrator,
        TorchOPESPotential,
        WallPotential,
    )

    assert Model and System and TPSIntegrator


def test_app_namespace_exports() -> None:
    from tps_cofolding.app import Simulation, Topology, StateDataReporter

    assert Simulation and Topology and StateDataReporter


def test_plumed_namespace_exports() -> None:
    from tps_cofolding.plumed import PlumedPotential

    assert PlumedPotential

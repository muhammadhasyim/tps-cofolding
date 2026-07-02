"""Tests for one-sided UPPER_WALLS / LOWER_WALLS bias support."""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.physics.bias.factory import BiasConfig, build_bias, build_bias_from_config
from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias
from tps_cofolding.physics.bias.walls import (
    CompositeBias,
    OneSidedWallBias,
    WallSpec,
    lower_wall_energy,
    upper_wall_energy,
)

from tests.plumed_helpers import requires_plumed


@pytest.mark.parametrize(
    ("cv", "at", "kappa", "expected"),
    [
        (1.0, 2.0, 100.0, 0.0),
        (2.0, 2.0, 100.0, 0.0),
        (3.0, 2.0, 100.0, 0.5 * 100.0 * 1.0**2),
        (2.5, 2.0, 200.0, 0.5 * 200.0 * 0.5**2),
    ],
)
def test_upper_wall_energy_formula(cv: float, at: float, kappa: float, expected: float) -> None:
    assert upper_wall_energy(cv, at=at, kappa=kappa) == pytest.approx(expected)


@pytest.mark.parametrize(
    ("cv", "at", "kappa", "expected"),
    [
        (3.0, 2.0, 100.0, 0.0),
        (2.0, 2.0, 100.0, 0.0),
        (1.0, 2.0, 100.0, 0.5 * 100.0 * 1.0**2),
        (0.5, 2.0, 200.0, 0.5 * 200.0 * 1.5**2),
    ],
)
def test_lower_wall_energy_formula(cv: float, at: float, kappa: float, expected: float) -> None:
    assert lower_wall_energy(cv, at=at, kappa=kappa) == pytest.approx(expected)


def test_one_sided_wall_acceptance_factor_upper() -> None:
    wall = OneSidedWallBias(
        cv_index=0,
        at=2.0,
        kappa=100.0,
        kind="upper",
        kbt=1.0,
    )
    factor = wall.compute_acceptance_factor(1.0, 3.0)
    v_old = upper_wall_energy(1.0, at=2.0, kappa=100.0)
    v_new = upper_wall_energy(3.0, at=2.0, kappa=100.0)
    assert float(factor) == pytest.approx(math.exp(-(v_new - v_old)))


def test_composite_acceptance_factor_multiplies() -> None:
    main = HarmonicUmbrellaBias(center=0.0, kappa=10.0, kbt=1.0)
    wall = OneSidedWallBias(
        cv_index=0,
        at=5.0,
        kappa=100.0,
        kind="upper",
        kbt=1.0,
    )
    composite = CompositeBias(main, [wall], cv_names=("rg",), main_ndim=1)

    cv_old, cv_new = 0.0, 6.0
    f_main = main.compute_acceptance_factor(cv_old, cv_new)
    f_wall = wall.compute_acceptance_factor(cv_old, cv_new)
    f_composite = composite.compute_acceptance_factor(cv_old, cv_new)
    assert float(f_composite) == pytest.approx(float(f_main) * float(f_wall))


def test_composite_acceptance_factor_with_tensor_cvs() -> None:
    from unittest.mock import Mock

    main_factor = torch.tensor(0.75)
    main = Mock()
    main.compute_acceptance_factor.return_value = main_factor
    wall = OneSidedWallBias(
        cv_index=1,
        at=1.0,
        kappa=50.0,
        kind="lower",
        kbt=2.0,
    )
    composite = CompositeBias(main, [wall], cv_names=("rg", "rmsd"), main_ndim=2)
    cv_old = torch.tensor([0.5, 2.0])
    cv_new = torch.tensor([0.6, 0.5])
    f_wall = wall.compute_acceptance_factor(cv_old, cv_new)
    f_composite = composite.compute_acceptance_factor(cv_old, cv_new)
    assert float(f_composite) == pytest.approx(float(main_factor) * float(f_wall))


def test_composite_n_kernels_delegates_to_main() -> None:
    from unittest.mock import Mock

    main = Mock()
    main.n_kernels = 7
    composite = CompositeBias(main, [], cv_names=("rg",), main_ndim=1)
    assert composite.n_kernels == 7


def test_wall_spec_from_dict() -> None:
    spec = WallSpec.from_dict({"cv": "rg", "at": 3.0, "kappa": 500.0, "kind": "upper"})
    assert spec.cv == "rg"
    assert spec.at == pytest.approx(3.0)
    assert spec.kappa == pytest.approx(500.0)
    assert spec.kind == "upper"


def test_bias_config_parses_walls() -> None:
    cfg = BiasConfig.from_dict(
        {
            "cvs": ["rg"],
            "walls": [{"cv": "rg", "at": 3.0, "kappa": 500.0, "kind": "upper"}],
        },
    )
    assert len(cfg.walls) == 1
    assert cfg.walls[0] == WallSpec(cv="rg", at=3.0, kappa=500.0, kind="upper")


def test_build_bias_wraps_composite_when_walls_present() -> None:
    bias = build_bias_from_config(
        {
            "engine": "torch",
            "method": "restraint",
            "cvs": ["rg"],
            "kbt": 1.0,
            "params": {"at": 0.0, "kappa": 10.0},
            "walls": [{"cv": "rg", "at": 5.0, "kappa": 100.0, "kind": "upper"}],
        },
        device="cpu",
    )
    assert isinstance(bias, CompositeBias)
    assert isinstance(bias.main, HarmonicUmbrellaBias)


def test_build_bias_without_walls_unchanged() -> None:
    bias = build_bias(
        ("rg",),
        engine="torch",
        method="restraint",
        kbt=1.0,
        params={"at": 0.0, "kappa": 10.0},
    )
    assert isinstance(bias, HarmonicUmbrellaBias)


@pytest.mark.parametrize("kind", ["upper", "lower"])
def test_build_plumed_wall_line(kind: str) -> None:
    from tps_cofolding.physics.bias.plumed_bias import build_plumed_wall_line

    action = "UPPER_WALLS" if kind == "upper" else "LOWER_WALLS"
    line = build_plumed_wall_line(
        f"wall_{kind}",
        WallSpec(cv="rg", at=2.5, kappa=1000.0, kind=kind),
    )
    assert line.startswith(f"wall_{kind}: {action}")
    assert "ARG=rg" in line
    assert "AT=2.5" in line
    assert "KAPPA=500.0" in line


@requires_plumed
def test_plumed_bias_emits_wall_actions(tmp_path) -> None:
    from tps_cofolding.physics.bias.plumed_bias import PlumedBias

    with PlumedBias(
        ["rg"],
        kbt=1.0,
        method="restraint",
        params={"at": 0.0, "kappa": 10.0},
        walls=[WallSpec(cv="rg", at=3.0, kappa=200.0, kind="upper")],
        work_dir=tmp_path,
        label="bias",
    ) as plumed_bias:
        v_below = plumed_bias.session.evaluate([2.0], step=1)
        v_above = plumed_bias.session.evaluate([4.0], step=1)
        restraint = 0.5 * 10.0 * 4.0**2
        wall = upper_wall_energy(4.0, at=3.0, kappa=200.0)
        assert v_below == pytest.approx(0.5 * 10.0 * 2.0**2)
        assert v_above == pytest.approx(restraint + wall, rel=0.0, abs=1e-10)

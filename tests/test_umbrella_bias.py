"""Tests for harmonic umbrella bias."""

from __future__ import annotations

import pytest

from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias


def test_harmonic_umbrella_n_kernels_is_zero() -> None:
    bias = HarmonicUmbrellaBias(center=1.0, kappa=10.0, kbt=2.5)
    assert bias.n_kernels == 0


def test_harmonic_umbrella_bias_potential() -> None:
    bias = HarmonicUmbrellaBias(center=0.0, kappa=2.0, kbt=1.0)
    assert bias.bias_potential(1.0) == pytest.approx(1.0)

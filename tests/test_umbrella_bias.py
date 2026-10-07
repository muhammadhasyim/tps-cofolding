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


def test_update_accepts_the_deposit_height_scale_the_sampler_passes() -> None:
    """The round loop deposits with ``height_scale``; a static restraint has no height and ignores it."""
    from tps_cofolding.physics.bias.umbrella import HarmonicUmbrellaBias

    bias = HarmonicUmbrellaBias(center=0.0, kappa=0.5, kbt=2.494)
    bias.update(3.0, 7, height_scale=0.25)
    assert bias.bias_potential(3.0) == 2.25

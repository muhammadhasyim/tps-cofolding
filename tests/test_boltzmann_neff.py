"""Importance-sampling N_eff sanity checks."""

from __future__ import annotations

import numpy as np
import pytest

from tps_cofolding.evaluation.tps.boltzmann import effective_sample_size


def test_neff_gaussian_importance_weights_near_full_for_uniform_bias() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    weights = np.ones(n, dtype=np.float64)
    assert effective_sample_size(weights) == pytest.approx(float(n), rel=1e-9)

    # Mild exponential tilt still keeps reasonable N_eff
    x = rng.normal(size=n)
    beta = 0.05
    tilted = np.exp(beta * x)
    neff = effective_sample_size(tilted)
    assert 0.5 * n < neff < n

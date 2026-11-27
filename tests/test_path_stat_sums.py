"""Path-summed sufficient statistics for cross-rung rescoring.

``_joint_log_weight_terms`` is linear in every statistic it consumes:

    log W = D log c + 0.5 (c^-2 - 1) E - (s/c^2) L + (s^2/2c^2) Q

so summation over steps commutes with the weight. Four scalars per path,
``(E, L, Q, D)``, therefore reproduce ``log W`` at *any* ``(gamma, c)``, which
is what lets a multi-state estimator build its full cross-evaluation matrix
from persisted samples instead of re-running the sampler.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.tps.path import TPSPath
from tps_cofolding.enhanced.tempering.path_weight import (
    PathStatSums,
    joint_tempering_log_weight_from_stats,
    joint_tempering_log_weight_from_sums,
)

LADDER = [
    (1.0, 1.0),
    (0.9, 1.0),
    (0.6, 1.0),
    (1.0, 1.02),
    (1.0 / 1.02**2, 1.02),
    (0.85, 1.03),
    (1.1, 0.98),
]


def _per_step_stats(n_steps: int = 8, seed: int = 7) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        "eps_quadratic": torch.rand(n_steps, generator=gen, dtype=torch.float64) * 50.0,
        "linear": torch.randn(n_steps, generator=gen, dtype=torch.float64),
        "quadratic": torch.rand(n_steps, generator=gen, dtype=torch.float64),
        "noise_dof": torch.full((n_steps,), 60.0, dtype=torch.float64),
    }


@pytest.mark.parametrize(("gamma", "c"), LADDER)
def test_summed_statistics_reproduce_the_per_step_weight(gamma: float, c: float) -> None:
    """The whole point: four scalars are as good as the full per-step arrays."""
    stats = _per_step_stats()
    expected = joint_tempering_log_weight_from_stats(
        stats["eps_quadratic"],
        stats["linear"],
        stats["quadratic"],
        stats["noise_dof"],
        score_scale=gamma,
        noise_scale=c,
    )
    got = joint_tempering_log_weight_from_sums(
        PathStatSums(
            eps_quadratic=float(stats["eps_quadratic"].sum()),
            linear=float(stats["linear"].sum()),
            quadratic=float(stats["quadratic"].sum()),
            noise_dof=float(stats["noise_dof"].sum()),
        ),
        score_scale=gamma,
        noise_scale=c,
    )
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_base_rung_weight_is_exactly_zero() -> None:
    """``(gamma, c) = (1, 1)`` is the reference law, so it costs nothing."""
    stats = _per_step_stats()
    sums = PathStatSums(
        eps_quadratic=float(stats["eps_quadratic"].sum()),
        linear=float(stats["linear"].sum()),
        quadratic=float(stats["quadratic"].sum()),
        noise_dof=float(stats["noise_dof"].sum()),
    )
    assert joint_tempering_log_weight_from_sums(sums, score_scale=1.0, noise_scale=1.0) == 0.0


def test_sums_reject_a_nonpositive_noise_scale() -> None:
    sums = PathStatSums(1.0, 0.0, 1.0, 3.0)
    with pytest.raises(ValueError, match="noise_scale"):
        joint_tempering_log_weight_from_sums(sums, score_scale=1.0, noise_scale=0.0)


# --- TPSPath plumbing -----------------------------------------------------


def _path_with_stats(n_steps: int = 8) -> TPSPath:
    stats = _per_step_stats(n_steps=n_steps)
    return TPSPath(
        trajectory=torch.zeros(n_steps + 1, 1, 4, 3, dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.05, n_steps + 1, dtype=torch.float64),
        step_score_linear=stats["linear"],
        step_score_quadratic=stats["quadratic"],
        step_eps_quadratic=stats["eps_quadratic"],
        step_noise_dof=stats["noise_dof"],
    )


def test_path_exposes_its_stat_sums() -> None:
    path = _path_with_stats()
    sums = path.stat_sums()
    assert sums is not None
    assert sums.eps_quadratic == pytest.approx(float(path.step_eps_quadratic.sum()))
    assert sums.linear == pytest.approx(float(path.step_score_linear.sum()))
    assert sums.quadratic == pytest.approx(float(path.step_score_quadratic.sum()))
    assert sums.noise_dof == pytest.approx(float(path.step_noise_dof.sum()))


@pytest.mark.parametrize(("gamma", "c"), LADDER)
def test_path_sums_rescore_identically_to_the_path(gamma: float, c: float) -> None:
    path = _path_with_stats()
    expected = path.joint_tempering_log_weight(score_scale=gamma, noise_scale=c)
    got = joint_tempering_log_weight_from_sums(
        path.stat_sums(), score_scale=gamma, noise_scale=c,
    )
    assert got == pytest.approx(expected, rel=1e-12, abs=1e-12)


def test_path_without_stats_has_no_sums() -> None:
    """Paths from older runs must report absence rather than fabricate zeros."""
    path = TPSPath(
        trajectory=torch.zeros(3, 1, 4, 3, dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.05, 3, dtype=torch.float64),
    )
    assert path.stat_sums() is None


def test_drift_only_path_still_yields_sums() -> None:
    """Score-tempering runs record (L, Q) but no (E, D); that is enough at c=1."""
    stats = _per_step_stats(n_steps=4)
    path = TPSPath(
        trajectory=torch.zeros(5, 1, 4, 3, dtype=torch.float64),
        sigmas=torch.linspace(1.0, 0.05, 5, dtype=torch.float64),
        step_score_linear=stats["linear"][:4],
        step_score_quadratic=stats["quadratic"][:4],
    )
    sums = path.stat_sums()
    assert sums is not None
    assert sums.eps_quadratic == 0.0
    assert sums.noise_dof == 0.0
    assert joint_tempering_log_weight_from_sums(
        sums, score_scale=0.8, noise_scale=1.0,
    ) == pytest.approx(path.joint_tempering_log_weight(score_scale=0.8, noise_scale=1.0))


def test_sums_are_finite_for_a_long_path() -> None:
    path = _path_with_stats(n_steps=256)
    sums = path.stat_sums()
    assert all(
        math.isfinite(v)
        for v in (sums.eps_quadratic, sums.linear, sums.quadratic, sums.noise_dof)
    )

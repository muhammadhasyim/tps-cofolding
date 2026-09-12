"""End-to-end Radon-Nikodym identity for reverse-SDE score tempering.

The batched-statistics fix is only worth anything if the stored ``(L_k, Q_k)``
actually reweight a tempered ensemble back onto the untempered one. With a
*linear* denoiser ``D(x) = a x`` the VE score is exactly ``(a-1)x/sigma^2``, so
the whole chain is analytic and any sign slip, missing ``1/h``, or factor of two
shows up as a biased reweighted mean rather than as a plausible number.

The identity under test is

    W = dP^1 / dP^gamma,    E_{P^gamma}[f W] = E_{P^1}[f],

which is why ``score_tempering_log_weight`` is defined as ``log P^1 / P^gamma``.
The sigma ladder here is deliberately narrow (1.0 -> 0.1): on the production
OF3p ladder ``h_k = sigma_k^2 - sigma_{k+1}^2`` reaches ~10^6 and the weights
have no usable dynamic range, so a well-conditioned ladder is the only way to
test the algebra rather than test floating point.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.evaluation.tps.reverse_sde_kernel import ScoreTemperingReverseSDEKernel
from tps_cofolding.physics.tilt import log_rn_increment_from_lq

N_ATOMS = 3
N_STEPS = 6
N_PATHS = 8192
DENOISER_GAIN = 0.5


def _linear_kernel() -> ScoreTemperingReverseSDEKernel:
    """Contracting linear denoiser on a narrow, well-conditioned sigma ladder."""
    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2, dtype=torch.float64),
        s=torch.zeros(1, 2, dtype=torch.float64),
        z=torch.zeros(1, 2, 2, dtype=torch.float64),
        n_atoms=N_ATOMS,
        sigma_data=1.0,
        s_max=1.0,
        s_min=0.1,
        rho=1.0,
    )

    def _denoise(*, x_noisy, t_hat_noise_level, conditioning):
        del t_hat_noise_level, conditioning
        return DENOISER_GAIN * x_noisy

    keys = [("A", i + 1, "CA") for i in range(N_ATOMS)]
    session = build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=N_ATOMS,
        num_sampling_steps=N_STEPS,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )
    return ScoreTemperingReverseSDEKernel(session, n_steps=N_STEPS)


def _per_walker_log_weight(path, gamma: float) -> torch.Tensor:
    """``log W`` for each walker of a ``(L, B)`` path, summed over steps."""
    increments = log_rn_increment_from_lq(
        path.step_score_linear,
        path.step_score_quadratic,
        scale=float(gamma) - 1.0,
    )
    if increments.ndim == 1:
        return increments.sum().reshape(1)
    return increments.sum(dim=0)


def _terminal_cv(path) -> torch.Tensor:
    """A scalar CV per walker: radius of gyration-like norm of the terminal."""
    terminal = path.trajectory[-1].to(dtype=torch.float64)
    return terminal.pow(2).sum(dim=(-2, -1)).sqrt()


def test_log_weight_is_identically_zero_at_gamma_one() -> None:
    """gamma == 1 is the untempered kernel, so the tilt must vanish exactly."""
    kernel = _linear_kernel()
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=64, score_scale=1.0)

    log_w = _per_walker_log_weight(path, 1.0)
    assert torch.all(log_w == 0.0)

    # The public path accessor short-circuits on gamma == 1 too, but it reduces
    # to one scalar, so it only accepts an already-sliced single-walker path.
    torch.manual_seed(3)
    single = kernel.generate_path(batch_size=1, score_scale=1.0)
    assert single.score_tempering_log_weight(1.0) == 0.0


@pytest.mark.parametrize("gamma", [0.7, 1.0])
def test_reweighted_tempered_ensemble_matches_untempered(gamma: float) -> None:
    """E_{P^gamma}[f W] must equal E_{P^1}[f] within Monte Carlo error."""
    kernel = _linear_kernel()

    torch.manual_seed(20260911)
    reference = kernel.generate_path(batch_size=N_PATHS, score_scale=1.0)
    ref_cv = _terminal_cv(reference)
    ref_mean = float(ref_cv.mean())
    ref_sem = float(ref_cv.std(unbiased=True)) / math.sqrt(N_PATHS)

    torch.manual_seed(777)
    tempered = kernel.generate_path(batch_size=N_PATHS, score_scale=gamma)
    cv = _terminal_cv(tempered)
    log_w = _per_walker_log_weight(tempered, gamma)

    # Self-normalized importance sampling in log space.
    log_w = log_w - log_w.max()
    weights = torch.exp(log_w)
    weight_sum = float(weights.sum())
    est_mean = float((weights * cv).sum() / weight_sum)

    # Kish effective sample size sets the honest error bar; a tilted ensemble
    # has fewer independent samples than rows.
    ess = weight_sum**2 / float((weights * weights).sum())
    assert ess > 0.05 * N_PATHS, f"weights degenerate: ESS/n = {ess / N_PATHS:.3g}"
    weighted_var = float(
        (weights * (cv - est_mean) ** 2).sum() / weight_sum,
    )
    est_sem = math.sqrt(weighted_var / ess)

    tolerance = 4.0 * math.hypot(ref_sem, est_sem)
    assert abs(est_mean - ref_mean) < tolerance, (
        f"gamma={gamma}: reweighted mean {est_mean:.6f} vs reference "
        f"{ref_mean:.6f}, tolerance {tolerance:.6f}, ESS/n={ess / N_PATHS:.3g}"
    )


def test_tempering_actually_shifts_the_ensemble() -> None:
    """Guard against a vacuous pass: gamma=0.7 must move the raw CV mean.

    If the tilt were silently inert, the reweighting test above would pass
    trivially. This pins that the tempered ensemble really is different before
    reweighting, so the agreement afterwards is doing work.
    """
    kernel = _linear_kernel()
    torch.manual_seed(20260911)
    ref_cv = _terminal_cv(kernel.generate_path(batch_size=N_PATHS, score_scale=1.0))
    torch.manual_seed(777)
    hot_cv = _terminal_cv(kernel.generate_path(batch_size=N_PATHS, score_scale=0.7))

    pooled_sem = math.hypot(
        float(ref_cv.std(unbiased=True)) / math.sqrt(N_PATHS),
        float(hot_cv.std(unbiased=True)) / math.sqrt(N_PATHS),
    )
    shift = abs(float(hot_cv.mean()) - float(ref_cv.mean()))
    assert shift > 5.0 * pooled_sem, (
        f"score_scale=0.7 barely moved the ensemble (shift {shift:.4g}, "
        f"pooled sem {pooled_sem:.4g}); the reweighting test would be vacuous"
    )

"""Tilt placement on the real stochastic-Heun core and kernel.

A stored path weight is only worth keeping if it reweights a tempered
ensemble back onto the untempered one. With the exact Gaussian-posterior
denoiser every number below is known, so a rung-dependent Heun map shows up
as a biased reweighted moment rather than as a plausible one.
"""

from __future__ import annotations

import math

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.backends.boltz.stochastic_heun import reverse_sde_velocity
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.physics.tilt import log_rn_increment_from_lq
from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion

N_ATOMS = 3
N_STEPS = 8
N_PATHS = 20000
GAMMA = 0.9
# Soft enough that eight steps resolve the mode and the weights keep a usable
# effective sample size (Q is about 5 per coordinate).
MODE_VARIANCE = 100.0


@pytest.fixture(autouse=True, scope="module")
def _single_thread():
    """Tiny tensors, many calls: intra-op threads only add contention."""
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(threads)


class _Recording(GaussianPosteriorMockDiffusion):
    def __init__(self) -> None:
        super().__init__(mode_variance=MODE_VARIANCE)
        self.seen: list[torch.Tensor] = []

    def preconditioned_network_forward(
        self, noised_atom_coords, sigma, network_condition_kwargs=None,
    ):
        self.seen.append(noised_atom_coords.detach().clone())
        return super().preconditioned_network_forward(
            noised_atom_coords, sigma, network_condition_kwargs,
        )


def _kernel(mock=None, **core_kwargs) -> BoltzHeunKernel:
    if mock is None:
        mock = GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE)
    core = BoltzSamplerCore(
        mock,
        torch.ones(1, N_ATOMS, dtype=torch.float32),
        {},
        multiplicity=1,
        sampling_solver="stochastic_heun",
        **core_kwargs,
    )
    core.build_schedule(N_STEPS)
    core._always_record_score_tempering_stats = True
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def _terminal_moment(path) -> torch.Tensor:
    terminal = path.trajectory[-1].to(dtype=torch.float64)
    centered = terminal - terminal.mean(dim=1, keepdim=True)
    return centered.pow(2).mean(dim=(-2, -1))


def _reweighting_gap(kernel: BoltzHeunKernel) -> tuple[float, float, float]:
    """``(reweighted - reference, tolerance, ESS / n)`` for one second moment."""
    torch.manual_seed(20260929)
    ref = _terminal_moment(kernel.generate_path(batch_size=N_PATHS, score_scale=1.0))
    ref_sem = float(ref.std(unbiased=True)) / math.sqrt(N_PATHS)

    torch.manual_seed(929)
    hot = kernel.generate_path(batch_size=N_PATHS, score_scale=GAMMA)
    moment = _terminal_moment(hot)
    log_w = log_rn_increment_from_lq(
        hot.step_score_linear, hot.step_score_quadratic, scale=GAMMA - 1.0,
    ).sum(dim=0)
    weights = torch.exp(log_w - log_w.max()).to(dtype=torch.float64)
    total = float(weights.sum())
    estimate = float((weights * moment).sum()) / total
    ess = total**2 / float((weights * weights).sum())
    variance = float((weights * (moment - estimate) ** 2).sum()) / total
    tolerance = 4.0 * math.hypot(ref_sem, math.sqrt(variance / ess))
    return estimate - float(ref.mean()), tolerance, ess / N_PATHS


def test_stored_weights_reweight_a_tempered_heun_ensemble_exactly() -> None:
    gap, tolerance, ess = _reweighting_gap(_kernel())
    assert ess > 0.2
    assert abs(gap) < tolerance


def test_legacy_corrector_placement_gives_biased_weights() -> None:
    """The reason the placement changed: this bias is what old runs carry."""
    gap, tolerance, ess = _reweighting_gap(_kernel(tilt_placement="legacy_corrector"))
    assert ess > 0.2
    assert gap > tolerance


def test_tempering_moves_the_raw_ensemble() -> None:
    """Guards the two tests above against passing on an inert tilt."""
    kernel = _kernel()
    torch.manual_seed(1)
    cold = _terminal_moment(kernel.generate_path(batch_size=4000, score_scale=1.0))
    torch.manual_seed(2)
    hot = _terminal_moment(kernel.generate_path(batch_size=4000, score_scale=GAMMA))
    assert float(hot.mean()) > 1.1 * float(cold.mean())


@pytest.mark.parametrize(("gamma", "c"), [(0.9, 1.0), (0.9, 1.2), (1.0, 1.3)])
def test_replaying_stored_noise_reproduces_the_path(gamma: float, c: float) -> None:
    kernel = _kernel()
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=4, score_scale=gamma, noise_scale=c)
    replay = kernel.generate_suffix(
        path.trajectory[0],
        0,
        score_scale=gamma,
        noise_scale=c,
        step_eps_override=[path.step_eps[k] for k in range(N_STEPS)],
    )
    assert torch.allclose(replay.trajectory, path.trajectory, atol=1e-4, rtol=1e-5)
    assert torch.allclose(replay.step_eps, path.step_eps, atol=1e-5, rtol=1e-5)


def test_untempered_paths_do_not_depend_on_the_placement() -> None:
    paths = []
    for placement in ("innovation", "legacy_corrector"):
        kernel = _kernel(tilt_placement=placement)
        torch.manual_seed(7)
        paths.append(kernel.generate_path(batch_size=3, score_scale=1.0))
    assert torch.equal(paths[0].trajectory, paths[1].trajectory)
    assert torch.equal(paths[0].step_eps, paths[1].step_eps)


def test_core_feeds_the_tilted_innovation_to_the_second_denoiser_call() -> None:
    mock = _Recording()
    kernel = _kernel(mock)
    core = kernel.core
    torch.manual_seed(11)
    x0 = torch.randn(1, N_ATOMS, 3)
    x0 = x0 - x0.mean(dim=1, keepdim=True)
    mock.seen.clear()
    _x_next, eps, _r, _t, _meta, *_ = core.single_forward_step_deterministic_identity(
        x0, 1, score_scale=0.8, schedule_power=0.0,
    )
    sch = core.schedule[1]
    h = float(sch.sigma_t) - float(sch.sigma_tm)
    first, second = mock.seen
    v0 = reverse_sde_velocity(
        first, mock.preconditioned_network_forward(first, float(sch.sigma_tm)),
        float(sch.sigma_tm),
    )
    mock.seen.clear()
    expected = first + h * v0 + (0.8 - 1.0) * h * v0 + eps
    assert torch.allclose(second, expected, atol=1e-4)


def test_unknown_placement_is_rejected() -> None:
    with pytest.raises(ValueError, match="tilt_placement"):
        _kernel(tilt_placement="sideways")


def _guided_step(kernel: BoltzHeunKernel, mock: _Recording, guide_value: float):
    torch.manual_seed(13)
    x0 = torch.randn(2, N_ATOMS, 3)
    x0 = x0 - x0.mean(dim=1, keepdim=True)
    mock.seen.clear()
    traj, eps_list, _r, _t, meta = kernel.generate_segment(
        x0, 1, 2,
        score_scale=0.8,
        guide_fn=lambda x, _step: guide_value * torch.ones_like(x),
    )
    first, second = mock.seen
    mock.seen.clear()
    return x0, first, second, traj, eps_list, meta


def test_guided_segment_pushes_tilt_and_guide_through_the_predictor() -> None:
    mock = _Recording()
    kernel = _kernel(mock)
    _x0, first, second, _traj, eps_list, _meta = _guided_step(kernel, mock, 0.05)
    sch = kernel.core.schedule[1]
    h = float(sch.sigma_t) - float(sch.sigma_tm)
    v0 = reverse_sde_velocity(
        first, mock.preconditioned_network_forward(first, float(sch.sigma_tm)),
        float(sch.sigma_tm),
    )
    mock.seen.clear()
    expected = first + h * v0 + (0.8 - 1.0) * h * v0 + 0.05 + eps_list[0]
    assert torch.allclose(second, expected, atol=1e-4)


def test_guided_segment_keeps_the_legacy_placement_when_asked() -> None:
    mock = _Recording()
    kernel = _kernel(mock, tilt_placement="legacy_corrector")
    _x0, first, second, _traj, eps_list, _meta = _guided_step(kernel, mock, 0.05)
    sch = kernel.core.schedule[1]
    h = float(sch.sigma_t) - float(sch.sigma_tm)
    v0 = reverse_sde_velocity(
        first, mock.preconditioned_network_forward(first, float(sch.sigma_tm)),
        float(sch.sigma_tm),
    )
    mock.seen.clear()
    assert torch.allclose(second, first + h * v0 + 0.05 + eps_list[0], atol=1e-4)


@pytest.mark.parametrize("placement", ["innovation", "legacy_corrector"])
def test_zero_guide_matches_the_unguided_step(placement: str) -> None:
    mock = _Recording()
    kernel = _kernel(mock, tilt_placement=placement)
    x0, _first, _second, traj, eps_list, meta = _guided_step(kernel, mock, 0.0)
    plain_traj, _eps, _r, _t, plain_meta = kernel.generate_segment(
        x0, 1, 2, score_scale=0.8, eps_overrides=[eps_list[0]],
    )
    assert torch.allclose(traj[-1], plain_traj[-1], atol=1e-5)
    assert torch.allclose(
        torch.as_tensor(meta[0]["score_linear"], dtype=torch.float64),
        torch.as_tensor(plain_meta[0]["score_linear"], dtype=torch.float64),
        atol=1e-6,
    )
    assert float(torch.as_tensor(meta[0]["guide_log_rn"]).abs().max()) == 0.0

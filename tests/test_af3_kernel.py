"""Algorithm 18 paths through the kernel: replay, cost, holder conversion, OF3p parity."""

from __future__ import annotations

import math

import pytest
import torch

from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion, ShrinkingMockDiffusion
from tests.test_af3_step import _legacy_churn_euler_step
from tps_cofolding.evaluation.nfe_accounting import get_nfe_counter, reset_nfe_counter
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.pcn import rung_base_draws

N_STEPS = 6


def _boltz_kernel(diffusion=None, *, n_atoms=6, padded=1, alignment=False, direction=None, record=False, always_direction=True):
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

    diffusion = diffusion or ShrinkingMockDiffusion()
    diffusion.alignment_reverse_diff = alignment
    mask = torch.ones(1, n_atoms)
    if padded:
        mask[0, n_atoms - padded:] = 0.0
    core = BoltzSamplerCore(diffusion, mask, {}, multiplicity=1, sampling_solver="af3", record_tilt_direction=record)
    core.build_schedule(N_STEPS)
    core.always_direction = always_direction
    if direction is not None:
        core.tempering_direction = direction
    return BoltzHeunKernel(core, n_steps=N_STEPS, schedule_power=0.0)


def test_a_path_replays_step_by_step_through_the_frozen_churn_branch() -> None:
    kernel = _boltz_kernel()
    core = kernel.core
    torch.manual_seed(3)
    path = kernel.generate_path(batch_size=2)
    assert path.step_rot is not None and not path.step_aug_identity
    x = path.trajectory[0]
    for k in range(N_STEPS):
        x, _stats, _logw, _c = _legacy_churn_euler_step(
            core, x, k, eps=path.step_eps[k], rot=path.step_rot[k], trans=path.step_trans[k],
            noise_scale=1.0, score_scale=1.0, gate=1.0 if k > 0 else 0.0,
        )
        assert torch.equal(x, path.trajectory[k + 1]), k


def test_an_untempered_ladder_costs_one_denoiser_call_per_step() -> None:
    kernel = _boltz_kernel(always_direction=False)
    reset_nfe_counter()
    path = kernel.generate_path(batch_size=3)
    assert get_nfe_counter() == 3 * N_STEPS
    assert float(path.step_score_quadratic.abs().sum()) == 0.0
    assert float(path.step_eps_quadratic[:-1].sum()) > 0.0


def test_pre_noise_score_direction_costs_one_extra_call_per_noisy_step() -> None:
    kernel = _boltz_kernel(direction="pre_noise_score")
    noisy = sum(1 for s in kernel.core.schedule if s.noise_var > 0.0)
    reset_nfe_counter()
    kernel.generate_path(batch_size=3, score_scale=0.9)
    assert get_nfe_counter() == 3 * (N_STEPS + noisy)


@pytest.mark.parametrize("alignment", [False, True])
def test_stored_draws_and_augmentations_replay_a_suffix(alignment: bool) -> None:
    kernel = _boltz_kernel(alignment=alignment)
    torch.manual_seed(11)
    path = kernel.generate_path(batch_size=2)
    k = 2
    replay = kernel.generate_suffix(
        path.trajectory[k], k,
        step_eps_override=[path.step_eps[i] for i in range(k, N_STEPS)],
        step_aug_override=[(path.step_rot[i], path.step_trans[i]) for i in range(k, N_STEPS)],
    )
    if alignment:
        scale = float(path.trajectory.abs().max())
        assert torch.allclose(replay.trajectory, path.trajectory[k:], atol=1e-5 * scale)
    else:
        assert torch.equal(replay.trajectory, path.trajectory[k:])
    assert torch.equal(replay.step_rot, path.step_rot[k:])


def test_without_augmentation_replay_the_suffix_is_another_path() -> None:
    kernel = _boltz_kernel()
    torch.manual_seed(11)
    path = kernel.generate_path(batch_size=2)
    other = kernel.generate_suffix(
        path.trajectory[2], 2, step_eps_override=[path.step_eps[i] for i in range(2, N_STEPS)],
    )
    assert not torch.allclose(other.trajectory[-1], path.trajectory[-1])


def test_prefix_velocity_reconstruction_replays_a_tilted_suffix() -> None:
    kernel = _boltz_kernel(GaussianPosteriorMockDiffusion(mode_variance=4.0), padded=0, direction="prefix_velocity", record=True)
    kernel.core.diffusion.gamma_0 = 0.8
    kernel.core.build_schedule(N_STEPS)
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=3, score_scale=0.85)
    assert path.step_tilt_dir is not None
    assert float(path.step_tilt_dir[1].abs().sum()) > 0.0  # d_1 uses u_0
    k = 2
    with pytest.raises(ValueError, match="prefix_velocity"):
        kernel.generate_suffix(path.trajectory[k], k, score_scale=0.85, step_eps_override=[path.step_eps[i] for i in range(k, N_STEPS)])
    velocity = kernel.prefix_velocity(path, k)
    replay = kernel.generate_suffix(
        path.trajectory[k], k, score_scale=0.85,
        step_eps_override=[path.step_eps[i] for i in range(k, N_STEPS)],
        step_aug_override=[(path.step_rot[i], path.step_trans[i]) for i in range(k, N_STEPS)],
        prefix_velocity=velocity,
    )
    scale = float(path.trajectory.abs().max())
    assert torch.allclose(replay.trajectory, path.trajectory[k:], atol=1e-5 * scale)
    assert torch.allclose(replay.step_tilt_dir, path.step_tilt_dir[k:], atol=1e-5 * scale)


def test_prefix_velocity_is_none_at_the_start_and_after_a_deterministic_step() -> None:
    kernel = _boltz_kernel(record=True)
    torch.manual_seed(1)
    path = kernel.generate_path(batch_size=1)
    assert kernel.prefix_velocity(path, 0) is None
    last = N_STEPS
    assert kernel.core.schedule[last - 1].noise_var == 0.0
    assert kernel.prefix_velocity(path, last) is not None  # the tail has a velocity too; the segment just never tilts along it


@pytest.mark.parametrize(
    ("born", "holder"),
    [((0.9, 1.0), (1.0, 1.0)), ((1.0, 1.0), (0.8, 1.0)), ((0.9, 1.2), (0.85, 1.0)), ((1.0, 1.2), (1.0 / 1.44, 1.2))],
)
def test_converted_draws_replay_the_same_path_on_the_holder_rung(born, holder) -> None:
    kernel = _boltz_kernel(GaussianPosteriorMockDiffusion(mode_variance=4.0), padded=0, direction="prefix_velocity", record=True)
    kernel.core.diffusion.gamma_0 = 0.8
    kernel.core.build_schedule(N_STEPS)
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=3, score_scale=born[0], noise_scale=born[1])
    gamma, c = holder
    draws = rung_base_draws(path, shift=c * c * gamma - 1.0, noise_scale=c)
    replay = kernel.generate_suffix(
        path.trajectory[0], 0, score_scale=gamma, noise_scale=c,
        step_eps_override=[draws[k] for k in range(N_STEPS)],
        step_aug_override=[(path.step_rot[k], path.step_trans[k]) for k in range(N_STEPS)],
    )
    scale = float(path.trajectory.abs().max())
    assert torch.allclose(replay.trajectory, path.trajectory, atol=2e-5 * scale)


def test_recorded_statistics_give_the_exact_gaussian_ratio_between_rungs() -> None:
    """log W between two rungs from (L, Q, E, D) equals the brute-force Gaussian ratio."""
    from tps_cofolding.physics.tilt import drift_shift_scale

    kernel = _boltz_kernel(GaussianPosteriorMockDiffusion(mode_variance=4.0), padded=0, direction="prefix_velocity", record=True)
    kernel.core.diffusion.gamma_0 = 0.8
    kernel.core.build_schedule(N_STEPS)
    torch.manual_seed(9)
    born = (0.9, 1.1)
    path = kernel.generate_path(batch_size=1, score_scale=born[0], noise_scale=born[1])
    target = (1.0, 1.0)
    got = path.joint_tempering_log_weight(score_scale=target[0], noise_scale=target[1]) - path.joint_tempering_log_weight(
        score_scale=born[0], noise_scale=born[1],
    )
    # brute force: realised innovation r = c_b eps + s_b d on each noisy step
    s_b = drift_shift_scale(score_scale=born[0], noise_scale=born[1])
    s_t = drift_shift_scale(score_scale=target[0], noise_scale=target[1])
    total = torch.zeros(1, dtype=torch.float64)
    for k in range(N_STEPS):
        h = float(path.step_noise_var[k])
        if h <= 0.0:
            continue
        r = born[1] * path.step_eps[k] + s_b * path.step_tilt_dir[k]
        d = path.step_tilt_dir[k]
        dof = 3.0 * path.step_eps[k].shape[1]

        def logn(c, s):
            mean = s * d
            return -0.5 * ((r - mean) ** 2).sum(dim=(-2, -1)).double() / (c * c * h) - dof * math.log(c)

        total += logn(target[1], s_t) - logn(born[1], s_b)
    # TPSPath weights are log p_base / p_rung, the reciprocal of the density ratio above
    assert math.isclose(float(got), -float(total), abs_tol=1e-3, rel_tol=1e-4)


def test_replay_takes_the_prefix_velocity_from_the_stored_direction_without_a_denoiser_call() -> None:
    """A path that recorded ``d_k`` carries ``u_{k-1}`` on its real atoms: no call, no reproducibility check.

    On the GPU the compiled bf16 denoiser does not reproduce its own output to
    1e-4 of the coordinates, so the replayed step that the recomputation
    checked against the stored frame failed on every composite cell.
    """
    from tps_cofolding.evaluation.tps.af3_replay import af3_replay_for_replicas

    kernel = _boltz_kernel(GaussianPosteriorMockDiffusion(mode_variance=4.0), padded=1, direction="prefix_velocity", record=True)
    kernel.core.diffusion.gamma_0 = 0.8
    kernel.core.build_schedule(N_STEPS)
    torch.manual_seed(5)
    path = kernel.generate_path(batch_size=3, score_scale=0.85)
    k = 2
    expected = kernel.generate_suffix(
        path.trajectory[k], k, score_scale=0.85,
        step_eps_override=[path.step_eps[i] for i in range(k, N_STEPS)],
        step_aug_override=[(path.step_rot[i], path.step_trans[i]) for i in range(k, N_STEPS)],
        prefix_velocity=kernel.prefix_velocity(path, k),
    )
    scale = float(path.trajectory.abs().max())
    assert torch.allclose(expected.trajectory, path.trajectory[k:], atol=1e-5 * scale)

    # The denoiser now forgets what it did: a recomputation could not pass the check.
    original = kernel.core._call_denoiser

    def irreproducible(x, sigma, *, batch_size):
        return original(x, sigma, batch_size=batch_size) + 0.3

    kernel.core._call_denoiser = irreproducible
    reset_nfe_counter()
    replay = af3_replay_for_replicas(kernel, [path], k, score_scale=0.85)
    assert get_nfe_counter() == 0
    kernel.core._call_denoiser = original
    suffix = kernel.generate_suffix(
        path.trajectory[k], k, score_scale=0.85,
        step_eps_override=[path.step_eps[i] for i in range(k, N_STEPS)],
        **replay,
    )
    assert torch.allclose(suffix.trajectory, path.trajectory[k:], atol=1e-5 * scale)
    assert torch.allclose(suffix.step_tilt_dir, path.step_tilt_dir[k:], atol=1e-5 * scale)

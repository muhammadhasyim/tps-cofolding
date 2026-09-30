"""The OF3p core runs the same Algorithm 18 step as the Boltz core."""

from __future__ import annotations

import pytest
import torch

from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning, OF3pSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel

N_STEPS = 6
MODE_VARIANCE = 4.0


def _posterior_denoise_net(x_noisy, t_hat_noise_level, conditioning):
    """``D(x, sigma) = x a / (a + sigma^2)``, OF3 call convention."""
    sig = t_hat_noise_level.reshape(-1, 1, 1).to(x_noisy.dtype)
    return x_noisy * (MODE_VARIANCE / (MODE_VARIANCE + sig * sig))


def _of3p_core(n_atoms=5, *, sigma_min=0.01, sigma_max=10.0):
    cond = OF3pConditioning(
        batch={}, s_inputs=torch.zeros(1), s=torch.zeros(1), z=torch.zeros(1), n_atoms=n_atoms,
        s_min=sigma_min, s_max=sigma_max,
    )
    core = OF3pSamplerCore(denoise_net=_posterior_denoise_net, conditioning=cond, multiplicity=1, num_sampling_steps=N_STEPS)
    core.build_schedule(N_STEPS)
    return core


def _boltz_core(n_atoms=5):
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

    diffusion = GaussianPosteriorMockDiffusion(mode_variance=MODE_VARIANCE)
    diffusion.gamma_0 = 0.8
    core = BoltzSamplerCore(diffusion, torch.ones(1, n_atoms), {}, multiplicity=1, sampling_solver="af3")
    core.build_schedule(N_STEPS)
    return core


def test_of3p_core_exposes_the_algorithm_18_params_without_alignment() -> None:
    core = _of3p_core()
    p = core.af3_params
    assert (p.gamma_0, p.gamma_min, p.lambda_, p.eta, p.rho, p.sigma_data) == (0.8, 1.0, 1.003, 1.5, 7.0, 16.0)
    assert p.align_to_denoised is False
    assert core.schedule[0].sigma_tm == pytest.approx(float(core._schedule[0]))
    assert core.schedule[-1].sigma_t == 0.0
    assert core.schedule[0].noise_var == pytest.approx(1.003**2 * ((1.8 * core.schedule[0].sigma_tm) ** 2 - core.schedule[0].sigma_tm**2))


def test_of3p_kernel_stores_noise_augmentation_and_statistics() -> None:
    from tps_cofolding.backends.of3p.kernel import OF3pEvalSession, OF3pKernel
    from tps_cofolding.backends.base import CofoldBackendCapability

    core = _of3p_core()
    session = OF3pEvalSession(core=core, capability=CofoldBackendCapability(name="of3p", n_atoms=5, has_explicit_hydrogens=False), n_atoms=5)
    kernel = OF3pKernel(session, n_steps=N_STEPS)
    torch.manual_seed(2)
    path = kernel.generate_path(batch_size=2)
    assert path.trajectory.shape == (N_STEPS + 1, 2, 5, 3)
    assert path.step_eps is not None and path.step_rot is not None and not path.step_aug_identity
    assert path.step_eps_quadratic is not None and path.step_noise_dof is not None
    assert torch.equal(path.step_noise_dof[0], torch.full((2,), 15.0))
    # every step draws a new frame: rotations proper, translations stored
    assert torch.allclose(torch.linalg.det(path.step_rot[-1]), torch.ones(2), atol=1e-5)
    assert path.step_trans.shape == (N_STEPS, 2, 1, 3)


def test_same_denoiser_same_draws_same_path_on_both_backends() -> None:
    """The one-implementation test: Boltz adapter (alignment off) == OF3p adapter."""
    boltz = _boltz_core()
    of3p = _of3p_core()
    # same sigma ladder (the Boltz float32 one) on both cores
    ladder = boltz.diffusion.sample_schedule(N_STEPS).detach().cpu().tolist()
    of3p.set_sigma_ladder(ladder)
    assert [s.noise_var for s in of3p.schedule] == [s.noise_var for s in boltz.schedule]
    kb = BoltzHeunKernel(boltz, n_steps=N_STEPS, schedule_power=0.0)
    from tps_cofolding.evaluation.tps.af3_kernel import AF3Kernel

    ko = AF3Kernel(of3p, n_steps=N_STEPS)
    torch.manual_seed(4)
    pb = kb.generate_path(batch_size=2, score_scale=0.9)
    po = ko.generate_suffix(
        pb.trajectory[0], 0, score_scale=0.9,
        step_eps_override=[pb.step_eps[k] for k in range(N_STEPS)],
        step_aug_override=[(pb.step_rot[k], pb.step_trans[k]) for k in range(N_STEPS)],
    )
    assert torch.allclose(po.trajectory, pb.trajectory, atol=1e-5 * float(pb.trajectory.abs().max()))
    assert torch.allclose(po.step_score_quadratic, pb.step_score_quadratic, rtol=1e-5, atol=1e-6)
    assert torch.allclose(po.step_eps_quadratic, pb.step_eps_quadratic, rtol=1e-5, atol=1e-6)


def test_of3p_atom_mask_comes_from_the_batch_when_present() -> None:
    cond = OF3pConditioning(
        batch={"atom_mask": torch.tensor([[1.0, 1.0, 1.0, 0.0, 0.0]])},
        s_inputs=torch.zeros(1), s=torch.zeros(1), z=torch.zeros(1), n_atoms=5,
    )
    core = OF3pSamplerCore(denoise_net=_posterior_denoise_net, conditioning=cond, multiplicity=1, num_sampling_steps=N_STEPS)
    core.build_schedule(N_STEPS)
    mask, mask_3, count = core._mask_terms(torch.device("cpu"), torch.float32)
    assert mask.shape == (1, 5) and float(mask.sum()) == 3.0 and float(count.reshape(-1)[0]) == 3.0
    from tps_cofolding.evaluation.tps.af3_kernel import AF3Kernel

    path = AF3Kernel(core, n_steps=N_STEPS).generate_path(batch_size=1)
    assert float(path.step_noise_dof[0]) == 9.0
    # padded rows carry no statistics; like the Boltz core, stored frames do not zero them
    assert float(path.step_eps_quadratic[0]) > 0.0


def test_of3p_integrator_defaults_to_af3_and_keeps_the_legacy_aliases() -> None:
    from tps_cofolding.evaluation.tps.studies._kernel_build import resolve_of3p_integrator

    assert resolve_of3p_integrator({}) == "af3"
    for alias in ("af3", "AF3", "algorithm18", "alg18", "native"):
        assert resolve_of3p_integrator({"rollout": {"integrator": alias}}) == "af3"
    for alias in ("euler", "reverse_sde", "reverse_sde_euler"):
        assert resolve_of3p_integrator({"rollout": {"integrator": alias}}) == "reverse_sde_euler"
    with pytest.raises(ValueError, match="stochastic_heun"):
        resolve_of3p_integrator({"rollout": {"integrator": "stochastic_heun"}})


def test_factory_builds_the_af3_kernel_for_of3p_unless_reverse_sde_is_asked() -> None:
    from tps_cofolding.backends.factory import build_tps_kernel_from_session
    from tps_cofolding.backends.of3p.kernel import OF3pEvalSession, OF3pKernel
    from tps_cofolding.backends.base import CofoldBackendCapability
    from tps_cofolding.evaluation.tps.reverse_sde_kernel import ScoreTemperingReverseSDEKernel

    core = _of3p_core()
    keys = [("A", i, "CA") for i in range(5)]
    session = OF3pEvalSession(
        core=core, capability=CofoldBackendCapability(name="of3p", n_atoms=5, has_explicit_hydrogens=False),
        n_atoms=5, backend_atom_keys=keys, boltz_atom_keys=keys,
    )
    kernel = build_tps_kernel_from_session(session, "of3p", n_sde_steps=N_STEPS)
    inner = getattr(kernel, "inner", kernel)
    assert isinstance(inner, OF3pKernel)
    session.use_reverse_sde = True
    kernel = build_tps_kernel_from_session(session, "of3p", n_sde_steps=N_STEPS)
    inner = getattr(kernel, "inner", kernel)
    assert isinstance(inner, ScoreTemperingReverseSDEKernel)

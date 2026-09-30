"""One Algorithm 18 step: parity with the churn Euler branch, tail, directions, statistics.

``_legacy_churn_euler_step`` is a frozen transcription of the pre-refactor
euler branch of ``BoltzSamplerCore._single_forward_step_core`` (the sampler
the Boltz-2 iid/OPES arms ran). It is the golden reference: the shared step
must reproduce it bitwise for the same draws.
"""

from __future__ import annotations

import math
from math import log, sqrt

import pytest
import torch

from tests.mock_boltz_diffusion import GaussianPosteriorMockDiffusion, ShrinkingMockDiffusion
from tps_cofolding.physics.tilt import drift_shift_scale


def _legacy_churn_euler_step(core, x_in, step_idx, *, eps, rot, trans, noise_scale, score_scale, gate):
    """Frozen copy of the pre-refactor branch (gpu_core.py 1033-1195, pre_noise_score)."""
    from boltz.model.loss.diffusionv2 import weighted_rigid_align

    sch = core.schedule[step_idx]
    b = x_in.shape[0]
    x, center_mean = core._center_and_com(x_in)
    x = torch.baddbmm(trans, x, rot)
    noise_var = sch.noise_var
    mask, mask_3 = core._step_mask(b, x.device, x.dtype)
    c = float(noise_scale)
    base_eps = eps
    gamma = float(score_scale)
    shift = drift_shift_scale(score_scale=gamma, noise_scale=c)
    actual_eps = base_eps
    if c != 1.0 and noise_var > 0.0:
        actual_eps = base_eps + (c - 1.0) * mask_3 * base_eps
    stats = {}
    log_w_k = 0.0
    if noise_var > 0.0:
        sigma_tm = float(sch.sigma_tm)
        denoised_pre = core._call_denoiser(x, sch.sigma_tm, batch_size=b)
        sig_sq = max(sigma_tm * sigma_tm, 1e-12)
        score = ((denoised_pre - x) / sig_sq) * mask_3
        d_k = float(gate) * float(noise_var) * score
        if abs(float(shift)) > 1e-15:
            actual_eps = actual_eps + float(shift) * d_k
        h_safe = max(float(noise_var), 1e-12)
        r_k = actual_eps * mask_3
        stats["score_linear"] = (r_k * d_k).sum(dim=(-2, -1)) / h_safe
        stats["score_quadratic"] = (d_k * d_k).sum(dim=(-2, -1)) / h_safe
        stats["eps_quadratic"] = (r_k * r_k).sum(dim=(-2, -1)) / h_safe
        stats["noise_dof"] = 3.0 * mask.sum(dim=-1).to(dtype=r_k.dtype)
        stats["d_k"] = d_k
        if c != 1.0:
            log_w_k = stats["noise_dof"] * log(c) + 0.5 * (1.0 / (c * c) - 1.0) * stats["eps_quadratic"]
    x_noisy = x + actual_eps
    t_hat = sch.t_hat
    denoised = core._call_denoiser(x_noisy, t_hat, batch_size=b)
    if core.diffusion.alignment_reverse_diff:
        x_noisy = weighted_rigid_align(
            x_noisy.float(), denoised.float(), core.atom_mask.float(), core.atom_mask.float(),
        ).to(denoised)
    sig = torch.tensor(float(t_hat), device=x.device, dtype=x.dtype).reshape(()).clamp(min=1e-12)
    x_next = x_noisy + core.diffusion.step_scale * (sch.sigma_t - t_hat) * ((x_noisy - denoised) / sig)
    return x_next, stats, log_w_k, center_mean


def _core(diffusion, *, n_steps=6, n_atoms=7, padded=1, alignment=False):
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

    diffusion.alignment_reverse_diff = alignment
    mask = torch.ones(1, n_atoms)
    if padded:
        mask[0, n_atoms - padded:] = 0.0
    core = BoltzSamplerCore(diffusion, mask, {}, multiplicity=1, sampling_solver="euler")
    core.build_schedule(n_steps)
    core._always_record_score_tempering_stats = True
    return core


def _inputs(core, b=3, seed=11):
    g = torch.Generator().manual_seed(seed)
    n = core.atom_mask.shape[1]
    x = torch.randn(b, n, 3, generator=g) * 40.0
    x = x * core.atom_mask.unsqueeze(-1)
    from tps_cofolding.backends.af3.augmentation import sample_se3_augmentation

    torch.manual_seed(seed)
    rot, trans = sample_se3_augmentation(b, device=x.device, dtype=x.dtype)
    return x, rot, trans


def _run_af3(core, x, k, *, eps, rot, trans, noise_scale, score_scale, gate=1.0, direction="pre_noise_score", prev_velocity=None, need_direction=True, record_tilt=False):
    from tps_cofolding.backends.af3.step import af3_step

    mask, mask_3, count = core._mask_terms(x.device, x.dtype)
    return af3_step(
        x,
        core.schedule[k],
        params=core.af3_params,
        denoise=lambda state, sigma: core._call_denoiser(state, sigma, batch_size=int(state.shape[0])),
        mask=mask.expand(x.shape[0], -1),
        mask_3=mask.expand(x.shape[0], -1).unsqueeze(-1),
        count=count,
        rotation=rot,
        translation=trans,
        base_eps=eps,
        noise_scale=noise_scale,
        score_scale=score_scale,
        gate=gate,
        direction=direction,
        prev_velocity=prev_velocity,
        need_direction=need_direction,
        record_tilt=record_tilt,
    )


@pytest.mark.parametrize("alignment", [False, True])
@pytest.mark.parametrize("gamma,c", [(1.0, 1.0), (0.9, 1.0), (1.0 / 1.44, 1.2), (0.9, 1.2)])
def test_step_matches_the_legacy_churn_euler_branch(alignment: bool, gamma: float, c: float) -> None:
    core = _core(ShrinkingMockDiffusion(), alignment=alignment)
    x, rot, trans = _inputs(core)
    k = 1
    eps = torch.randn_like(x) * sqrt(core.schedule[k].noise_var)
    x_ref, stats_ref, logw_ref, centre_ref = _legacy_churn_euler_step(
        core, x, k, eps=eps, rot=rot, trans=trans, noise_scale=c, score_scale=gamma, gate=1.0,
    )
    got = _run_af3(core, x, k, eps=eps, rot=rot, trans=trans, noise_scale=c, score_scale=gamma)
    close = (lambda a, b: torch.allclose(a, b, atol=1e-6, rtol=0.0)) if alignment else torch.equal
    assert close(got.x_next, x_ref)
    assert torch.equal(got.base_eps, eps)
    assert torch.equal(got.centre, centre_ref)
    for key in ("score_linear", "score_quadratic", "eps_quadratic", "noise_dof"):
        assert torch.equal(got.meta[key], stats_ref[key]), key
    if c == 1.0:
        assert got.meta["log_w_k"] == 0.0
    else:
        assert torch.equal(got.meta["log_w_k"], logw_ref)
    assert got.meta["noise_var"] == core.schedule[k].noise_var
    assert got.meta["step_scale"] == 1.5
    assert got.meta["sampling_solver"] == "af3"


def test_tail_step_is_deterministic_and_records_zero_statistics() -> None:
    core = _core(ShrinkingMockDiffusion(), n_steps=40)
    x, rot, trans = _inputs(core)
    k = len(core.schedule) - 2
    assert core.schedule[k].noise_var == 0.0
    got = _run_af3(core, x, k, eps=None, rot=rot, trans=trans, noise_scale=1.2, score_scale=0.9, record_tilt=True)
    assert torch.equal(got.base_eps, torch.zeros_like(x))
    for key in ("score_linear", "score_quadratic", "eps_quadratic", "noise_dof"):
        assert float(got.meta[key]) == 0.0
    assert got.meta["log_w_k"] == 0.0
    assert "tilt_dir" not in got.meta
    assert got.meta["tempered"] is False
    again = _run_af3(core, x, k, eps=None, rot=rot, trans=trans, noise_scale=1.2, score_scale=0.9)
    assert torch.equal(got.x_next, again.x_next)


def test_prefix_velocity_direction_uses_no_extra_denoiser_call() -> None:
    from tps_cofolding.evaluation.nfe_accounting import get_nfe_counter, reset_nfe_counter

    core = _core(GaussianPosteriorMockDiffusion(mode_variance=4.0), padded=0)
    core.diffusion.gamma_0 = 0.8
    core.build_schedule(6)
    x, rot, trans = _inputs(core)
    k = 1
    prev = torch.randn_like(x)
    reset_nfe_counter()
    got = _run_af3(
        core, x, k, eps=None, rot=rot, trans=trans, noise_scale=1.0, score_scale=0.8,
        direction="prefix_velocity", prev_velocity=prev, record_tilt=True,
    )
    assert get_nfe_counter() == x.shape[0]
    sch = core.schedule[k]
    expected = float(sch.noise_var) * torch.bmm(prev, rot)
    assert torch.allclose(got.meta["tilt_dir"], expected)
    reset_nfe_counter()
    _run_af3(core, x, k, eps=None, rot=rot, trans=trans, noise_scale=1.0, score_scale=0.8, direction="pre_noise_score")
    assert get_nfe_counter() == 2 * x.shape[0]


def test_untempered_step_needs_no_direction_and_no_extra_call() -> None:
    from tps_cofolding.evaluation.nfe_accounting import get_nfe_counter, reset_nfe_counter

    core = _core(ShrinkingMockDiffusion())
    x, rot, trans = _inputs(core)
    reset_nfe_counter()
    got = _run_af3(core, x, 1, eps=None, rot=rot, trans=trans, noise_scale=1.0, score_scale=1.0, need_direction=False)
    assert get_nfe_counter() == x.shape[0]
    assert float(got.meta["score_quadratic"].sum()) == 0.0
    assert float(got.meta["eps_quadratic"].sum()) > 0.0  # the noise read stays free


def test_velocity_for_the_next_step_and_thermometer_statistics() -> None:
    core = _core(GaussianPosteriorMockDiffusion(mode_variance=4.0), padded=0)
    core.diffusion.gamma_0 = 0.8
    core.build_schedule(6)
    x, rot, trans = _inputs(core)
    got = _run_af3(core, x, 1, eps=None, rot=rot, trans=trans, noise_scale=1.0, score_scale=1.0)
    t_hat = core.schedule[1].t_hat
    assert torch.allclose(got.velocity, (got.denoised - got.x_noisy) / (t_hat * t_hat))
    assert got.meta["shell_quadratic"].shape == (x.shape[0],)
    assert torch.isfinite(got.meta["shell_quadratic"]).all()
    assert torch.isfinite(got.meta["virial"]).all()
    tail = _run_af3(core, x, 4, eps=None, rot=rot, trans=trans, noise_scale=1.0, score_scale=1.0)
    assert core.schedule[4].noise_var == 0.0
    assert math.isnan(float(tail.meta["shell_quadratic"][0]))
    assert torch.isfinite(tail.meta["virial"]).all()


def test_a_fractional_gate_scales_the_recorded_direction() -> None:
    core = _core(ShrinkingMockDiffusion())
    x, rot, trans = _inputs(core)
    eps = torch.randn_like(x)
    full = _run_af3(core, x, 1, eps=eps, rot=rot, trans=trans, noise_scale=1.2, score_scale=0.9, gate=1.0, record_tilt=True)
    half = _run_af3(core, x, 1, eps=eps, rot=rot, trans=trans, noise_scale=1.2, score_scale=0.9, gate=0.5, record_tilt=True)
    assert torch.allclose(half.meta["tilt_dir"], 0.5 * full.meta["tilt_dir"])
    assert torch.allclose(half.meta["score_quadratic"], 0.25 * full.meta["score_quadratic"])
    assert torch.allclose(half.meta["shell_quadratic"], full.meta["shell_quadratic"])


def test_record_tilt_stores_direction_shift_and_scale() -> None:
    core = _core(ShrinkingMockDiffusion())
    x, rot, trans = _inputs(core)
    got = _run_af3(core, x, 1, eps=None, rot=rot, trans=trans, noise_scale=1.2, score_scale=0.9, record_tilt=True)
    assert got.meta["tilt_dir"].shape == x.shape
    assert torch.allclose(got.meta["tilt_shift"], torch.full((3,), 1.44 * 0.9 - 1.0))
    assert torch.allclose(got.meta["noise_scale"], torch.full((3,), 1.2))

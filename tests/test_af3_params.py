"""The shared Algorithm 18 schedule and augmentation reproduce the Boltz ones."""

from __future__ import annotations

import math

import pytest
import torch

from tests.mock_boltz_diffusion import MockDiffusion


def _boltz_core(n_steps: int, *, n_atoms: int = 5):
    from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore

    diffusion = MockDiffusion()
    core = BoltzSamplerCore(diffusion, torch.ones(1, n_atoms), {}, multiplicity=1)
    core.build_schedule(n_steps)
    return core


def test_params_from_boltz_diffusion_take_the_native_details() -> None:
    from tps_cofolding.backends.af3.params import AF3Params

    params = AF3Params.from_boltz_diffusion(MockDiffusion())
    assert params.gamma_0 == 0.8
    assert params.gamma_min == 1.0
    assert params.lambda_ == 1.003
    assert params.eta == 1.5
    assert params.sigma_min == 0.01
    assert params.sigma_max == 10.0
    assert params.sigma_data == 16.0
    assert params.rho == 7.0
    assert params.align_to_denoised is False
    assert params.augmentation == "random_se3"


def test_params_fingerprint_is_plain_json_and_round_trips() -> None:
    import json

    from tps_cofolding.backends.af3.params import AF3Params

    params = AF3Params.from_boltz_diffusion(MockDiffusion())
    blob = json.dumps(params.fingerprint_dict(), sort_keys=True)
    assert AF3Params.from_fingerprint_dict(json.loads(blob)) == params


@pytest.mark.parametrize("n_steps", [3, 8, 40])
def test_schedule_reproduces_the_boltz_core_schedule_bitwise(n_steps: int) -> None:
    from tps_cofolding.backends.af3.params import AF3Params, af3_schedule

    core = _boltz_core(n_steps)
    params = AF3Params.from_boltz_diffusion(core.diffusion)
    sigmas = core.diffusion.sample_schedule(n_steps).detach().cpu().tolist()
    steps = af3_schedule(params, sigmas)
    assert len(steps) == len(core.schedule) == n_steps
    for mine, theirs in zip(steps, core.schedule):
        assert mine.sigma_tm == theirs.sigma_tm
        assert mine.sigma_t == theirs.sigma_t
        assert mine.gamma == theirs.gamma
        assert mine.t_hat == theirs.t_hat
        assert mine.noise_var == theirs.noise_var


def test_native_sigma_ladder_matches_boltz_and_ends_at_zero() -> None:
    from tps_cofolding.backends.af3.params import AF3Params, native_sigma_ladder

    diffusion = MockDiffusion()
    params = AF3Params.from_boltz_diffusion(diffusion)
    ladder = native_sigma_ladder(params, 8)
    expected = diffusion.sample_schedule(8).detach().cpu().tolist()
    assert ladder == expected
    assert ladder[-1] == 0.0


def test_the_tail_below_gamma_min_injects_no_noise() -> None:
    from tps_cofolding.backends.af3.params import AF3Params, af3_schedule, native_sigma_ladder

    params = AF3Params.from_boltz_diffusion(MockDiffusion())
    steps = af3_schedule(params, native_sigma_ladder(params, 40))
    noisy = [s.noise_var > 0.0 for s in steps]
    # noisy while sigma_{k+1} > gamma_min, deterministic afterwards
    assert noisy[0]
    assert not noisy[-1]
    switched = noisy.index(False)
    assert all(noisy[:switched]) and not any(noisy[switched:])
    assert steps[switched].sigma_t <= params.gamma_min < steps[switched - 1].sigma_t


def test_haar_rotations_match_boltz_under_the_same_seed() -> None:
    boltz_utils = pytest.importorskip("boltz.model.modules.utils")
    from tps_cofolding.backends.af3.augmentation import sample_se3_augmentation

    torch.manual_seed(7)
    r_ref, t_ref = boltz_utils.compute_random_augmentation(4, device=torch.device("cpu"))
    torch.manual_seed(7)
    r_mine, t_mine = sample_se3_augmentation(4, device=torch.device("cpu"), dtype=torch.float32)
    assert torch.equal(r_ref, r_mine)
    assert torch.equal(t_ref, t_mine)
    eye = torch.eye(3).expand(4, 3, 3)
    assert torch.allclose(r_mine @ r_mine.transpose(1, 2), eye, atol=1e-6)
    assert torch.allclose(torch.linalg.det(r_mine), torch.ones(4), atol=1e-6)


def test_weighted_rigid_align_matches_boltz() -> None:
    boltz_loss = pytest.importorskip("boltz.model.loss.diffusionv2")
    from tps_cofolding.backends.af3.augmentation import weighted_rigid_align

    g = torch.Generator().manual_seed(3)
    true = torch.randn(2, 9, 3, generator=g)
    pred = torch.randn(2, 9, 3, generator=g)
    mask = torch.ones(2, 9)
    mask[1, 7:] = 0.0
    ref = boltz_loss.weighted_rigid_align(true, pred, mask, mask)
    mine = weighted_rigid_align(true, pred, mask, mask)
    assert torch.allclose(ref, mine, atol=1e-6)


def test_centre_and_augment_is_the_boltz_frame_change() -> None:
    from tps_cofolding.backends.af3.augmentation import centre_and_augment

    core = _boltz_core(3, n_atoms=6)
    core.atom_mask[0, 5] = 0.0
    core._mask_cache.clear()
    x = torch.randn(2, 6, 3)
    x[:, 5] = 0.0
    rot = torch.eye(3).expand(2, 3, 3).clone()
    trans = torch.zeros(2, 1, 3)
    mask, mask_3, count = core._mask_terms(x.device, x.dtype)
    got, centre = centre_and_augment(x, rot, trans, mask_3=mask_3, count=count)
    ref, ref_centre = core._center_and_com(x)
    assert torch.equal(got, ref)
    assert torch.equal(centre, ref_centre)
    assert math.isclose(float(got[0, :5].mean()), 0.0, abs_tol=1e-6)

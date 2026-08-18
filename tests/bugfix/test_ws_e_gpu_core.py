"""Workstream E bugfix tests: gpu_core.py (bugs 1, 7, 14)."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tests.mock_boltz_diffusion import MockDiffusion


def _make_core(device, *, sampling_solver="euler", alignment=False, n_atom=4, steps=3):
    mock = MockDiffusion(device=device)
    mock.alignment_reverse_diff = alignment
    atom_mask = torch.ones(1, n_atom, dtype=torch.float32, device=device)
    core = BoltzSamplerCore(
        mock, atom_mask, {}, multiplicity=1, sampling_solver=sampling_solver
    )
    core.build_schedule(steps)
    return core


# --- Bug 1: quotient_space_sampling must not be silently ignored ---------------


def test_quotient_space_sampling_true_raises(device):
    mock = MockDiffusion(device=device)
    atom_mask = torch.ones(1, 4, dtype=torch.float32, device=device)
    with pytest.raises(NotImplementedError) as exc:
        BoltzSamplerCore(mock, atom_mask, {}, quotient_space_sampling=True)
    assert "quotient_space_sampling" in str(exc.value)


def test_quotient_space_sampling_false_ok(device):
    core = _make_core(device)
    assert core.quotient_space_sampling is False


# --- Bug 7: deterministic-identity step shares the Heun branch -----------------


def _count_denoiser_calls(core):
    calls = {"n": 0}
    orig = core._call_denoiser

    def _wrapped(*args, **kwargs):
        calls["n"] += 1
        return orig(*args, **kwargs)

    core._call_denoiser = _wrapped  # type: ignore[assignment]
    return calls


def test_identity_step_uses_heun_when_configured(device):
    core = _make_core(device, sampling_solver="heun")
    calls = _count_denoiser_calls(core)
    x0 = core.sample_initial_noise()
    core.single_forward_step_deterministic_identity(x0, 0)
    # Heun: tempering-stats score + predictor + corrector on non-final steps.
    assert calls["n"] == 3


def test_identity_step_uses_euler_by_default(device):
    core = _make_core(device, sampling_solver="euler")
    calls = _count_denoiser_calls(core)
    x0 = core.sample_initial_noise()
    core.single_forward_step_deterministic_identity(x0, 0)
    # Euler: tempering-stats score + one denoise evaluation.
    assert calls["n"] == 2


def test_identity_step_augmentation_is_identity(device):
    core = _make_core(device)
    x0 = core.sample_initial_noise()
    _x, _eps, random_r, random_tr, _meta, _d, _xn = (
        core.single_forward_step_deterministic_identity(x0, 0)
    )
    b = x0.shape[0]
    eye = torch.eye(3, device=device, dtype=x0.dtype).unsqueeze(0).expand(b, 3, 3)
    assert torch.allclose(random_r, eye)
    assert torch.allclose(random_tr, torch.zeros_like(random_tr))


def test_identity_and_heun_produce_finite_output(device):
    core = _make_core(device, sampling_solver="heun")
    x0 = core.sample_initial_noise()
    x_next, *_ = core.single_forward_step_deterministic_identity(x0, 0)
    assert torch.isfinite(x_next).all()
    assert x_next.shape == x0.shape


# --- Bug 14: collapsed alignment_reverse_diff branch still runs both ways ------


@pytest.mark.parametrize("alignment", [False, True])
def test_euler_step_runs_with_and_without_alignment(device, alignment):
    core = _make_core(device, sampling_solver="euler", alignment=alignment)
    x0 = core.sample_initial_noise()
    x_next, *_ = core.single_forward_step(x0, 0)
    assert torch.isfinite(x_next).all()
    assert x_next.shape == x0.shape

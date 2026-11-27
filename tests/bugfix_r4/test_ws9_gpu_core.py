"""Round 4 WS9: BoltzSamplerCore denoiser routing and Euler velocity."""

from __future__ import annotations

import torch

from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tests.mock_boltz_diffusion import MockDiffusion


class _SigmaShapeMock(MockDiffusion):
    def preconditioned_network_forward(self, x, sigma, network_condition_kwargs=None):
        del network_condition_kwargs
        if sigma.shape[0] != x.shape[0]:
            raise RuntimeError(f"sigma batch {sigma.shape[0]} != x batch {x.shape[0]}")
        return x


def test_call_denoiser_rejects_mismatched_sigma_batch(device) -> None:
    """Bug: wrong-length sigma tensors were passed through to the denoiser."""
    mock = _SigmaShapeMock(device=device)
    core = BoltzSamplerCore(mock, torch.ones(1, 4, device=device), {})
    core.build_schedule(2)
    x = torch.randn(2, 4, 3, device=device)
    try:
        core._call_denoiser(x, torch.tensor([1.0, 2.0, 3.0], device=device), batch_size=2)
        raised = False
    except ValueError:
        raised = True
    assert raised


def test_euler_step_uses_clamped_velocity_at_zero_t_hat(device) -> None:
    """Bug: Euler branch divided by raw t_hat and produced inf unlike Heun path."""
    from tps_cofolding.backends.boltz2.sampler_core import StepSchedule

    mock = MockDiffusion(device=device)
    atom_mask = torch.ones(1, 4, device=device)
    core = BoltzSamplerCore(mock, atom_mask, {}, sampling_solver="euler")
    core.build_schedule(1)
    core._schedule = [
        StepSchedule(
            sigma_tm=1.0,
            sigma_t=0.0,
            gamma=0.0,
            t_hat=0.0,
            noise_var=0.0,
        )
    ]
    core._num_sampling_steps = 1
    x0 = torch.randn(1, 4, 3, device=device)
    x_next, *_ = core.single_forward_step(x0, 0)
    assert torch.isfinite(x_next).all()

"""GPU smoke tests for BoltzSamplerCore diffusion stepping."""

from __future__ import annotations

import pytest
import torch

from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tests.mock_boltz_diffusion import MockDiffusion


@pytest.mark.cuda
def test_boltz_sampler_core_generate_segment_on_cuda(requires_cuda: torch.device) -> None:
    """Smoke: forward diffusion segment runs on CUDA with MockDiffusion."""
    n_atom = 4
    mock = MockDiffusion(device=requires_cuda)
    atom_mask = torch.ones(1, n_atom, dtype=torch.float32, device=requires_cuda)
    core = BoltzSamplerCore(mock, atom_mask, {}, multiplicity=1)
    core.build_schedule(3)

    x0 = core.sample_initial_noise()
    assert x0.device.type == "cuda"
    assert x0.shape == (1, n_atom, 3)

    traj, eps_list, r_list, t_list, meta_list = core.generate_segment(x0, 0, 3)
    assert len(traj) == 4
    assert len(meta_list) == 3
    for frame in traj:
        assert frame.device.type == "cuda"
        assert frame.shape == (1, n_atom, 3)
        assert torch.isfinite(frame).all()
    for eps in eps_list:
        assert eps.device.type == "cuda"
        assert torch.isfinite(eps).all()
    for r in r_list:
        assert r.device.type == "cuda"
        assert torch.isfinite(r).all()
    for t in t_list:
        assert t.device.type == "cuda"
        assert torch.isfinite(t).all()

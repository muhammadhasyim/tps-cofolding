"""Stochastic-Heun paths record identity SE(3) augmentation without storing it."""

from __future__ import annotations

import torch

from tps_cofolding.backends.base import path_from_segment
from tps_cofolding.backends.boltz2.sampler_core import BoltzSamplerCore
from tps_cofolding.backends.boltz2.kernel import BoltzHeunKernel
from tps_cofolding.tps.path import TPSPath
from tests.mock_boltz_diffusion import MockDiffusion


def _heun_path(*, batch: int = 2, n_steps: int = 4) -> TPSPath:
    device = torch.device("cpu")
    mock = MockDiffusion(device=device)
    atom_mask = torch.ones(1, 8, dtype=torch.float32, device=device)
    core = BoltzSamplerCore(
        mock, atom_mask, {}, multiplicity=batch, sampling_solver="stochastic_heun",
    )
    core.build_schedule(n_steps)
    kernel = BoltzHeunKernel(core)
    x0 = core.sample_initial_noise(batch_size=batch)
    return kernel.generate_suffix(x0, start_step=0)


def test_path_from_segment_rejects_mixed_identity_and_explicit() -> None:
    traj = [torch.randn(1, 4, 3)]
    meta = [{"noise_var": 0.1}]
    import pytest

    with pytest.raises(ValueError, match="aug_identity=True"):
        path_from_segment(
            traj, meta, None, 0,
            rot_list=[torch.eye(3).unsqueeze(0)],
            trans_list=[torch.zeros(1, 1, 3)],
            aug_identity=True,
        )

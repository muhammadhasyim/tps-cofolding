"""Stochastic-Heun paths record identity SE(3) augmentation without storing it."""

from __future__ import annotations

import torch

from tps_cofolding.backends.base import path_from_segment
from tps_cofolding.backends.boltz.gpu_core import BoltzSamplerCore
from tps_cofolding.evaluation.tps.boltz_heun_kernel import BoltzHeunKernel
from tps_cofolding.evaluation.tps.kernel import TPSPath
from tps_cofolding.evaluation.tps.pathwise_mh import (
    delta_log_k_rev_exact,
    delta_log_translation_from_paths,
    require_exact_path_latents,
)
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


def test_stochastic_heun_path_has_implicit_identity_aug() -> None:
    path = _heun_path()
    assert path.step_aug_identity is True
    assert path.step_rot is None
    assert path.step_trans is None
    assert path.has_step_augmentation
    assert path.has_exact_path_latents


def test_rotations_and_translations_synthesize_on_demand() -> None:
    path = _heun_path(batch=3, n_steps=5)
    rot = path.rotations()
    trans = path.translations()
    assert rot is not None and trans is not None
    assert rot.shape == (5, 3, 3, 3)
    assert trans.shape == (5, 3, 1, 3)
    torch.testing.assert_close(rot, torch.eye(3).expand(5, 3, 3, 3))
    assert bool((trans == 0).all())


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


def test_pathwise_mh_translation_is_zero_for_identity_paths() -> None:
    old = _heun_path()
    new = _heun_path()
    assert delta_log_translation_from_paths(old, new, shoot_index=1) == 0.0
    require_exact_path_latents(old)
    delta_log_k_rev_exact(old, new, shoot_index=1)

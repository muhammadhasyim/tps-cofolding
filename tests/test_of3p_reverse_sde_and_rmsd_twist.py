"""OF3p reverse-SDE kernel + RMSD twist smoke tests."""

from __future__ import annotations

import torch

from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.reverse_sde_kernel import OF3pReverseSDEKernel
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.backends.rmsd_twist import (
    RMSDTwistConfig,
    grad_log_rmsd_twist,
    x0_hat_from_score,
)
from tps_cofolding.backends.factory import build_tps_kernel_from_session


def _fake_denoise(*, x_noisy, t_hat_noise_level, conditioning):
    del conditioning, t_hat_noise_level
    return x_noisy * 0.9


def test_of3p_reverse_sde_kernel_has_score_stats() -> None:
    from tps_cofolding.evaluation.tps.reverse_sde_kernel import (
        ScoreTemperingReverseSDEKernel,
    )

    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2),
        s=torch.zeros(1, 2),
        z=torch.zeros(1, 2, 2),
        n_atoms=4,
    )
    keys = [("A", i + 1, "CA") for i in range(4)]
    session = build_of3p_session_from_modules(
        _fake_denoise,
        cond,
        n_atoms=4,
        num_sampling_steps=4,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )
    session.cfg = {"use_reverse_sde": True}
    session.use_reverse_sde = True
    kernel = build_tps_kernel_from_session(session, "of3p", n_sde_steps=4)
    # Identity layout remap may unwrap; accept either alias or remapped wrapper.
    inner = getattr(kernel, "inner", kernel)
    assert isinstance(inner, (OF3pReverseSDEKernel, ScoreTemperingReverseSDEKernel))
    path = kernel.generate_path(batch_size=1, score_scale=0.5)
    assert path.has_score_tempering_stats
    w = path.score_tempering_log_weight(0.5)
    assert isinstance(w, float)


def test_rmsd_twist_grad_finite() -> None:
    class _Prov:
        def call_denoiser(self, x, sigma):
            del sigma
            return x * 0.8

    x = torch.randn(1, 5, 3)
    ref = torch.zeros(5, 3)
    cfg = RMSDTwistConfig(reference=ref, target_rmsd=1.0, alpha=1.0)
    g = grad_log_rmsd_twist(_Prov(), x, sigma=1.0, cfg=cfg)
    assert g.shape == x.shape
    assert torch.isfinite(g).all()


def test_x0_hat_from_score() -> None:
    x = torch.ones(1, 2, 3)
    score = torch.ones_like(x) * 0.1
    x0 = x0_hat_from_score(x, 2.0, score)
    assert torch.allclose(x0, x + 4.0 * score)

"""Generic ScoreTemperingReverseSDEKernel works for DeCAF / Protenix / OF3p cores."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from tps_cofolding.backends.decaf.sampler_core import DeCAFConditioning, DeCAFSamplerCore
from tps_cofolding.backends.of3p.kernel import build_of3p_session_from_modules
from tps_cofolding.backends.of3p.sampler_core import OF3pConditioning
from tps_cofolding.backends.protenix.session import build_protenix_session_stub_for_tests
from tps_cofolding.backends.factory import build_tps_kernel_from_session
from tps_cofolding.evaluation.tps.reverse_sde_kernel import ScoreTemperingReverseSDEKernel


class _FakeDecaf:
    device = torch.device("cpu")

    def decaf_forward(self, atom_coords, sigma_t, sigma_r, training=False, network_condition_kwargs=None):
        # φ ≈ (x / σ) → denoised ≈ 0
        return atom_coords / sigma_t.clamp_min(1e-3)[:, None, None]


def test_decaf_call_denoiser_and_reverse_sde() -> None:
    n = 6
    feats = {"atom_pad_mask": torch.ones(1, n)}
    core = DeCAFSamplerCore(
        decaf_module=_FakeDecaf(),
        conditioning=DeCAFConditioning(network_condition_kwargs={"feats": feats}),
        multiplicity=1,
        num_sampling_steps=4,
        use_sde=True,
    )
    core.build_schedule(4)
    x = core.sample_initial_noise()
    denoised = core.call_denoiser(x, 10.0)
    assert denoised.shape == x.shape

    keys = [("A", i + 1, "CA") for i in range(n)]
    session = SimpleNamespace(
        core=core,
        use_reverse_sde=True,
        cfg={"use_reverse_sde": True},
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
        n_atoms=n,
    )
    kernel = ScoreTemperingReverseSDEKernel(session, n_steps=4)
    path = kernel.generate_path(batch_size=1, score_scale=0.5)
    assert path.has_score_tempering_stats
    assert path.trajectory.shape[0] == 5


def test_protenix_reverse_sde_via_factory() -> None:
    session = build_protenix_session_stub_for_tests(n_atoms=5, num_sampling_steps=3)
    session.use_reverse_sde = True
    session.cfg = {"use_reverse_sde": True}
    kernel = build_tps_kernel_from_session(
        session, "protenix", n_sde_steps=3, require_layout=True
    )
    path = kernel.generate_path(batch_size=1, score_scale=1.0)
    assert path.has_score_tempering_stats


def test_of3p_reverse_sde_via_factory() -> None:
    n = 4
    cond = OF3pConditioning(
        batch={},
        s_inputs=torch.zeros(1, 2),
        s=torch.zeros(1, 2),
        z=torch.zeros(1, 2, 2),
        n_atoms=n,
    )

    def _denoise(*, x_noisy, t_hat_noise_level, conditioning):
        del t_hat_noise_level, conditioning
        return x_noisy * 0.9

    keys = [("A", i + 1, "CA") for i in range(n)]
    session = build_of3p_session_from_modules(
        _denoise,
        cond,
        n_atoms=n,
        num_sampling_steps=3,
        backend_atom_keys=keys,
        boltz_atom_keys=keys,
    )
    session.use_reverse_sde = True
    session.cfg = {"use_reverse_sde": True}
    kernel = build_tps_kernel_from_session(
        session, "of3p", n_sde_steps=3, require_layout=True
    )
    path = kernel.generate_path(batch_size=1, score_scale=0.7)
    assert path.has_score_tempering_stats

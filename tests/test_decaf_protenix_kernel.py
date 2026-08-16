"""Protocol-compliance tests for DeCAF/Protenix TPS kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import pytest
import torch

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.decaf.kernel import DeCAFEvalSession, DeCAFKernel
from tps_cofolding.backends.decaf.sampler_core import DeCAFConditioning, DeCAFSamplerCore
from tps_cofolding.backends.protenix.kernel import ProtenixEvalSession, ProtenixKernel
from tps_cofolding.backends.protenix.sampler_core import (
    ProtenixConditioning,
    ProtenixSamplerCore,
    _n_atoms_from_conditioning,
)
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel


@dataclass
class _FakeDecafModule:
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def decaf_forward(self, x, sigma_t, sigma_r, *, training=False, network_condition_kwargs=None):
        del training, network_condition_kwargs, sigma_r
        return -x / (sigma_t[:, None, None] + 1e-3)


def _decaf_session() -> DeCAFEvalSession:
    n_atoms = 8
    feats = {"atom_pad_mask": torch.ones(1, n_atoms)}
    core = DeCAFSamplerCore(
        decaf_module=_FakeDecafModule(),
        conditioning=DeCAFConditioning(
            network_condition_kwargs={"feats": feats}
        ),
        multiplicity=1,
        num_sampling_steps=4,
        use_sde=True,
    )
    cap = CofoldBackendCapability(
        name="decaf_boltz1", n_atoms=n_atoms, has_explicit_hydrogens=False
    )
    return DeCAFEvalSession(core=core, capability=cap, n_atoms=n_atoms)


def _protenix_session() -> ProtenixEvalSession:
    n_atoms = 5
    cond = ProtenixConditioning(
        input_feature_dict={},
        s_inputs=torch.zeros(1, 4, device="cpu"),
        s_trunk=torch.zeros(1, 4, device="cpu"),
        z_trunk=torch.zeros(1, 4, 4, device="cpu"),
        pair_z=torch.zeros(1, 4, 4, device="cpu"),
        p_lm=torch.zeros(1, n_atoms, device="cpu"),
        c_l=torch.zeros(1, n_atoms, device="cpu"),
    )

    def _denoise(**kwargs: Any) -> torch.Tensor:
        return kwargs["x_noisy"] * 0.98

    core = ProtenixSamplerCore(denoise_net=_denoise, conditioning=cond, num_sampling_steps=4)
    cap = CofoldBackendCapability(name="protenix", n_atoms=n_atoms, has_explicit_hydrogens=False)
    return ProtenixEvalSession(core=core, capability=cap, n_atoms=n_atoms)


def test_decaf_kernel_protocol() -> None:
    kernel = DeCAFKernel(_decaf_session(), n_steps=4)
    assert isinstance(kernel, TPSForwardKernel)
    path = kernel.generate_path(batch_size=1)
    assert path.trajectory.ndim == 4
    suffix = kernel.generate_suffix(path.trajectory[2], start_step=2)
    assert suffix.trajectory.shape[0] == 3


def test_decaf_gamma1_paths_emit_score_tempering_stats() -> None:
    """Replica-0 paths at γ=1 must still carry (L_k, Q_k) for score-tempering PT."""
    kernel = DeCAFKernel(_decaf_session(), n_steps=4)
    path = kernel.generate_path(batch_size=1, score_scale=1.0)
    assert path.has_score_tempering_stats
    assert path.step_score_linear is not None
    assert path.step_score_quadratic is not None
    assert path.step_score_linear.shape[0] == 4
    assert path.step_score_quadratic.shape[0] == 4


def test_decaf_core_defaults_to_sde() -> None:
    """DeCaf-Boltz1 is always sampled stochastically for TPS."""
    session = _decaf_session()
    assert session.core.use_sde is True


def test_decaf_deterministic_mode_is_rejected() -> None:
    """The deterministic flow-map (ODE) rollout is unusable for TPS shooting."""
    session = _decaf_session()
    session.core.use_sde = False
    kernel = DeCAFKernel(session, n_steps=4)
    with pytest.raises(ValueError, match="use_sde=True"):
        kernel.generate_path(batch_size=1)


def test_protenix_kernel_protocol() -> None:
    kernel = ProtenixKernel(_protenix_session(), n_steps=4)
    assert isinstance(kernel, TPSForwardKernel)
    path = kernel.generate_path(batch_size=1)
    suffix = kernel.generate_suffix(path.trajectory[1], start_step=1)
    assert suffix.trajectory.shape[0] == 4


def test_protenix_n_atoms_uses_atom_axis_not_channel() -> None:
    """Live prepare_cache states are (..., N_atom, c_atom); do not use shape[-1]."""
    n_atoms, c_atom = 77, 16
    cond = ProtenixConditioning(
        input_feature_dict={"atom_to_token_idx": torch.zeros(n_atoms, dtype=torch.long)},
        s_inputs=torch.zeros(1, 4),
        s_trunk=torch.zeros(1, 4),
        z_trunk=torch.zeros(1, 4, 4),
        pair_z=torch.zeros(1, 4, 4),
        p_lm=torch.zeros(1, n_atoms, c_atom),
        c_l=torch.zeros(1, n_atoms, c_atom),
    )
    assert _n_atoms_from_conditioning(cond) == n_atoms

    stub = ProtenixConditioning(
        input_feature_dict={},
        s_inputs=torch.zeros(1, 4),
        s_trunk=torch.zeros(1, 4),
        z_trunk=torch.zeros(1, 4, 4),
        pair_z=torch.zeros(1, 4, 4),
        p_lm=torch.zeros(1, n_atoms),
        c_l=torch.zeros(1, n_atoms),
    )
    assert _n_atoms_from_conditioning(stub) == n_atoms

    core = ProtenixSamplerCore(
        denoise_net=lambda **kwargs: kwargs["x_noisy"],
        conditioning=cond,
        num_sampling_steps=4,
    )
    core.build_schedule()
    noise = core.sample_initial_noise()
    assert noise.shape == (1, n_atoms, 3)

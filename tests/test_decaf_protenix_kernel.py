"""Protocol-compliance tests for DeCAF/Protenix TPS kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from tps_cofolding.backends.base import CofoldBackendCapability
from tps_cofolding.backends.decaf.kernel import DeCAFEvalSession, DeCAFKernel
from tps_cofolding.backends.decaf.sampler_core import DeCAFConditioning, DeCAFSamplerCore
from tps_cofolding.backends.protenix.kernel import ProtenixEvalSession, ProtenixKernel
from tps_cofolding.backends.protenix.sampler_core import ProtenixConditioning, ProtenixSamplerCore
from tps_cofolding.evaluation.tps.kernel import TPSForwardKernel


@dataclass
class _FakeDecafModule:
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def decaf_forward(self, x, sigma_t, sigma_r, *, training=False, network_condition_kwargs=None):
        del training, network_condition_kwargs, sigma_r
        return -x / (sigma_t[:, None, None] + 1e-3)


def _decaf_session() -> DeCAFEvalSession:
    core = DeCAFSamplerCore(
        decaf_module=_FakeDecafModule(),
        conditioning=DeCAFConditioning(network_condition_kwargs={}),
        multiplicity=1,
        num_sampling_steps=4,
        use_sde=False,
    )
    cap = CofoldBackendCapability(name="decaf_boltz1", n_atoms=128, has_explicit_hydrogens=False)
    return DeCAFEvalSession(core=core, capability=cap, n_atoms=128)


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


def test_protenix_kernel_protocol() -> None:
    kernel = ProtenixKernel(_protenix_session(), n_steps=4)
    assert isinstance(kernel, TPSForwardKernel)
    path = kernel.generate_path(batch_size=1)
    suffix = kernel.generate_suffix(path.trajectory[1], start_step=1)
    assert suffix.trajectory.shape[0] == 4

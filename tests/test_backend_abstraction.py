"""Tests for cofolding backend abstraction and generic sampler kernels."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from tps_cofolding.backends.base import CofoldBackendCapability, SamplerCore, path_from_segment
from tps_cofolding.backends.decaf.sampler_core import DeCAFSamplerCore, DeCAFConditioning
from tps_cofolding.backends.protenix.sampler_core import ProtenixConditioning, ProtenixSamplerCore
from tps_cofolding.evaluation.tps.generic_kernel import GenericSamplerKernel


@dataclass
class _FakeDecafModule:
    device: torch.device = field(default_factory=lambda: torch.device("cpu"))

    def decaf_forward(self, x, sigma_t, sigma_r, *, training=False, network_condition_kwargs=None):
        del training, network_condition_kwargs
        scale = float(sigma_t.reshape(()).item()) - float(sigma_r.reshape(()).item())
        return x * 0.01 + scale * 0.001


def test_cofold_backend_capability_flags() -> None:
    cap_h = CofoldBackendCapability(name="boltz2", n_atoms=10, has_explicit_hydrogens=True)
    cap_heavy = CofoldBackendCapability(name="decaf_boltz1", n_atoms=8, has_explicit_hydrogens=False)
    assert cap_h.heavy_atom_only is False
    assert cap_heavy.heavy_atom_only is True


def test_decaf_sampler_core_generate_segment() -> None:
    n_atoms = 8
    feats = {"atom_pad_mask": torch.ones(1, n_atoms)}
    core = DeCAFSamplerCore(
        decaf_module=_FakeDecafModule(),
        conditioning=DeCAFConditioning(network_condition_kwargs={"feats": feats}),
        multiplicity=1,
        num_sampling_steps=4,
        use_sde=True,
    )
    assert isinstance(core, SamplerCore)
    x0 = core.sample_initial_noise()
    assert x0.shape == (1, n_atoms, 3)
    traj, meta = core.generate_segment(x0, 0, 4)
    assert len(traj) == 5
    assert len(meta) == 4
    assert "sigma_t" in meta[0]


def test_protenix_sampler_core_generate_segment() -> None:
    n_atoms = 6
    cond = ProtenixConditioning(
        input_feature_dict={},
        s_inputs=torch.zeros(1, 8, device="cpu"),
        s_trunk=torch.zeros(1, 8, device="cpu"),
        z_trunk=torch.zeros(1, 8, 8, device="cpu"),
        pair_z=torch.zeros(1, 8, 8, device="cpu"),
        p_lm=torch.zeros(1, n_atoms, device="cpu"),
        c_l=torch.zeros(1, n_atoms, device="cpu"),
    )

    def _denoise(**kwargs: Any) -> torch.Tensor:
        x = kwargs["x_noisy"]
        return x * 0.99

    core = ProtenixSamplerCore(denoise_net=_denoise, conditioning=cond, num_sampling_steps=3)
    assert isinstance(core, SamplerCore)
    x0 = core.sample_initial_noise()
    assert x0.shape == (1, n_atoms, 3)
    traj, meta = core.generate_segment(x0, 0, 3)
    assert len(traj) == 4
    assert len(meta) == 3


def test_generic_kernel_path_from_decaf_core() -> None:
    import torch

    n_atoms = 8
    feats = {"atom_pad_mask": torch.ones(1, n_atoms)}
    core = DeCAFSamplerCore(
        decaf_module=_FakeDecafModule(),
        conditioning=DeCAFConditioning(network_condition_kwargs={"feats": feats}),
        multiplicity=1,
        num_sampling_steps=3,
        use_sde=True,
    )
    cap = CofoldBackendCapability(
        name="decaf_boltz1", n_atoms=n_atoms, has_explicit_hydrogens=False
    )
    kernel = GenericSamplerKernel(core, capability=cap, n_steps=3)
    path = kernel.generate_path(batch_size=1)
    assert path.trajectory.shape[0] == 4
    suffix = kernel.generate_suffix(path.trajectory[1], start_step=1)
    assert suffix.trajectory.shape[0] == 3
    traj, meta = core.generate_segment(path.trajectory[1], 1, 3)
    rebuilt = path_from_segment(traj, meta, core._schedule, 1)
    assert rebuilt.sigmas.shape[0] == suffix.sigmas.shape[0]
    # DenoiserScoreProvider hook
    denoised = core.call_denoiser(path.trajectory[-1], 1.0)
    assert denoised.shape == path.trajectory[-1].shape
